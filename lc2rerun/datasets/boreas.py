"""Boreas adapter (docs/RERUN_SPEC_v2.md sections 6.1, 7.2, 8.3; PROVENANCE.md 'Boreas').

Ported from the read-only base code in ~/ws_xloc/experiments:
  boreas_pipeline_meansub.py / boreas_pipeline_lora.py   load_calib, load_poses_csv (pyboreas get_transform), get_files,
                                                         scale_K, lidar_to_depth_proper, infill, SEQ_INFO, the
                                                         `step = N // 200` query subset
  boreas_train_lora.py                                   map-drive pairs (every 5th scan + nearest camera), 20 % split
  boreas_retrieval_debug.py                              DATASETS (the feature_cache layout of the DINOv2 runs)

Rows (FrameRef.idx is the row position and never depends on the protocol):
  map drive (cfg.boreas.map)      every LiDAR scan with an applanix lidar pose, in file order (9,984 rows), plus the
                                  nearest camera frame with a camera pose within cfg.boreas.cam_match_us (50 ms).
  query drives (cfg.boreas.queries)
                                  every 25th row of applanix/camera_poses.csv whose PNG exists locally (the download
                                  rule of boreas_download_seasonal_camera.sh, `NR % 25 == 1`): winter 566, spring 429,
                                  summer 448, fall 397 rows. Winter is fully downloaded (14,129 PNGs); the same rule
                                  gives exactly the [::25] the old code applied to it, so every season has the same
                                  density. Each row carries the nearest scan with a lidar pose within 50 ms (the
                                  cameras of the query drives are not synchronised with the LiDAR: |dt| is roughly
                                  uniform in [0, 50] ms, so about 4 % of the rows have no scan and no depth GT).
  other_drive (lora_train other_drive) built like the map drive; refused while its applanix poses are missing.
  legacy views '<drive>~cam<k>' / '<drive>~lid<k>'
                                  local camera PNGs / LiDAR scans [::k] with a pose (the old per-modality caches:
                                  map camera DB [::25] = 825 rows, query LiDAR [::25] = 545/414/432/383 rows). Their
                                  own sequence ids keep their row numbers apart from the native rows, so store keys of
                                  legacy and new runs can never collide.

Ground truth (applanix, ENU, world_id 'boreas:enu' shared by every drive):
  T_w_rgb[i] = camera_poses(t_cam)                          (pyboreas get_transform)
  T_w_dep[i] = lidar_poses(t_scan) @ inv(T_camera_lidar)    (camera pinhole at LiDAR time; depth is rendered there)
  legacy 'sensor' keyframe positions: gt.legacy['sensor_pos_rgb'] (camera pose translation) and
  gt.legacy['sensor_pos_dep'] (LiDAR sensor position, 0.676 m lever arm from the camera centre); gt.meta['legacy_keys'].
  The relative GT of meansub/lora (C->L inv(T_q_cam) T_db_lid T_lid_cam, L->C inv(T_db_cam) T_q_lid T_lid_cam) equals
  the harness convention inv(T_w_a) @ T_w_b, so every profile uses the same GT table.

Layouts:
  'new'           DB = every db_lidar_stride-th map row with both poses (1,997), shared by every direction; queries
                  by cfg.boreas.query_rule (route_uniform 200 anchors at equal arc length, or all_local); L->C uses the
                  anchor's scan.
  'legacy_cache'  selected by boreas.query_rule.rule == 'step_subset' (legacy-only, protocol old:*): C->L queries =
                  the camera cache rows, C->L DB = map scans [::25] (400); L->C queries = '<drive>~lid25' rows, L->C DB
                  = '<map>~cam25' rows (825); `step = N // 200` subset per cache. Camera retrieval input is the
                  full-resolution PNG, as every old Boreas retrieval script read it.

The API's DatasetAdapter.queries(seq) has no direction; the legacy L->C query list therefore comes from the extra
method queries_for(seq, direction) (equal to queries(seq) in the new layout). See the open issues in the report.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

DS = 'boreas'
WORLD_ID = 'boreas:enu'
FULL_W, FULL_H = 2448, 2048          # PNG size of every drive (camera0_intrinsics.yaml image_size)
QUERY_CAMERA_STRIDE = 25             # download rule: every 25th camera_poses.csv row
LEGACY_STRIDE = 25                   # SEQ_INFO / DATASETS: DB depth, DB camera and query LiDAR caches at [::25]
LEGACY_RESULTS = 'boreas_results'    # under roots.experiments (read-only)
FRAMES_FORMAT = 'lc2rerun.boreas.frames.v1'
TABLE_VERSION = 1                    # bump when the row rule changes (part of every FrameTable.rule)

# boreas_retrieval_debug.DATASETS == boreas_pipeline_{meansub,lora}.SEQ_INFO: name -> (role, sensor, stride).
# role is 'map' or a season key of cfg.boreas.queries.
LEGACY_CACHES: Dict[str, Tuple[str, str, int]] = {
    'db_depth': ('map', 'lidar', 25), 'db_camera': ('map', 'camera', 25),
    'winter_cam': ('winter', 'camera', 25), 'winter_lid': ('winter', 'lidar', 25),
    'spring_cam': ('spring', 'camera', 1), 'spring_lid': ('spring', 'lidar', 25),
    'summer_cam': ('summer', 'camera', 1), 'summer_lid': ('summer', 'lidar', 25),
    'fall_cam': ('fall', 'camera', 1), 'fall_lid': ('fall', 'lidar', 25),
}
LEGACY_CODEBOOK = 'ablation_step2_c2l_sub25.pt'   # step-2 VLAD centres (DINOv3 tokens incl. registers of map renders)

DIRECTIONS = ('c2l', 'l2c', 'c2c', 'l2l')
_QUERY_DEPTH_DIRECTIONS = ('l2c', 'l2l')          # the query shows depth
_DB_DEPTH_DIRECTIONS = ('c2l', 'l2l')             # the DB shows depth
_VIRTUAL = re.compile(r'^(?P<drive>[^~]+)~(?P<anchor>cam|lid)(?P<stride>[1-9][0-9]*)$')

# process-wide caches of read-only raw data (directory listings, parsed pose files), keyed by absolute path, so the
# adapters of several configs in one process (get_adapter caches per config hash) list each directory once
_RAW_FILES: Dict[Tuple[str, str], Tuple[np.ndarray, List[str]]] = {}
_RAW_POSES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Ports of the base code (bit-identical arithmetic)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _roll(r):
    return np.array([[1, 0, 0], [0, np.cos(r), np.sin(r)], [0, -np.sin(r), np.cos(r)]], dtype=np.float64)


def _pitch(p):
    return np.array([[np.cos(p), 0, -np.sin(p)], [0, 1, 0], [np.sin(p), 0, np.cos(p)]], dtype=np.float64)


def _yaw(y):
    return np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0], [0, 0, 1]], dtype=np.float64)


def get_transform(gt):
    """pyboreas.utils.utils.get_transform copied operation for operation (yawPitchRollToRot = roll @ pitch @ yaw).
    The copy is used because `import pyboreas` runs the package __init__ (about 16 s of data-stack imports) and
    pyboreas may be absent on Colab; tests/test_boreas.py asserts bit equality with pyboreas on whole pose files."""
    T = np.identity(4, dtype=np.float64)
    C_enu_sensor = _roll(gt[7]) @ _pitch(gt[8]) @ _yaw(gt[9])
    T[0, 3] = gt[1]
    T[1, 3] = gt[2]
    T[2, 3] = gt[3]
    T[0:3, 0:3] = C_enu_sensor
    return T


POSE_PARSER = 'port of pyboreas.utils.utils.get_transform (bit-identical, tested)'


def load_calib(seq_dir):
    """(T_camera_lidar 4x4, K = P_camera[:3, :3]) exactly as boreas_pipeline_meansub.load_calib."""
    T = np.loadtxt(Path(seq_dir) / 'calib' / 'T_camera_lidar.txt')
    P = np.loadtxt(Path(seq_dir) / 'calib' / 'P_camera.txt')
    return T, P[:3, :3]


def read_pose_csv(path) -> Tuple[np.ndarray, np.ndarray]:
    """(timestamps int64 [N], rows float64 [N, 13]) of an applanix *_poses.csv in file order. np.loadtxt gives the
    same doubles as the old `[float(v) for v in row]` (checked bit for bit on every local pose file, 10-17)."""
    vals = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64, ndmin=2)
    ts = np.loadtxt(path, delimiter=',', skiprows=1, usecols=0, dtype=np.int64, ndmin=1)
    return ts, vals


def load_poses_csv(seq_dir, sensor='camera'):
    """{timestamp_us: 4x4 T_enu_sensor} exactly as boreas_pipeline_meansub.load_poses_csv."""
    ts, rows = read_pose_csv(Path(seq_dir) / 'applanix' / f'{sensor}_poses.csv')
    return {int(t): get_transform(r) for t, r in zip(ts, rows)}


def get_files(seq_dir, sensor, ext):
    """boreas_pipeline_meansub.get_files: sorted glob('*.<ext>') -> [(int stamp, Path)]."""
    files = sorted((Path(seq_dir) / sensor).glob(f'*.{ext}'))
    return [(int(f.stem), f) for f in files]


def list_files(seq_dir, sensor, ext) -> Tuple[np.ndarray, List[str]]:
    """Same list as get_files (glob semantics: name matches '*.<ext>', hidden names excluded, name order) through
    os.scandir, as (stamps int64, path strings); about 5x faster on the 20k-file camera directories."""
    d = Path(seq_dir) / sensor
    suf = '.' + ext
    names = sorted(e.name for e in os.scandir(d) if e.name.endswith(suf) and not e.name.startswith('.'))
    base = str(d)
    return np.asarray([int(n[:-len(suf)]) for n in names], np.int64), [f'{base}/{n}' for n in names]


class _LazyPoses:
    """{stamp: 4x4 T_enu_sensor} computed on first access with get_transform (pose files hold up to 20k rows)."""

    def __init__(self, ts: np.ndarray, vals: np.ndarray):
        self._row = {int(t): i for i, t in enumerate(ts)}
        self._vals = vals
        self._T: Dict[int, np.ndarray] = {}

    def __contains__(self, t) -> bool:
        return int(t) in self._row

    def __getitem__(self, t) -> np.ndarray:
        t = int(t)
        T = self._T.get(t)
        if T is None:
            T = self._T[t] = get_transform(self._vals[self._row[t]])
        return T


def scale_K(K, scale):
    K_s = K.copy()
    K_s[0, 0] *= scale
    K_s[0, 2] *= scale
    K_s[1, 1] *= scale
    K_s[1, 2] *= scale
    return K_s


def read_scan(bin_path) -> np.ndarray:
    """Boreas Velodyne scan, N x 6 float32 [x, y, z, intensity, laser, time offset (s, relative to the file stamp)].
    Raises OSError on an empty file (a bundle listing placeholder is not data)."""
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if raw.size == 0:
        raise OSError(f'{bin_path}: empty scan (0 bytes)')
    return raw.reshape(-1, 6)


def project_points(pts, T_cam_lid, K, W, H, r_min=0.5, r_max=80.0):
    """Body of boreas_pipeline_meansub.lidar_to_depth_proper on LiDAR-frame points: range filter, T_camera_lidar,
    z > 0.1, int truncation, far-first z-buffer. float32 H x W."""
    r = np.linalg.norm(pts, axis=1)
    pts = pts[(r > r_min) & (r < r_max)]
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_cam = (T_cam_lid @ pts_h.T).T[:, :3]
    ok = pts_cam[:, 2] > 0.1
    pts_cam = pts_cam[ok]
    u = (K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + K[0, 2]).astype(int)
    v = (K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + K[1, 2]).astype(int)
    z = pts_cam[:, 2]
    mask = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u_m, v_m, z_m = u[mask], v[mask], z[mask]
    order = np.argsort(-z_m)
    depth = np.zeros((H, W), dtype=np.float32)
    depth[v_m[order], u_m[order]] = z_m[order]
    return depth


def lidar_to_depth_proper(bin_path, T_cam_lid, K, W, H, r_min=0.5, r_max=80.0):
    """boreas_pipeline_meansub.lidar_to_depth_proper (MAX_DEPTH = r_max)."""
    return project_points(read_scan(bin_path)[:, :3], T_cam_lid, K, W, H, r_min, r_max)


def infill(depth, max_px=15):
    """boreas_pipeline_meansub.infill: EDT nearest fill, zero beyond max_px, valid pixels kept."""
    from scipy.ndimage import distance_transform_edt
    v = depth > 0
    if v.all():
        return depth
    if not v.any():               # the old code returned zeros here as well (nearest of nothing)
        return np.zeros_like(depth)
    dist, idx = distance_transform_edt(~v, return_indices=True)
    f = depth[idx[0], idx[1]]
    f[dist > max_px] = 0
    f[v] = depth[v]
    return f


def step_subset(n_rows: int, n: Optional[int]) -> List[int]:
    """Positions picked by the old pipelines: step = N // n; range(0, N, step)[:n] (all rows when n >= N)."""
    if n and n < n_rows:
        step = n_rows // n
        return list(range(0, n_rows, step))[:n]
    return list(range(n_rows))


def route_uniform(arc_m: np.ndarray, n: int) -> Tuple[List[int], Dict[str, Any]]:
    """n anchors at equal arc length. Targets are the centres of n equal segments of [arc[0], arc[-1]]; the anchors
    are the order-preserving assignment of distinct candidates to targets with the least total |arc - target|
    (dynamic programme; ties -> earlier candidate), so no two targets share a frame and the order follows the route.
    arc_m: nondecreasing arc position of each candidate. Returns candidate positions (increasing) and diagnostics."""
    arc_m = np.asarray(arc_m, np.float64)
    m = len(arc_m)
    if m == 0:
        return [], dict(route_m=0.0, spacing_m=0.0, n_candidates=0)
    route = float(arc_m[-1] - arc_m[0])
    if n >= m:
        sel = list(range(m))
        err = np.zeros(m)
    else:
        tg = arc_m[0] + (np.arange(n) + 0.5) * route / n
        cost = np.abs(arc_m[None, :] - tg[:, None])                 # [n, m]
        dp = np.full((n, m), np.inf)
        arg = np.zeros((n, m), np.int64)                            # best predecessor of (k, c)
        dp[0] = cost[0]
        for k in range(1, n):
            prev = dp[k - 1]
            pm = np.minimum.accumulate(prev)                        # min over c' <= c
            # first index attaining the running minimum (earliest candidate on ties)
            is_new = np.concatenate([[True], prev[1:] < pm[:-1]])
            pa = np.maximum.accumulate(np.where(is_new, np.arange(m), 0))
            dp[k, 1:] = cost[k, 1:] + pm[:-1]
            arg[k, 1:] = pa[:-1]
            dp[k, :k] = np.inf
        sel = [int(np.argmin(dp[n - 1]))]
        for k in range(n - 1, 0, -1):
            sel.append(int(arg[k, sel[-1]]))
        sel = sel[::-1]
        err = np.abs(arc_m[sel] - tg)
    a = arc_m[sel]
    gaps = np.diff(a) if len(a) > 1 else np.zeros(0)
    return sel, dict(route_m=route, spacing_m=route / max(n, 1), n_candidates=m,
                     max_gap_m=float(gaps.max()) if len(gaps) else 0.0, max_target_err_m=float(err.max()),
                     mean_target_err_m=float(err.mean()), first_m=float(a[0] - arc_m[0]),
                     last_m=float(arc_m[-1] - a[-1]))


def _nearest(sorted_ts: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Index of the nearest element of sorted_ts for each t (ties -> earlier, as np.argmin) and |dt|."""
    t = np.asarray(t, np.int64)
    if len(sorted_ts) == 0:
        return np.full(len(t), -1, np.int64), np.full(len(t), np.iinfo(np.int64).max, np.int64)
    j = np.searchsorted(sorted_ts, t, side='left')
    left = np.clip(j - 1, 0, len(sorted_ts) - 1)
    right = np.clip(j, 0, len(sorted_ts) - 1)
    dl = np.abs(t - sorted_ts[left])
    dr = np.abs(sorted_ts[right] - t)
    pick_left = (j > 0) & ((dl <= dr) | (j >= len(sorted_ts)))
    idx = np.where(pick_left, left, right)
    return idx.astype(np.int64), np.where(pick_left, dl, dr).astype(np.int64)


def _qrule(x: Any) -> A.QueryRule:
    if isinstance(x, A.QueryRule):
        return x
    if isinstance(x, Mapping):
        return A.QueryRule(**dict(x))
    raise A.ConfigError(f'boreas.query_rule must be a QueryRule, got {x!r}')


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    c = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Adapter
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class BoreasAdapter:
    """api.DatasetAdapter for Boreas under one RunConfig (see the module docstring)."""

    name = DS

    def __init__(self, cfg: A.RunConfig):
        self.cfg = cfg
        self.bc = cfg.boreas
        self.root = Path(cfg.roots.boreas)
        self.qrule = _qrule(self.bc.query_rule)
        self.layout = 'legacy_cache' if self.qrule.rule == 'step_subset' else 'new'
        self.scale = float(self.bc.render_scale)
        self.W, self.H = int(FULL_W * self.scale), int(FULL_H * self.scale)
        self.pinhole = f'boreas_s{self.scale:g}'
        self._files: Dict[Tuple[str, str], Tuple[np.ndarray, List[str]]] = {}
        self._pose_rows: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
        self._pose_T: Dict[Tuple[str, str], _LazyPoses] = {}
        self._stride_cache: Optional[List[int]] = None
        self._calib: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._ft: Dict[str, A.FrameTable] = {}
        self._gt: Dict[str, A.GTTable] = {}
        self._season = {v: k for k, v in self.bc.queries.items()}

    # ── naming ──────────────────────────────────────────────────────────────────────────────────────────────

    def _drive_role(self, drive: str) -> str:
        if drive == self.bc.map:
            return 'map'
        if drive in self._season:
            return 'query'
        if drive == self.bc.other_drive:
            return 'train'
        raise ValueError(f'{drive!r} is not a Boreas drive of this config (map {self.bc.map}, queries '
                         f'{sorted(self._season)}, other_drive {self.bc.other_drive})')

    def _parse(self, seq: str) -> Tuple[str, str, int, bool]:
        """(drive, anchor 'lidar'|'camera', stride, virtual)."""
        m = _VIRTUAL.match(seq)
        if m:
            self._drive_role(m['drive'])
            return m['drive'], ('lidar' if m['anchor'] == 'lid' else 'camera'), int(m['stride']), True
        role = self._drive_role(seq)
        if role in ('map', 'train'):
            return seq, 'lidar', 1, False
        return seq, 'camera', QUERY_CAMERA_STRIDE, False

    def season(self, seq: str) -> str:
        """'map', 'train' or the season key of a query drive (also for its legacy views)."""
        drive = self._parse(seq)[0]
        return self._season.get(drive, self._drive_role(drive))

    def _lid_view(self, seq: str) -> str:
        return f'{self._parse(seq)[0]}~lid{LEGACY_STRIDE}'

    def _cam_view(self, seq: str) -> str:
        return f'{self._parse(seq)[0]}~cam{LEGACY_STRIDE}'

    # ── raw data ────────────────────────────────────────────────────────────────────────────────────────────

    def _sensor_files(self, drive: str, sensor: str) -> Tuple[np.ndarray, List[str]]:
        key = (drive, sensor)
        if key not in self._files:
            rk = (str((self.root / drive).resolve()), sensor)
            if rk not in _RAW_FILES:
                ts, paths = list_files(self.root / drive, sensor, 'png' if sensor == 'camera' else 'bin')
                if len(ts) > 1 and not np.all(np.diff(ts) > 0):
                    raise A.ConfigError(f'{drive}/{sensor}: file stamps are not strictly increasing in name order')
                _RAW_FILES[rk] = (ts, paths)
            self._files[key] = _RAW_FILES[rk]
        return self._files[key]

    def _poses(self, drive: str, sensor: str) -> Tuple[np.ndarray, np.ndarray]:
        key = (drive, sensor)
        if key not in self._pose_rows:
            p = self.root / drive / 'applanix' / f'{sensor}_poses.csv'
            if not p.exists():
                raise A.ConfigError(f'{drive}: applanix/{sensor}_poses.csv is missing (poses not downloaded)')
            rk = str(p.resolve())
            if rk not in _RAW_POSES:
                ts, rows = read_pose_csv(p)
                if len(ts) > 1 and not np.all(np.diff(ts) > 0):
                    raise A.ConfigError(f'{p}: stamps are not strictly increasing')
                _RAW_POSES[rk] = (ts, rows)
            self._pose_rows[key] = _RAW_POSES[rk]
        return self._pose_rows[key]

    def _pose_dict(self, drive: str, sensor: str) -> _LazyPoses:
        key = (drive, sensor)
        if key not in self._pose_T:
            self._pose_T[key] = _LazyPoses(*self._poses(drive, sensor))
        return self._pose_T[key]

    def drive_calib(self, drive: str) -> Tuple[np.ndarray, np.ndarray]:
        """(T_camera_lidar, K = P_camera[:3, :3]) of one drive (unscaled)."""
        if drive not in self._calib:
            self._calib[drive] = load_calib(self.root / drive)
        return self._calib[drive]

    def lever_arm_m(self) -> float:
        """Distance between the camera optical centre and the LiDAR origin (|inv(T_camera_lidar) t|)."""
        T, _ = self.drive_calib(self.bc.map)
        return float(np.linalg.norm(np.linalg.inv(T)[:3, 3]))

    # ── sequences and rows ──────────────────────────────────────────────────────────────────────────────────

    def sequences(self, role: str) -> List[str]:
        if role == 'eval':
            return list(self.bc.queries.values())
        if role == 'map':
            return [self.bc.map]
        if role == 'train':
            return [self.bc.other_drive] if self.bc.lora_train == 'other_drive' else [self.bc.map]
        raise ValueError(f'role must be eval|train|map, got {role!r}')

    def _table_rule(self, seq: str) -> Dict[str, Any]:
        drive, anchor, stride, virtual = self._parse(seq)
        if virtual:
            how = f'local {anchor} files[::{stride}] with an applanix {anchor} pose (legacy cache view)'
        elif anchor == 'lidar':
            how = 'every LiDAR scan with an applanix lidar pose'
        else:
            how = f'camera_poses.csv rows [::{stride}] whose PNG exists locally (download rule)'
        return dict(ds=DS, seq=seq, drive=drive, anchor=anchor, stride=stride, virtual=virtual, rows=how,
                    pair='nearest other-sensor frame with a pose, |dt| <= cam_match_us (ties -> earlier)',
                    cam_match_us=int(self.bc.cam_match_us), version=TABLE_VERSION)

    def _frames_path(self, seq: str) -> Path:
        return Path(self.cfg.roots.work) / 'frames' / DS / f'{seq}.boreas_rows.json'

    def frame_table(self, seq: str) -> A.FrameTable:
        if seq not in self._ft:
            rule = self._table_rule(seq)
            p = self._frames_path(seq)
            ft = None
            if p.exists():          # prepared table (Colab bundles ship only the files the plan needs)
                d = json.loads(p.read_text())
                if d.get('format') == FRAMES_FORMAT and d.get('rule') == rule:
                    ft = A.FrameTable(DS, seq, [A.Frame(*r[:8], extra=r[8]) for r in d['rows']], rule)
                    if ft.hash() != d.get('hash'):
                        raise A.ProvenanceError(f'{p}: rows do not match their stored hash')
            self._ft[seq] = ft if ft is not None else self._build_table(seq, rule)
        return self._ft[seq]

    def save_frame_tables(self, seqs: Optional[Sequence[str]] = None) -> List[Path]:
        """Write the frame tables to {work}/frames/boreas/<seq>.boreas_rows.json (atomic). frame_table() prefers these
        files, so a Colab VM with a partial raw-data bundle gets the same rows. Default: every sequence of the run."""
        out = []
        for seq in (seqs or self.all_sequences()):
            ft = self.frame_table(seq)
            rows = [[f.idx, f.t_ref, f.t_lidar, f.t_cam, f.cam_path, f.scan_path, f.has_gt_dep, f.has_gt_rgb, f.extra]
                    for f in ft.frames]
            p = self._frames_path(seq)
            _atomic_write_text(p, json.dumps(dict(format=FRAMES_FORMAT, rule=ft.rule, hash=ft.hash(), rows=rows)))
            out.append(p)
        return out

    def all_sequences(self) -> List[str]:
        """Every table this run uses: map, query drives (and their legacy views in the legacy layout), train drive."""
        seqs = [self.bc.map] + self.sequences('eval')
        if self.layout == 'legacy_cache':
            seqs += [self._cam_view(self.bc.map)] + [self._lid_view(s) for s in self.sequences('eval')]
        for s in self.sequences('train'):
            if s not in seqs:
                seqs.append(s)
        return seqs

    def _build_table(self, seq: str, rule: Dict[str, Any]) -> A.FrameTable:
        drive, anchor, stride, virtual = self._parse(seq)
        tol = int(self.bc.cam_match_us)
        cam_ts, cam_paths = self._sensor_files(drive, 'camera')
        lid_ts, lid_paths = self._sensor_files(drive, 'lidar')
        cp_ts, _ = self._poses(drive, 'camera')
        lp_ts, _ = self._poses(drive, 'lidar')
        cam_ok = np.isin(cam_ts, cp_ts)
        lid_ok = np.isin(lid_ts, lp_ts)
        # completeness: rows depend on the full listing, so a partial copy must never silently shift row numbers
        if anchor == 'lidar' or virtual:
            src_ts, src_pose = (lid_ts, lp_ts) if anchor == 'lidar' else (cam_ts, cp_ts)
            missing = int((~np.isin(src_pose, src_ts)).sum())
            if missing:
                raise A.ConfigError(f'{drive}/{anchor}: {missing} of {len(src_pose)} posed frames have no local file; '
                                    f'rows of {seq} would shift (load the prepared frame table instead)')
        if anchor == 'lidar':
            fi = np.nonzero(lid_ok & (np.arange(len(lid_ts)) % stride == 0))[0]
            a_ts = lid_ts[fi]
            o_file_idx = np.nonzero(cam_ok)[0]
            o_ts, o_paths = cam_ts[o_file_idx], [cam_paths[i] for i in o_file_idx]
        else:
            if virtual:
                fi = np.nonzero(cam_ok & (np.arange(len(cam_ts)) % stride == 0))[0]
            else:
                want = cp_ts[::stride]
                have = np.isin(want, cam_ts)
                if not have.all():
                    raise A.ConfigError(f'{drive}: {int((~have).sum())} of the {len(want)} camera frames of the '
                                        f'download rule are missing locally; rows of {seq} would shift')
                fi = np.searchsorted(cam_ts, want)
            a_ts = cam_ts[fi]
            o_file_idx = np.nonzero(lid_ok)[0]
            o_ts, o_paths = lid_ts[o_file_idx], [lid_paths[i] for i in o_file_idx]
        j, dt = _nearest(o_ts, a_ts)
        cp_pos = {int(t): i for i, t in enumerate(cp_ts)}
        frames = []
        for r, (f_i, t_a, jj, d) in enumerate(zip(fi, a_ts, j, dt)):
            paired = bool(jj >= 0 and d <= tol)
            t_o = int(o_ts[jj]) if paired else None
            if anchor == 'lidar':
                t_l, t_c = int(t_a), t_o
                scan, cam = str(lid_paths[f_i]), (str(o_paths[jj]) if paired else None)
                scan_fi, cam_fi = int(f_i), (int(o_file_idx[jj]) if paired else None)
            else:
                t_c, t_l = int(t_a), t_o
                cam, scan = str(cam_paths[f_i]), (str(o_paths[jj]) if paired else None)
                cam_fi, scan_fi = int(f_i), (int(o_file_idx[jj]) if paired else None)
            extra = dict(anchor=anchor, ts_lidar_us=t_l, ts_cam_us=t_c,
                         dt_us=(t_c - t_l) if (t_c is not None and t_l is not None) else None,
                         scan_file_idx=scan_fi, cam_file_idx=cam_fi,
                         cam_pose_idx=cp_pos.get(t_c) if t_c is not None else None)
            frames.append(A.Frame(idx=r, t_ref=int(t_a) / 1e6, t_lidar=(t_l / 1e6 if t_l is not None else None),
                                  t_cam=(t_c / 1e6 if t_c is not None else None), cam_path=cam, scan_path=scan,
                                  has_gt_dep=t_l is not None, has_gt_rgb=t_c is not None, extra=extra))
        return A.FrameTable(DS, seq, frames, rule)

    # ── ground truth ────────────────────────────────────────────────────────────────────────────────────────

    def gt_table(self, seq: str) -> A.GTTable:
        if seq not in self._gt:
            drive = self._parse(seq)[0]
            ft = self.frame_table(seq)
            T_cl, K = self.drive_calib(drive)
            T_lc = np.linalg.inv(T_cl)
            n = len(ft)
            T_rgb = np.full((n, 4, 4), np.nan)
            T_dep = np.full((n, 4, 4), np.nan)
            pos_rgb = np.full((n, 3), np.nan)
            pos_dep = np.full((n, 3), np.nan)
            has_rgb = np.zeros(n, bool)
            has_dep = np.zeros(n, bool)
            cT = self._pose_dict(drive, 'camera')
            lT = self._pose_dict(drive, 'lidar')
            for i, f in enumerate(ft.frames):
                if f.has_gt_rgb:
                    T = cT[f.extra['ts_cam_us']]
                    T_rgb[i] = T
                    pos_rgb[i] = T[:3, 3]
                    has_rgb[i] = True
                if f.has_gt_dep:
                    T = lT[f.extra['ts_lidar_us']]
                    T_dep[i] = T @ T_lc
                    pos_dep[i] = T[:3, 3]
                    has_dep[i] = True
            rule = dict(ds=DS, seq=seq, source='applanix camera_poses.csv / lidar_poses.csv (pyboreas get_transform)',
                        T_w_rgb='camera_poses(t_cam)', T_w_dep='lidar_poses(t_scan) @ inv(T_camera_lidar)',
                        T_camera_lidar=T_cl, frames=ft.hash(), world=WORLD_ID)
            self._gt[seq] = A.GTTable(
                DS, seq, A.stable_hash(rule), WORLD_ID, T_rgb, T_dep, has_rgb, has_dep,
                legacy={'sensor_pos_rgb': pos_rgb, 'sensor_pos_dep': pos_dep},
                meta=dict(rule={k: v for k, v in rule.items() if k != 'T_camera_lidar'}, pose_parser=POSE_PARSER,
                          T_camera_lidar=T_cl.tolist(), lever_arm_m=float(np.linalg.norm(T_lc[:3, 3])),
                          legacy_keys={'sensor': {'rgb': 'sensor_pos_rgb', 'depth': 'sensor_pos_dep'}}))
        return self._gt[seq]

    def gt_consistency(self, seq: str, max_dt_us: int = 5000, invert_calib: bool = False) -> Dict[str, Any]:
        """Gate G-B1 statistic: on rows whose camera and scan are <= max_dt_us apart, compare camera_poses(t_cam) with
        lidar_poses(t_scan) @ inv(T_camera_lidar) (or @ T_camera_lidar with invert_calib, the sensitivity case)."""
        drive = self._parse(seq)[0]
        ft = self.frame_table(seq)
        T_cl, _ = self.drive_calib(drive)
        X = T_cl if invert_calib else np.linalg.inv(T_cl)
        cT, lT = self._pose_dict(drive, 'camera'), self._pose_dict(drive, 'lidar')
        dm, dd = [], []
        for f in ft.frames:
            if f.has_gt_rgb and f.has_gt_dep and abs(f.extra['dt_us']) <= max_dt_us:
                Ta, Tb = cT[f.extra['ts_cam_us']], lT[f.extra['ts_lidar_us']] @ X
                dm.append(float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])))
                dd.append(_rot_deg(Ta[:3, :3], Tb[:3, :3]))
        if not dm:
            return dict(seq=seq, n=0)
        return dict(seq=seq, n=len(dm), median_m=float(np.median(dm)), median_deg=float(np.median(dd)),
                    p90_m=float(np.percentile(dm, 90)), p90_deg=float(np.percentile(dd, 90)),
                    max_dt_us=int(max_dt_us), invert_calib=bool(invert_calib))

    # ── variants and calibration ────────────────────────────────────────────────────────────────────────────

    def cam_variant(self, seq: str, purpose: str) -> A.CamVariant:
        if purpose not in ('match', 'retrieval', 'train'):
            raise ValueError(f'purpose must be match|retrieval|train, got {purpose!r}')
        self._parse(seq)
        s = 1.0 if (self.layout == 'legacy_cache' and purpose == 'retrieval') else self.scale
        return A.CamVariant(DS, 'camera', (int(FULL_W * s), int(FULL_H * s)), dt=None, undistort='none', scale=s)

    def depth_variant(self, seq: str, role: str) -> A.DepthVariant:
        if role not in ('query', 'db'):
            raise ValueError(f'role must be query|db, got {role!r}')
        self._parse(seq)
        d = self.cfg.depth
        common = dict(fill_px=int(d.fill_px), r_min=float(d.r_min), r_max=float(d.r_max))
        if d.variant == 's1':
            return A.DepthVariant(DS, 's1', self.pinhole, (self.W, self.H), **common)
        if d.variant == 'acc5':
            if role == 'db':
                poses = 'gt'
            else:
                poses = 'gt_upper_bound' if d.acc_query_side == 'gt_upper_bound' else 'odometry:none'
            return A.DepthVariant(DS, 'acc5', self.pinhole, (self.W, self.H), half_window=int(d.acc_half_window),
                                  poses=poses, deskew=bool(d.acc_deskew), **common)
        raise A.ConfigError(f'depth.variant {d.variant!r} unknown')

    def _scale_of(self, variant_id: str) -> Tuple[float, Tuple[int, int]]:
        parts = variant_id.split(':')
        if parts[0] == DS:                                   # CamVariant id: boreas:camera:none:s0.4:979x819
            if len(parts) != 5 or parts[1] != 'camera' or parts[2] != 'none' or not parts[3].startswith('s'):
                raise ValueError(f'not a Boreas camera variant: {variant_id!r}')
            s = float(parts[3][1:])
            size = tuple(int(x) for x in parts[4].split('x'))
        else:                                                # DepthVariant id: s1:r0.5-80:f15:979x819:pin=boreas_s0.4
            pins = [p for p in parts if p.startswith('pin=')]
            if len(pins) != 1 or not pins[0].startswith('pin=boreas_s'):
                raise ValueError(f'not a Boreas depth variant: {variant_id!r}')
            s = float(pins[0][len('pin=boreas_s'):])
            size = tuple(int(x) for x in parts[3].split('x'))
        if size != (int(FULL_W * s), int(FULL_H * s)):
            raise ValueError(f'{variant_id!r}: size {size} does not match scale {s:g}')
        return s, size

    def calib(self, variant_id: str) -> A.Calib:
        s, (W, H) = self._scale_of(variant_id)
        _, K = self.drive_calib(self.bc.map)    # identical on every drive (validate() asserts it)
        return A.Calib(scale_K(K, s), W, H, variant_id)

    # ── pixels ──────────────────────────────────────────────────────────────────────────────────────────────

    def _frame(self, ref: A.FrameRef) -> A.Frame:
        if ref.ds != DS:
            raise ValueError(f'not a Boreas frame: {ref}')
        ft = self.frame_table(ref.seq)
        if not 0 <= ref.idx < len(ft):
            raise IndexError(f'{ref.id()} outside the table ({len(ft)} rows)')
        return ft.frames[ref.idx]

    def load_rgb(self, ref: A.FrameRef, variant: A.CamVariant) -> np.ndarray:
        """BGR uint8: cv2.imread then cv2.resize(img, (W, H)) (INTER_LINEAR), as meansub/lora. A PNG that already has
        the variant size (pre-resized bundle copy, lossless) is returned unchanged, which is bit-identical."""
        import cv2
        if variant.ds != DS or variant.source != 'camera' or variant.undistort != 'none':
            raise ValueError(f'not a Boreas camera variant: {variant}')
        if tuple(variant.size) != (int(FULL_W * variant.scale), int(FULL_H * variant.scale)):
            raise ValueError(f'{variant.id()}: size does not match scale')
        f = self._frame(ref)
        if not f.cam_path:
            raise OSError(f'{ref.id()} has no camera frame within {self.bc.cam_match_us} us')
        img = cv2.imread(f.cam_path, cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f'unreadable image {f.cam_path}')
        W, H = variant.size
        if img.shape[:2] == (H, W):
            return img
        if img.shape[:2] != (FULL_H, FULL_W):
            raise OSError(f'{f.cam_path}: unexpected size {img.shape[1]}x{img.shape[0]}')
        return cv2.resize(img, (W, H))

    def render_depth(self, ref: A.FrameRef, variant: A.DepthVariant) -> np.ndarray:
        """float32 H x W depth in the camera pinhole at LiDAR time. s1: lidar_to_depth_proper + infill (meansub);
        acc5: scans t-w..t+w moved into the scan's LiDAR frame with applanix lidar poses (optionally deskewed with
        the per-point time offsets), concatenated, then the same projection and fill (city_settings_test.accum_job)."""
        if variant.ds != DS or not variant.pinhole.startswith('boreas_s'):
            raise ValueError(f'not a Boreas depth variant: {variant}')
        s, size = self._scale_of(variant.id())
        if tuple(variant.size) != size:
            raise ValueError(f'{variant.id()}: size mismatch')
        f = self._frame(ref)
        if not f.scan_path:
            raise OSError(f'{ref.id()} has no LiDAR scan within {self.bc.cam_match_us} us')
        drive = self._parse(ref.seq)[0]
        T_cl, K0 = self.drive_calib(drive)
        K = scale_K(K0, s)
        W, H = variant.size
        if variant.kind == 's1':
            if variant.half_window or variant.deskew or variant.poses != 'none':
                raise ValueError(f'{variant}: s1 takes no window, poses or deskew')
            depth = lidar_to_depth_proper(f.scan_path, T_cl, K, W, H, variant.r_min, variant.r_max)
        elif variant.kind == 'acc5':
            depth = project_points(self.accumulate(drive, f.extra['scan_file_idx'], variant.half_window,
                                                   variant.poses, variant.deskew),
                                   T_cl, K, W, H, variant.r_min, variant.r_max)
        else:
            raise ValueError(f'unknown depth kind {variant.kind!r}')
        return infill(depth, variant.fill_px) if variant.fill_px > 0 else depth

    def accumulate(self, drive: str, scan_file_idx: int, half_window: int, poses: str = 'gt',
                   deskew: bool = False) -> np.ndarray:
        """Points (LiDAR frame of the centre scan, float64 N x 3) of scans scan_file_idx -+ half_window that have a
        lidar pose, moved with T_c_j = inv(T_w_l[c]) @ T_w_l[j] (applanix). poses 'gt' / 'gt_upper_bound' both use
        applanix (the label marks query-side use); Boreas has no odometry source."""
        if poses not in ('gt', 'gt_upper_bound'):
            raise A.ConfigError(f'Boreas acc depth: pose source {poses!r} unavailable (no odometry for Boreas)')
        lid_ts, lid_paths = self._sensor_files(drive, 'lidar')
        lT = self._pose_dict(drive, 'lidar')
        tc = int(lid_ts[scan_file_idx])
        Tc_inv = np.linalg.inv(lT[tc])
        out = []
        for j in range(scan_file_idx - half_window, scan_file_idx + half_window + 1):
            if not 0 <= j < len(lid_ts) or int(lid_ts[j]) not in lT:
                continue
            P = read_scan(lid_paths[j])
            if deskew:
                out.append(self._deskew_into(drive, int(lid_ts[j]), P, Tc_inv))
            else:
                T = Tc_inv @ lT[int(lid_ts[j])]
                out.append((T @ np.hstack([P[:, :3], np.ones((len(P), 1))]).T).T[:, :3])
        return np.concatenate(out) if out else np.zeros((0, 3))

    def _interp_lidar_pose(self, drive: str, t_us: np.ndarray) -> np.ndarray:
        """Applanix lidar pose at times t_us (slerp + linear between the bracketing rows, as gt_utils.gt_poses;
        clamped at the ends)."""
        from scipy.spatial.transform import Rotation as Rot, Slerp
        ts, _ = self._poses(drive, 'lidar')
        lT = self._pose_dict(drive, 'lidar')
        t_us = np.asarray(t_us, np.float64)
        out = np.zeros((len(t_us), 4, 4))
        for k, t in enumerate(t_us):
            j = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
            t0, t1 = float(ts[j - 1]), float(ts[j])
            a = float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
            T0, T1 = lT[int(ts[j - 1])], lT[int(ts[j])]
            T = np.eye(4)
            T[:3, :3] = Slerp([0, 1], Rot.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))([a]).as_matrix()[0]
            T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]
            out[k] = T
        return out

    def _deskew_into(self, drive: str, t_scan_us: int, P: np.ndarray, Tc_inv: np.ndarray, bins: int = 21) -> np.ndarray:
        """Points of one scan moved into the centre LiDAR frame with the pose at each point's time (21 time bins, as
        pyboreas PointCloud.remove_motion); column 5 is the offset in seconds from the file stamp."""
        tau = P[:, 5].astype(np.float64)
        lo, hi = float(tau.min()), float(tau.max())
        edges = np.linspace(lo, hi + 1e-9, bins + 1)
        b = np.clip(np.searchsorted(edges, tau, side='right') - 1, 0, bins - 1)
        Ts = self._interp_lidar_pose(drive, t_scan_us + 1e6 * 0.5 * (edges[:-1] + edges[1:]))
        xyz = np.zeros((len(P), 3))
        ph = np.hstack([P[:, :3], np.ones((len(P), 1))])
        for k in range(bins):
            m = b == k
            if m.any():
                xyz[m] = ((Tc_inv @ Ts[k]) @ ph[m].T).T[:, :3]
        return xyz

    # ── queries and database ────────────────────────────────────────────────────────────────────────────────

    def _arc_of_rows(self, drive: str, frames: Sequence[A.Frame]) -> np.ndarray:
        """Arc length (m) along the full applanix camera trajectory (every camera_poses.csv row) at each row's
        camera stamp, so the anchor spacing does not depend on how many PNGs were downloaded."""
        ts, vals = self._poses(drive, 'camera')
        P = vals[:, 1:4]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        pos = {int(t): i for i, t in enumerate(ts)}
        return np.asarray([s[pos[f.extra['ts_cam_us']]] for f in frames])

    def queries(self, seq: str) -> A.QueryList:
        """Query list of a query drive (both directions share it in the new layout). In the legacy layout this is the
        camera-cache list (C->L); a '<drive>~lid25' view gives the LiDAR-cache list (L->C); see queries_for()."""
        drive, anchor, stride, virtual = self._parse(seq)
        if self._drive_role(drive) != 'query':
            raise ValueError(f'{seq} is not a query drive (the map and training drives are never queried)')
        rule = self.qrule
        ft = self.frame_table(seq)
        if virtual or rule.rule == 'step_subset':
            if self.layout != 'legacy_cache':
                raise ValueError(f'{seq}: legacy cache views and step_subset belong to the legacy layout')
            if virtual and anchor != 'lidar':
                raise ValueError(f'{seq}: legacy query views are LiDAR caches (<drive>~lid{LEGACY_STRIDE})')
            pos = step_subset(len(ft), rule.n)
            return A.QueryList(DS, seq, rule, [ft.frames[p].idx for p in pos],
                               meta=dict(season=self.season(seq), population=len(ft), cache_rows=len(ft),
                                         note='old pipelines: step = N // n over the cached frames'))
        gt_rows = [f for f in ft.frames if f.has_gt]
        if rule.rule == 'all_local':
            return A.QueryList(DS, seq, rule, [f.idx for f in gt_rows],
                               meta=dict(season=self.season(seq), rows=len(ft), gt_rows=len(gt_rows)))
        if rule.rule == 'route_uniform':
            n = int(rule.n or 200)
            sel, info = route_uniform(self._arc_of_rows(drive, gt_rows), n)
            if len(sel) < n:
                raise A.ConfigError(f'{seq}: only {len(sel)} GT rows for {n} route-uniform anchors')
            return A.QueryList(DS, seq, rule, [gt_rows[c].idx for c in sel],
                               meta=dict(season=self.season(seq), rows=len(ft), gt_rows=len(gt_rows), **info))
        raise A.ConfigError(f'boreas.query_rule {rule.rule!r} unknown (route_uniform | all_local | step_subset)')

    def queries_for(self, seq: str, direction: str) -> A.QueryList:
        """Direction-aware query list (extension of the API). New layout: queries(seq) for every direction (L->C uses
        each anchor's scan). Legacy layout: depth-query directions use the '<drive>~lid25' cache list."""
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
        if self.layout == 'legacy_cache' and direction in _QUERY_DEPTH_DIRECTIONS and not _VIRTUAL.match(seq):
            return self.queries(self._lid_view(seq))
        return self.queries(seq)

    def retrieval_queries(self, seq: str, direction: str) -> A.QueryList:
        """Population of the retrieval-only cells (Table V Retr., C row, CLS-vs-VLAD sentence) by
        boreas.retrieval_population: 'queries' = queries_for(); 'all_local' = every GT row; legacy 'full_cached' =
        every row of the direction's cache (the old zero-shot Retr. population)."""
        pop = self.bc.retrieval_population
        if pop == 'queries':
            return self.queries_for(seq, direction)
        qseq = self.queries_for(seq, direction).seq
        ft = self.frame_table(qseq)
        if pop == 'all_local':
            if self.layout == 'legacy_cache':   # cache rows carry only their own sensor's pose
                need = 'has_gt_dep' if direction in _QUERY_DEPTH_DIRECTIONS else 'has_gt_rgb'
                idx = [f.idx for f in ft.frames if getattr(f, need)]
            else:
                idx = [f.idx for f in ft.frames if f.has_gt]
        elif pop == 'full_cached':
            idx = [f.idx for f in ft.frames]
        else:
            raise A.ConfigError(f'boreas.retrieval_population {pop!r} unknown')
        return A.QueryList(DS, qseq, A.QueryRule(pop), idx, meta=dict(season=self.season(seq), population=pop))

    def _stride_rows(self) -> List[int]:
        """Every db_lidar_stride-th map scan (file index) with both poses: 1,997 rows at stride 5."""
        if self._stride_cache is None:
            k = int(self.bc.db_lidar_stride)
            self._stride_cache = [f.idx for f in self.frame_table(self.bc.map).frames
                                  if f.extra['scan_file_idx'] % k == 0 and f.has_gt]
        return list(self._stride_cache)

    def _split(self) -> Tuple[List[int], List[int]]:
        """(LoRA rows, DB rows) of the map drive by boreas.lora_train (Q18)."""
        rows = self._stride_rows()
        if self.bc.lora_train == 'map_whole':
            return rows, rows
        if self.bc.lora_train == 'map_first20':     # boreas_train_lora.py TRAIN_RATIO 0.2; DB = remaining 80 %
            n_tr = int(len(rows) * 0.2)
            return rows[:n_tr], rows[n_tr:]
        if self.bc.lora_train == 'other_drive':
            return [], rows
        raise A.ConfigError(f'boreas.lora_train {self.bc.lora_train!r} unknown')

    def db(self, seq: str, direction: str) -> A.DbList:
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
        drive = self._parse(seq)[0]
        if self._drive_role(drive) != 'query':
            raise ValueError(f'{seq} is not a query drive')
        mp = self.bc.map
        if self.layout == 'legacy_cache':
            if direction in _DB_DEPTH_DIRECTIONS:     # db_depth: map scans [::25] with a pose (400)
                refs = [A.FrameRef(DS, mp, f.idx) for f in self.frame_table(mp).frames
                        if f.extra['scan_file_idx'] % LEGACY_STRIDE == 0 and f.has_gt_dep]
                how = f'legacy db_depth: map LiDAR files[::{LEGACY_STRIDE}] with a pose'
            else:                                     # db_camera: map camera PNGs [::25] with a pose (825)
                view = self._cam_view(mp)
                refs = [A.FrameRef(DS, view, f.idx) for f in self.frame_table(view).frames if f.has_gt_rgb]
                how = f'legacy db_camera: map camera files[::{LEGACY_STRIDE}] with a pose'
            return A.DbList(DS, refs, dict(layout=self.layout, map=mp, rule=how, direction=direction))
        _, rows = self._split()
        return A.DbList(DS, [A.FrameRef(DS, mp, i) for i in rows],
                        dict(layout=self.layout, map=mp, stride=int(self.bc.db_lidar_stride),
                             lora_train=self.bc.lora_train, rule='map scans [::stride] with both poses, all directions'))

    def train_rows(self, seq: str, purpose: str) -> List[A.FrameRef]:
        """Map-drive rows (never evaluation queries). 'lora': by boreas.lora_train (map_whole = the DB rows;
        map_first20 = first 20 % of them; other_drive = that drive's stride rows); 'vocab' / 'db_mean': the DB rows;
        'query_mean' / 'plaus_bounds': every stride row of the map drive."""
        self._parse(seq)
        mp = self.bc.map
        lora_rows, db_rows = self._split()
        if purpose == 'lora':
            if self.bc.lora_train == 'other_drive':
                od = self.bc.other_drive
                k = int(self.bc.db_lidar_stride)
                return [A.FrameRef(DS, od, f.idx) for f in self.frame_table(od).frames
                        if f.extra['scan_file_idx'] % k == 0 and f.has_gt]
            return [A.FrameRef(DS, mp, i) for i in lora_rows]
        if purpose in ('vocab', 'db_mean'):
            if self.layout == 'legacy_cache':
                return list(self.db(self.sequences('eval')[0], 'c2l').refs)
            return [A.FrameRef(DS, mp, i) for i in db_rows]
        if purpose in ('query_mean', 'plaus_bounds'):
            return [A.FrameRef(DS, mp, i) for i in self._stride_rows()]
        raise ValueError(f'purpose must be lora|vocab|db_mean|query_mean|plaus_bounds, got {purpose!r}')

    def mounting_vertical(self, seq: str) -> np.ndarray:
        """LiDAR z axis (vehicle up) in the camera frame: R_camera_lidar @ e_z (about (0, -1, 0))."""
        T_cl, _ = self.drive_calib(self._parse(seq)[0])
        g = T_cl[:3, :3] @ np.array([0.0, 0.0, 1.0])
        return g / np.linalg.norm(g)

    # ── legacy (DINOv2 feature_cache) support ───────────────────────────────────────────────────────────────

    def legacy_feature_cache_path(self, name: str) -> Path:
        return Path(self.cfg.roots.experiments) / LEGACY_RESULTS / 'feature_cache' / f'{name}.pt'

    def legacy_codebook_path(self) -> Path:
        return Path(self.cfg.roots.experiments) / LEGACY_RESULTS / LEGACY_CODEBOOK

    def legacy_cache(self, name: str) -> Dict[str, Any]:
        """Rows of one old feature_cache file (boreas_retrieval_debug.DATASETS) as FrameRefs: the file list is rebuilt
        exactly as the old code did (get_files[::sub], kept when the sensor has a pose) and each entry is mapped onto
        the native table (query camera caches, map LiDAR cache) or the legacy view (map camera, query LiDAR caches).
        positions = the sensor's own applanix translation (the old q_pos / db_pos)."""
        role, sensor, sub = LEGACY_CACHES[name]
        drive = self.bc.map if role == 'map' else self.bc.queries[role]
        poses = self._pose_dict(drive, sensor)
        files = get_files(self.root / drive, sensor, 'png' if sensor == 'camera' else 'bin')[::sub]
        files = [(ts, f) for ts, f in files if ts in poses]
        if sensor == 'camera':
            seq = drive if role != 'map' else f'{drive}~cam{sub}'
            key = 'ts_cam_us'
        else:
            seq = drive if role == 'map' else f'{drive}~lid{sub}'
            key = 'ts_lidar_us'
        ft = self.frame_table(seq)
        lookup = {f.extra[key]: f.idx for f in ft.frames if f.extra[key] is not None and f.extra['anchor'] == sensor}
        missing = [ts for ts, _ in files if ts not in lookup]
        if missing:
            raise ValueError(f'legacy cache {name}: {len(missing)} entries are not rows of {seq}, e.g. {missing[:3]}')
        return dict(name=name, seq=seq, sensor=sensor, refs=[A.FrameRef(DS, seq, lookup[ts]) for ts, _ in files],
                    timestamps=[int(ts) for ts, _ in files],
                    positions=np.asarray([poses[ts][:3, 3] for ts, _ in files]),
                    path=str(self.legacy_feature_cache_path(name)))

    def verify_legacy_cache(self, name: str) -> List[str]:
        """Frame-alignment assertion for the legacy DINOv2 plug-in: the feature_cache 'timestamps' and 'positions'
        must equal legacy_cache(name). Reads the cache memory-mapped (no full load)."""
        import torch
        p = self.legacy_feature_cache_path(name)
        if not p.exists():
            return [f'{name}: {p} missing']
        d = torch.load(str(p), map_location='cpu', weights_only=False, mmap=True)
        lc = self.legacy_cache(name)
        out = []
        role, sensor, _ = LEGACY_CACHES[name]
        want_drive = self.bc.map if role == 'map' else self.bc.queries[role]
        if d.get('seq') != want_drive or d.get('sensor') != sensor:
            out.append(f'{name}: feature_cache is {d.get("seq")}/{d.get("sensor")}, expected {want_drive}/{sensor}')
        if [int(t) for t in d['timestamps']] != lc['timestamps']:
            out.append(f'{name}: feature_cache timestamps differ from the rebuilt list')
        if not np.array_equal(np.asarray(d['positions']), lc['positions']):
            out.append(f'{name}: feature_cache positions differ')
        return out

    # ── validation ──────────────────────────────────────────────────────────────────────────────────────────

    def validate(self) -> List[str]:
        out: List[str] = []
        bc = self.bc
        if not self.root.is_dir():
            return [f'boreas root {self.root} missing']
        qdrives = list(bc.queries.values())
        if bc.map in qdrives:
            out.append(f'map drive {bc.map} is also a query drive')
        if len(set(qdrives)) != len(qdrives):
            out.append('a query drive is listed twice')
        drives = [bc.map] + qdrives + ([bc.other_drive] if bc.lora_train == 'other_drive' else [])
        ref = None
        for d in drives:
            dd = self.root / d
            for sub in ('camera', 'lidar', 'calib/P_camera.txt', 'calib/T_camera_lidar.txt'):
                if not (dd / sub).exists():
                    out.append(f'{d}: {sub} missing')
            for s in ('camera', 'lidar'):
                if not (dd / 'applanix' / f'{s}_poses.csv').exists():
                    out.append(f'{d}: applanix/{s}_poses.csv missing' +
                               (' (boreas.lora_train other_drive needs these poses)' if d == bc.other_drive else ''))
            try:
                T, P = (np.loadtxt(dd / 'calib' / 'T_camera_lidar.txt'), np.loadtxt(dd / 'calib' / 'P_camera.txt'))
            except OSError:
                continue
            if ref is None:
                ref = (d, T, P)
            elif not (np.array_equal(T, ref[1]) and np.array_equal(P, ref[2])):
                out.append(f'calibration of {d} differs from {ref[0]} (P_camera / T_camera_lidar must be identical)')
        if max(self.W, self.H) > A.MAX_IMAGE_PX:
            out.append(f'render_scale {self.scale:g} gives {self.W}x{self.H} > {A.MAX_IMAGE_PX} px (int16 x16 encoding)')
        if int(bc.cam_match_us) <= 0:
            out.append('boreas.cam_match_us must be positive')
        if self.layout == 'legacy_cache' and not self.cfg.is_legacy:
            out.append('boreas.query_rule step_subset (legacy cache layout) is legacy-only')
        if self.qrule.rule not in ('route_uniform', 'all_local', 'step_subset'):
            out.append(f'boreas.query_rule {self.qrule.rule!r} unknown')
        if bc.retrieval_population == 'full_cached' and self.layout != 'legacy_cache':
            out.append('boreas.retrieval_population full_cached needs the legacy cache layout')
        d = self.cfg.depth
        if d.variant == 'acc5' and d.acc_query_side == 'odometry':
            out.append('depth acc5 with acc_query_side odometry: Boreas has no odometry source (use gt_upper_bound)')
        legacy_plugins = [s.name for s in self.cfg.retrieval.settings
                          if s.plugin == 'legacy_boreas_dinov2' and (s.datasets is None or DS in s.datasets)]
        if (legacy_plugins or self.cfg.retrieval.backbone == 'dinov2_vitb14') and DS in self.cfg.datasets:
            if self.layout != 'legacy_cache':
                out.append(f'DINOv2 Boreas features ({legacy_plugins or "retrieval.backbone"}) exist only for the '
                           f'legacy cache layout (boreas.query_rule step_subset)')
            for name in LEGACY_CACHES:
                if not self.legacy_feature_cache_path(name).exists():
                    out.append(f'legacy feature cache {self.legacy_feature_cache_path(name)} missing')
            if not self.legacy_codebook_path().exists():
                out.append(f'legacy codebook {self.legacy_codebook_path()} missing')
        if out:
            return out
        try:     # data-level checks (tables are cached, so later calls are free)
            cv = self.calib(self.cam_variant(bc.map, 'match').id())
            for role in ('db', 'query'):
                if not cv.same_pinhole(self.calib(self.depth_variant(bc.map, role).id())):
                    out.append(f'camera and {role} depth pinholes differ (K_a != K_b)')
            if not self.db(qdrives[0], 'c2l').refs or not self.db(qdrives[0], 'l2c').refs:
                out.append('empty database')
            if self.bc.lora_train != 'other_drive' and not self.train_rows(bc.map, 'lora'):
                out.append('no LoRA training rows')
            for s in qdrives:
                for direction in ('c2l', 'l2c'):
                    q = self.queries_for(s, direction)
                    if not q.idx:
                        out.append(f'{s}: no {direction} queries')
        except (A.ApiError, ValueError, OSError, KeyError) as e:
            out.append(f'{type(e).__name__}: {e}')
        return out

    def describe(self) -> Dict[str, Any]:
        """Counts for `rr prepare` / gate G-N (builds every table of the run)."""
        out: Dict[str, Any] = dict(layout=self.layout, lever_arm_m=self.lever_arm_m(), pinhole=self.pinhole,
                                   size=[self.W, self.H], tables={}, queries={}, db={})
        for seq in self.all_sequences():
            try:
                ft = self.frame_table(seq)
            except A.ConfigError as e:
                out['tables'][seq] = dict(error=str(e))
                continue
            out['tables'][seq] = dict(rows=len(ft), gt_rows=len(ft.gt_rows()),
                                      with_camera=sum(f.has_gt_rgb for f in ft.frames),
                                      with_scan=sum(f.has_gt_dep for f in ft.frames))
        for s in self.sequences('eval'):
            for direction in ('c2l', 'l2c'):
                out['queries'][f'{s}:{direction}'] = len(self.queries_for(s, direction).idx)
                out['db'][f'{s}:{direction}'] = len(self.db(s, direction).refs)
        out['lora_rows'] = len(self.train_rows(self.bc.map, 'lora')) if self.bc.lora_train != 'other_drive' else None
        return out


def make_adapter(cfg: A.RunConfig) -> A.DatasetAdapter:
    return BoreasAdapter(cfg)
