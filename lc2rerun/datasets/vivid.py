"""VIVID adapter (docs/RERUN_SPEC_v2.md section 8.2; contract: api.DatasetAdapter, make_adapter).

Ported, not reinvented (base code is read-only and stays the reference):
  refill_20261016/eval_zeroshot_refill.py   load_calibration, read_pcd, load_timelists/load_poses/build_frames
                                            (legacy nearest-pose GT), lidar_to_depth_pinhole, DT_OFFSETS
  pilot_20261016/gt_utils.py                gt_poses: slerp + linear interpolation between SLAM keyframes at most
                                            max_gap_s apart, c = pose0 - range0 when the clocks differ by > 1e6 s
  pilot_20261016/prepare_pilot.py           GT rows, RandomState(46) query draw over the GT rows
  pilot_20261016/city_settings_test.py      accum_depths / render_points (5-scan accumulation with SLAM poses)
  pilot_20261016/plaus_bounds.py            mounting vertical g = R_lidar_rgb^T [0, 0, -1]
  refill_20261016/make_zeroshot_refill_lists.py   legacy GPS viable filter (regression only)

Rows. Every `subsample`-th range_timelists entry, ALL kept (pilot frame_idx values are row indices). Per row:
  t_lidar  timelist stamp (LiDAR clock); scan = nearest pcd within scan_match_s (0.5 s);
  camera   nearest image of the source to t_lidar + dt (camera_ts = lidar_ts + dt), one dt per sequence;
  flags    has_gt_dep: interpolable SLAM pose at clock(t_lidar); has_gt_rgb: interpolable pose at the RGB pose time
           (gt_time 'image': clock(t_img - dt) of the match-purpose image; 'lidar': = has_gt_dep).
GT (camera pinhole frame, world = per-session SLAM map 'vivid:<seq>'):
  T_w_dep = SLAM(clock(t_lidar)) @ T_lidar_rgb ;  T_w_rgb = SLAM(clock(t_img - dt)) @ T_lidar_rgb  (gt_time image)
  computed as one stacked matmul like the pilot (gtpose @ T_LIDAR_CAM), so gt_time lidar + const clock equals the
  pilot gtpose_{seq}.npy @ T_lidar_rgb bit for bit (gate G-V1).
Clock models (vivid.pose_clock): const_pose0_minus_range0 (t + c, c = pose0 - range0 or 0), linear_fit
  (t + c0 + alpha + beta (t - r0), fitted keyframe-to-scan with the 100 ms scan period unwrapped; fit_pose_clock),
  legacy camera_dt (t + dt when the clocks differ by > 1e6 s, as build_frames).
Eligible rows (DB and queries) under every interp protocol: has_gt_dep and has_gt_rgb and a scan within 0.5 s.
  Legacy profiles with frame_pose nearest_0p5 (the old evaluation scripts) use ALL rows, as those scripts did.
GTTable.legacy keys (read by geometry.centre for legacy kf modes and by gates GR-3):
  'nearest_0p5' [N,4,4] + 'has_nearest_0p5' [N]  old build_frames rule (nearest pose < 0.5 s, LEGACY_DT_OFFSETS as
                                                 the LiDAR->pose offset in city, pose @ inv(inv(T_lidar_rgb)))
  'lidar3d' [N,3], 'lidar2d' [N,2]               interpolated SLAM LiDAR positions (pilot distances)
  'gps2d' [N,2]                                  timelist northing/easting; ONLY under protocol old:* (GPS is banned
                                                 under protocol new, so the key does not exist there)
GTTable.meta also carries per-row 'rgb_minus_lidar_s' (t_img - dt - t_lidar) and 'rgb_dep_disp_m' (|t_rgb - t_dep|,
  the v*dt displacement of RGB-in-b pairings recorded for the deferred Table IV).

Extensions beyond the contract (used by plugins/CLI; listed as open issues in the report):
  rgb_path(ref, variant), variant_from_id(seq, id), dt(seq), dt_info(seq), pose_clock(seq), eligible_rows(seq),
  exclude_positions(q, db),
  summary(seq), slam_lidar_pose(seq, t_pose), clock_info(seq); module-level read_pcd, render_points,
  lidar_to_depth_pinhole, fit_pose_clock, interp_slam, nearest_idx, legacy_viable_queries, viable_from_tops,
  refill_cache_path / load_refill_depths (the refill depth caches; renders equal them, so runs render).
  vivid.camera_source dicts accept a sequence name as key (overrides the environment key), so a legacy profile can
  give the pilot's per-sequence sources (campus_val1 vpr_raw for retrieval, campus_day1 img).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import api as A

DS = 'vivid'
ENVS = ('campus', 'city')
KNOWN_SEQS = ('campus_day1', 'campus_day2', 'campus_val1', 'campus_val2',
              'city_day1', 'city_day2', 'city_val1', 'city_val2')

# eval_zeroshot_refill.DT_OFFSETS verbatim (camera_ts = lidar_ts + dt). Used only for the legacy 'nearest_0p5' GT
# array, which reproduces the old scripts independently of the run's dt configuration.
LEGACY_DT_OFFSETS: Dict[str, float] = {
    'campus_day1': 1621837330.871562,
    'campus_day2': 1621837331.084855,
    'campus_val1': 1621837331.945752,
    'campus_val2': 1621837332.347116,
    'city_day1': 1621837331.171401,
    'city_day2': 1621837331.533491,
}

SOURCES = ('vpr_raw', 'img')
PINHOLE_OF_SOURCE = {'vpr_raw': 'vivid_fullres', 'img': 'vivid_pinhole'}
PINHOLE_SIZE = {'vivid_fullres': (1280, 1024), 'vivid_pinhole': (640, 512)}
CLOCK_SPLIT_S = 1e6          # gt_utils / build_frames: clocks differ when |pose0 - range0| > 1e6 s
NEAREST_POSE_S = 0.5         # legacy build_frames: nearest SLAM keyframe within 0.5 s
ACC_SCAN_MATCH_S = 0.05      # city_settings_test.accum_depths: neighbour pcd within 50 ms of its timelist stamp
LEGACY_VIABLE_K = 10         # old scripts: viable = top-10 contains a frame within 25 m (GPS)
DIRECTIONS = ('c2l', 'l2c', 'c2c', 'l2l')
USE_RENDER_MODULE = True     # use lc2rerun.render.project_zbuffer / edt_fill when that module provides them
DIAG_FORMAT = 'lc2rerun.dt_diag.clocks.v1'      # vivid.diag_file (tools/dt_diag.py clocks.json)
XS_FORMAT = 'lc2rerun.xsession_gt.v3'           # vivid.alignment_file under protocol new (tools/xsession_gt.py)
PASS_PAD_S = 0.25                               # a database row belongs to a pass whose (padded) time window holds it


def diag_clock_ab(c: Mapping[str, Any]) -> Tuple[float, float]:
    """(a, b) of one dt-diag clock entry {t_ref, dt_at_t_ref, slope}: camera_ts = lidar_ts + a + b * lidar_ts."""
    b = float(c['slope'])
    return float(c['dt_at_t_ref']) - b * float(c['t_ref']), b


def diag_clock_at(c: Mapping[str, Any], t) -> Any:
    return float(c['dt_at_t_ref']) + float(c['slope']) * (np.asarray(t, np.float64) - float(c['t_ref']))


def env_of(seq: str) -> str:
    if seq.startswith('campus'):
        return 'campus'
    if seq.startswith('city'):
        return 'city'
    raise A.ConfigError(f'VIVID sequence {seq!r} is neither campus_* nor city_*')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# File readers (exact ports)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def read_pcd(filepath) -> np.ndarray:
    """eval_zeroshot_refill.read_pcd: xyz float32 of the finite points with |x|+|y|+|z| > 0.1. Raises OSError on
    an empty file (a bundle listing placeholder) or a header that ends before DATA (the old loop never returned)."""
    with open(filepath, 'rb') as f:
        n_points, sizes, counts = 0, [], []
        while True:
            b = f.readline()
            if not b:
                raise OSError(f'{filepath}: no DATA line before end of file (empty or truncated pcd; a bundle '
                              'listing placeholder is not data)')
            line = b.decode('ascii').strip()
            if line.startswith('POINTS'):
                n_points = int(line.split()[1])
            elif line.startswith('SIZE'):
                sizes = [int(s) for s in line.split()[1:]]
            elif line.startswith('COUNT'):
                counts = [int(c) for c in line.split()[1:]]
            if line.startswith('DATA'):
                break
        point_size = sum(s * c for s, c in zip(sizes, counts)) if counts else sum(sizes)
        raw = f.read(n_points * point_size)
        if len(raw) != n_points * point_size:
            raise OSError(f'{filepath}: {len(raw)} data bytes for {n_points} points of {point_size} B (truncated)')
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_points, point_size)
    xyz = np.frombuffer(arr[:, :12].tobytes(), dtype=np.float32).reshape(n_points, 3)
    ok = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0.1)
    return xyz[ok]


def load_timelist(seq_dir: Path) -> np.ndarray:
    """range_timelists.txt as [N, 3] float64 (northing, easting, timestamp); lines with >= 3 fields (as
    load_timelists and the gt_utils callers)."""
    rows = []
    with open(Path(seq_dir) / 'range_timelists.txt') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def load_pose_rows(seq_dir: Path) -> np.ndarray:
    """gt_utils.gt_poses: np.array(sorted([float(v) for v in l.split()[:8]] ...)) (timestamp x y z qx qy qz qw)."""
    with open(Path(seq_dir) / 'poses' / 'poses.txt') as f:
        rows = [[float(v) for v in l.split()[:8]] for l in f if not l.startswith('#') and l.strip()]
    return np.array(sorted(rows), dtype=np.float64).reshape(-1, 8)


def load_poses_dict(seq_dir: Path) -> Tuple[np.ndarray, Dict[float, np.ndarray]]:
    """eval_zeroshot_refill.load_poses (dict keyed by timestamp; Rot.from_quat(...).as_matrix()) and its sorted keys."""
    from scipy.spatial.transform import Rotation as Rot
    poses: Dict[float, np.ndarray] = {}
    with open(Path(seq_dir) / 'poses' / 'poses.txt') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            p = line.strip().split()
            T = np.eye(4)
            T[:3, :3] = Rot.from_quat([float(p[4]), float(p[5]), float(p[6]), float(p[7])]).as_matrix()
            T[:3, 3] = [float(p[1]), float(p[2]), float(p[3])]
            poses[float(p[0])] = T
    return np.array(sorted(poses.keys())), poses


def nearest_idx(arr: np.ndarray, t) -> np.ndarray:
    """np.argmin(np.abs(arr - t)) for every t (arr sorted ascending); ties go to the lower index, as argmin."""
    arr = np.asarray(arr, dtype=np.float64)
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if len(arr) == 0:
        raise ValueError('nearest_idx on an empty array')
    j = np.searchsorted(arr, t).clip(1, max(len(arr) - 1, 1))
    if len(arr) == 1:
        return np.zeros(len(t), dtype=np.int64)
    lo = j - 1
    take_lo = np.abs(arr[lo] - t) <= np.abs(arr[j] - t)
    return np.where(take_lo, lo, j).astype(np.int64)


def interp_slam(P: np.ndarray, t: float, max_gap_s: float = 1.0) -> Optional[np.ndarray]:
    """gt_utils.gt_poses for one pose-clock time: None when t is outside the keyframes or inside a gap > max_gap_s
    (keyframes are added only while the vehicle moves, so stops have no GT)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    j = int(np.searchsorted(P[:, 0], t))
    if j == 0 or j >= len(P) or P[j, 0] - P[j - 1, 0] > max_gap_s:
        return None
    a = (t - P[j - 1, 0]) / (P[j, 0] - P[j - 1, 0])
    if not np.isfinite(a):
        return None
    T = np.eye(4)
    T[:3, :3] = Slerp([0, 1], Rot.from_quat(P[[j - 1, j], 4:8]))([a]).as_matrix()[0]
    T[:3, 3] = (1 - a) * P[j - 1, 1:4] + a * P[j, 1:4]
    return T


def interp_ok(P: np.ndarray, ts, max_gap_s: float = 1.0) -> np.ndarray:
    """Vectorised `interp_slam(P, t, max_gap_s) is not None` for every t (same searchsorted and gap rule)."""
    ts = np.atleast_1d(np.asarray(ts, dtype=np.float64))
    k = P[:, 0]
    j = np.searchsorted(k, ts)
    inside = (j > 0) & (j < len(k))
    jj = np.clip(j, 1, max(len(k) - 1, 1))
    gap = k[jj] - k[jj - 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (ts - k[jj - 1]) / gap
    return inside & (gap <= max_gap_s) & np.isfinite(a)


def fit_pose_clock(pose_ts: np.ndarray, range_ts: np.ndarray, *, iters: int = 6) -> Dict[str, float]:
    """Keyframe-to-scan clock fit (vivid.pose_clock linear_fit; dt_diag reports it).

    Keyframe stamps (pose clock) correspond to LiDAR scans. With c0 = pose0 - range0 (0 when the clocks agree), the
    residual of each keyframe to its nearest scan, (p - c0) - r_nearest, wraps at the scan period (100 ms) as the
    clocks drift; it is unwrapped in time order and fitted linearly with iterative outlier rejection:
        pose_time(t) = t + c0 + alpha + beta (t - r0).
    const_err_max_ms is the largest error of the constant model over the sequence (drift bound for Q8)."""
    p = np.sort(np.asarray(pose_ts, dtype=np.float64))
    r = np.sort(np.asarray(range_ts, dtype=np.float64))
    c0 = float(p[0] - r[0]) if abs(p[0] - r[0]) > CLOCK_SPLIT_S else 0.0
    q = p - c0
    res = q - r[nearest_idx(r, q)]
    period = float(np.median(np.diff(r))) if len(r) > 1 else 0.1
    res_u = np.unwrap(res, period=period)
    x = q - r[0]
    mask = np.ones(len(x), dtype=bool)
    alpha = beta = 0.0
    for _ in range(iters):
        if mask.sum() < 2:
            break
        beta, alpha = np.polyfit(x[mask], res_u[mask], 1)
        e = res_u - (alpha + beta * x)
        em = e[mask]
        mad = float(np.median(np.abs(em - np.median(em))))
        new = np.abs(e) <= max(5.0 * 1.4826 * mad, 0.002)
        if np.array_equal(new, mask):
            break
        mask = new
    e = res_u - (alpha + beta * x)
    span = float(r[-1] - r[0])
    return dict(c0=c0, alpha=float(alpha), beta=float(beta), r0=float(r[0]), period=period, n=int(len(p)),
                n_inliers=int(mask.sum()), resid_ms_std=float(1e3 * np.std(e[mask])),
                resid_ms_max=float(1e3 * np.abs(e[mask]).max()) if mask.any() else float('nan'),
                drift_ppm=float(beta * 1e6), span_s=span,
                const_err_max_ms=float(1e3 * max(abs(alpha), abs(alpha + beta * span))))


@dataclass(frozen=True)
class PoseClock:
    """LiDAR clock -> pose clock. const / camera_dt: t + c (the exact expression of gt_utils and build_frames);
    linear: t + c + alpha + beta (t - r0)."""
    kind: str
    c: float
    alpha: float = 0.0
    beta: float = 0.0
    r0: float = 0.0

    def __call__(self, t):
        if self.kind == 'linear':
            return t + self.c + (self.alpha + self.beta * (t - self.r0))
        return t + self.c

    def id(self) -> str:
        if self.kind == 'linear':
            return f'linear:c={self.c:.6f}:a={self.alpha:.9f}:b={self.beta:.12f}:r0={self.r0:.6f}'
        return f'{self.kind}:c={self.c:.6f}'


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Calibration and rendering (exact ports)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class Pinhole:
    name: str
    W: int
    H: int
    K_fisheye: np.ndarray
    D: np.ndarray
    K_pin: np.ndarray
    _maps: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def maps(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._maps is None:
            import cv2
            self._maps = cv2.fisheye.initUndistortRectifyMap(self.K_fisheye, self.D, np.eye(3), self.K_pin,
                                                             (self.W, self.H), cv2.CV_32FC1)
        return self._maps

    def undistort(self, img: np.ndarray) -> np.ndarray:
        import cv2
        m1, m2 = self.maps()
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR)


class VividCalib:
    """eval_zeroshot_refill.load_calibration for both resolutions (cam0 of rgblidar.yaml)."""

    def __init__(self, path):
        import yaml
        self.path = Path(path)
        blob = self.path.read_bytes()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        cam0 = yaml.safe_load(blob)['cam0']
        self.intrinsics = [float(v) for v in cam0['intrinsics']]
        self.T_lidar_rgb = np.array(cam0['T_lidar_rgb'], dtype=np.float64)   # camera points -> LiDAR frame
        self.T_cam_lidar = np.linalg.inv(np.array(cam0['T_lidar_rgb'], dtype=np.float64))
        self.D = np.array(cam0['distortion_coeffs'], dtype=np.float64).reshape(4, 1)
        self._pin: Dict[str, Pinhole] = {}

    def pinhole(self, name: str) -> Pinhole:
        if name not in PINHOLE_SIZE:
            raise ValueError(f'unknown VIVID pinhole {name!r} (known: {sorted(PINHOLE_SIZE)})')
        if name not in self._pin:
            import cv2
            fx, fy, cx, cy = self.intrinsics
            if name == 'vivid_fullres':
                K_fisheye = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            else:
                K_fisheye = np.array([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]], dtype=np.float64)
            W, H = PINHOLE_SIZE[name]
            K_pin = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K_fisheye, self.D, (W, H), np.eye(3),
                                                                           balance=0.0)
            self._pin[name] = Pinhole(name, W, H, K_fisheye, self.D, np.asarray(K_pin, dtype=np.float64))
        return self._pin[name]


def _render_module():
    if not USE_RENDER_MODULE:
        return None
    try:
        from .. import render as R
    except ImportError:
        return None
    if hasattr(R, 'project_zbuffer') and hasattr(R, 'edt_fill'):
        return R
    return None


def _zbuffer_local(pts_cam: np.ndarray, K: np.ndarray, W: int, H: int) -> np.ndarray:
    """lidar_to_depth_pinhole / render_points projection: z > 0.1, int truncation, far-first painting."""
    Z = pts_cam[:, 2]
    ok = Z > 0.1
    X, Y, Z = pts_cam[ok, 0], pts_cam[ok, 1], pts_cam[ok, 2]
    d = Z.astype(np.float32)
    u = (K[0, 0] * X / Z + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * Y / Z + K[1, 2]).astype(np.int32)
    ib = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, d = u[ib], v[ib], d[ib]
    depth = np.zeros((H, W), dtype=np.float32)
    order = np.argsort(-d)
    depth[v[order], u[order]] = d[order]
    return depth


def _edt_local(depth: np.ndarray, radius_px: int) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    raw_valid = depth > 0
    if raw_valid.any() and radius_px > 0:
        dist_nn, indices = distance_transform_edt(~raw_valid, return_indices=True)
        filled = depth[indices[0], indices[1]]
        filled[dist_nn > radius_px] = 0
        return filled
    return depth


def render_points(pts: np.ndarray, T_cam_lidar: np.ndarray, K: np.ndarray, W: int, H: int,
                  r_min: float = 0.5, r_max: float = 80.0, fill_px: int = 15, *, use_module: Optional[bool] = None
                  ) -> np.ndarray:
    """Points in the (centre) LiDAR frame -> float32 depth in the camera pinhole. Same arithmetic as
    eval_zeroshot_refill.lidar_to_depth_pinhole (float32 single scan) and city_settings_test.render_points (float64
    accumulated points): range filter r_min < r < r_max, T_cam_lidar, z-buffer, EDT nearest fill within fill_px."""
    r = np.linalg.norm(pts, axis=1)
    pts = pts[(r > r_min) & (r < r_max)]
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_cam = (T_cam_lidar @ pts_h.T).T
    R = _render_module() if use_module is None or use_module else None
    if R is not None:
        depth = np.asarray(R.project_zbuffer(pts_cam[:, :3], K, W, H), dtype=np.float32)
        if not (depth > 0).any() or fill_px <= 0:
            return depth
        return np.asarray(R.edt_fill(depth, fill_px), dtype=np.float32)
    return _edt_local(_zbuffer_local(pts_cam, K, W, H), fill_px)


def lidar_to_depth_pinhole(pcd_path, T_cam_lidar: np.ndarray, K: np.ndarray, W: int, H: int,
                           r_min: float = 0.5, r_max: float = 80.0, fill_px: int = 15, **kw) -> np.ndarray:
    """eval_zeroshot_refill.lidar_to_depth_pinhole with explicit parameters."""
    return render_points(read_pcd(pcd_path), T_cam_lidar, K, W, H, r_min, r_max, fill_px, **kw)


def refill_cache_path(lc2pp_root, seq: str, pinhole: str) -> Path:
    """The 2026-10-16 refill depth cache of a sequence (every row, s1, 15 px): results/zeroshot_vivid/
    {seq}_refill_20261016/cache/depth_maps_{fullres|pinhole}.pt. The s1 render of this adapter equals it bit for bit
    (tests/test_vivid.py checks it through the depths the pilot read from it), so runs render instead."""
    tag = 'fullres' if pinhole == 'vivid_fullres' else 'pinhole'
    return Path(lc2pp_root) / 'results' / 'zeroshot_vivid' / f'{seq}_refill_20261016' / 'cache' / f'depth_maps_{tag}.pt'


def load_refill_depths(path, rows: Optional[Sequence[int]] = None) -> Dict[int, np.ndarray]:
    """Read a refill depth cache (regression only). The file is one pickle of every row's float32 map (2.7-5.5 GB), so
    the whole file is loaded once; rows selects what is kept. Read-only."""
    import torch
    dms = torch.load(str(path), map_location='cpu', weights_only=False)['depth_maps']
    keep = range(len(dms)) if rows is None else rows
    out = {int(i): np.asarray(dms[int(i)], dtype=np.float32) for i in keep}
    del dms
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Query-list helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def viable_from_tops(q_rows: Sequence[int], top_rows: np.ndarray, centre_q: np.ndarray, centre_db: np.ndarray,
                     radius_m: float, n: Optional[int], seed: int) -> List[int]:
    """viable = queries whose candidate list holds a row within radius_m (positions indexed by row), then
    sorted(RandomState(seed).choice(viable, n, replace=False)) when more than n are viable (old scripts' draw)."""
    viable = [int(q) for qi, q in enumerate(q_rows)
              if np.any(np.linalg.norm(centre_db[np.asarray(top_rows[qi], dtype=int)] - centre_q[int(q)], axis=1)
                        < radius_m)]
    if n is not None and len(viable) > n:
        return sorted(np.random.RandomState(seed).choice(viable, n, replace=False).tolist())
    return viable


def legacy_viable_queries(features_path, direction: str, gps2d: np.ndarray, *, K: int = LEGACY_VIABLE_K,
                          n: int = 200, seed: int = 42, radius_m: float = 25.0) -> Tuple[List[int], int]:
    """make_zeroshot_refill_lists / eval_zeroshot_vivid_all viable rule (GPS, regression only): F.normalize'd CLS
    features over ALL rows, sim = q @ db.T, top-K by np.argsort(-sim), viable if a top-K frame lies within radius_m
    by 2D GPS, then RandomState(seed) draws n. Returns (queries, n_viable)."""
    import torch
    import torch.nn.functional as F
    f = torch.load(str(features_path), map_location='cpu', weights_only=False)
    cam = F.normalize(f['cam_feats'].float(), dim=1)
    lid = F.normalize(f['lid_feats'].float(), dim=1)
    if direction == 'c2l':
        sim = (cam @ lid.T).numpy()
    elif direction == 'l2c':
        sim = (lid @ cam.T).numpy()
    else:
        raise ValueError(f'legacy viable filter needs c2l or l2c, got {direction!r}')
    if sim.shape[0] != len(gps2d):
        raise A.ConfigError(f'{features_path}: {sim.shape[0]} feature rows but {len(gps2d)} frame rows')
    top = np.argsort(-sim, axis=1)[:, :K]
    d = np.linalg.norm(gps2d[:, None] - gps2d[None, :], axis=2)
    eligible = [q for q in range(sim.shape[0]) if np.any(d[q, top[q]] < radius_m)]
    if len(eligible) > n:
        return sorted(np.random.RandomState(seed).choice(eligible, n, replace=False).tolist()), len(eligible)
    return eligible, len(eligible)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# The adapter
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(eq=False)
class _Seq:
    seq: str
    env: str
    dir: Path
    tl: np.ndarray                 # [N_all, 3] northing, easting, LiDAR stamp
    P: np.ndarray                  # [M, 8] sorted SLAM keyframes (pose clock)
    pcd_ts: np.ndarray             # sorted pcd stamps
    pcd_paths: List[Path]
    rows: np.ndarray               # timelist index of each row
    poses_hash: str


class VividAdapter:
    """api.DatasetAdapter for VIVID under one RunConfig. Deterministic; caches live in memory only."""
    name = DS

    def __init__(self, cfg: A.RunConfig):
        self.cfg = cfg
        self.vc: A.VividCfg = cfg.vivid
        self.root = Path(cfg.roots.vivid)
        self.vpr_root = Path(cfg.roots.vivid_vpr)
        self._calib: Optional[VividCalib] = None
        self._seqs: Dict[str, _Seq] = {}
        self._imgs: Dict[Tuple[str, str], Tuple[np.ndarray, List[Path]]] = {}
        self._tables: Dict[str, Tuple[A.FrameTable, A.GTTable]] = {}
        self._clocks: Dict[str, Tuple[PoseClock, Dict[str, Any]]] = {}
        self._lidar_all: Dict[str, List[Optional[np.ndarray]]] = {}
        self._fitted: Optional[Dict[str, float]] = None
        self._line: Optional[Dict[str, Any]] = None
        self._align: Optional[Dict[str, Any]] = None
        self._diag: Optional[Dict[str, Any]] = None
        self._queries: Dict[str, A.QueryList] = {}

    # ── configuration helpers ────────────────────────────────────────────────────────────────────────────────
    @property
    def legacy_all_rows(self) -> bool:
        """Old evaluation scripts (frame_pose nearest_0p5) drew DB and queries from every row, pose or not."""
        return self.cfg.is_legacy and self.vc.frame_pose == 'nearest_0p5'

    @property
    def calibration(self) -> VividCalib:
        if self._calib is None:
            self._calib = VividCalib(self.cfg.roots.vivid_calib)
        return self._calib

    def _source(self, seq: str, purpose: str) -> str:
        if purpose not in ('match', 'retrieval', 'train'):
            raise ValueError(f'purpose must be match|retrieval|train, got {purpose!r}')
        d = getattr(self.vc.camera_source, purpose)
        src = d.get(seq, d.get(env_of(seq)))
        if src not in SOURCES:
            raise A.ConfigError(f'vivid.camera_source.{purpose} gives {src!r} for {seq} (allowed {SOURCES})')
        return src

    def _source_dir(self, seq: str, source: str) -> Path:
        return self.vpr_root / seq / 'raw' if source == 'vpr_raw' else self.root / seq / 'img'

    def _load_fitted(self) -> Dict[str, float]:
        if self._fitted is None:
            path = self.vc.dt_fitted_file
            if not path or not Path(path).exists():
                raise A.ConfigError(f'vivid.dt_source fitted needs an existing dt_fitted_file (got {path!r})')
            blob = json.loads(Path(path).read_text())
            if isinstance(blob, dict) and isinstance(blob.get('dt'), dict):
                blob = blob['dt']
            out: Dict[str, float] = {}
            if isinstance(blob, dict) and 'seq' in blob and 'dt' in blob:      # one dt_diag output
                out[str(blob['seq'])] = float(blob['dt'])
            elif isinstance(blob, dict):
                for k, v in blob.items():
                    if isinstance(v, (int, float)):
                        out[str(k)] = float(v)
                    elif isinstance(v, dict) and isinstance(v.get('dt'), (int, float)):
                        out[str(k)] = float(v['dt'])
            self._fitted = out
        return self._fitted

    def clock_line(self) -> Dict[str, Any]:
        """dt_source line: least-squares line through the first-frame offsets (first img_timelists stamp - first
        range_timelists stamp) of vivid.dt_line_seqs, against the first range stamp (LiDAR device clock). The LiDAR
        was never switched off on the recording day (author, 2026-10-17), so one device clock spans every sequence."""
        if self._line is None:
            t0, off, used = [], [], []
            for s in self.vc.dt_line_seqs:
                d = self.root / s
                with open(d / 'img_timelists.txt') as fi, open(d / 'range_timelists.txt') as fr:
                    i0 = float(fi.readline().split()[2])
                    r0 = float(fr.readline().split()[2])
                t0.append(r0)
                off.append(i0 - r0)
                used.append(s)
            t0, off = np.asarray(t0), np.asarray(off)
            if len(t0) < 3:
                raise A.ConfigError(f'vivid.dt_line_seqs needs at least 3 sequences, got {used}')
            # centre the abscissa so the fit is well conditioned (offsets are ~1.6e9 s)
            tm = float(t0.mean())
            b, a_c = np.polyfit(t0 - tm, off - off.mean(), 1)
            a = float(off.mean() + a_c - b * tm)
            res = off - (a + b * t0)
            self._line = dict(a=a, b=float(b), seqs=used, first_scan_ts=t0.tolist(), first_frame_offset=off.tolist(),
                              resid_ms=(res * 1e3).round(3).tolist(), ppm=float(b * 1e6))
        return self._line

    # ── dt-diag clocks (GT v3) ───────────────────────────────────────────────────────────────────────────────
    def _load_diag(self) -> Dict[str, Any]:
        """vivid.diag_file: clocks.json of tools/dt_diag.py (format lc2rerun.dt_diag.clocks.v1)."""
        if self._diag is None:
            path = self.vc.diag_file
            if not path or not Path(path).exists():
                raise A.ConfigError(f'vivid.dt_source / pose_time diag need an existing vivid.diag_file (dt-diag '
                                    f'clocks.json); got {path!r}')
            blob = json.loads(Path(path).read_text())
            if blob.get('format') != DIAG_FORMAT:
                raise A.ConfigError(f'{path}: not a dt-diag clocks file (format {blob.get("format")!r}, need '
                                    f'{DIAG_FORMAT})')
            blob['_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            self._diag = blob
        return self._diag

    def diag_session(self, seq: str) -> Dict[str, Any]:
        s = self._load_diag()['sessions'].get(seq)
        if s is None:
            raise A.ConfigError(f'{self.vc.diag_file}: no dt-diag clock for VIVID {seq}')
        return s

    def diag_cam_clock(self, seq: str) -> Tuple[float, float]:
        """The rigid camera clock of dt-diag (raw scan at its stamp, the harness depth model) as (a, b)."""
        return diag_clock_ab(self.diag_session(seq)['camera_dt']['rigid'])

    def diag_slam(self, seq: str) -> Dict[str, float]:
        """SLAM pose time of dt-diag: a_slam, b (DT_slam(t) = a_slam + b t) and e = DT_slam - DT_rigid (s), so that
        T_w_rgb = SLAM(clock((t_img - a_slam) / (1 + b))) and T_w_dep = SLAM(clock(t_lidar - e))."""
        s = self.diag_session(seq)
        if 'dt_slam' not in s:
            raise A.ConfigError(f'{self.vc.diag_file}: no dt_slam (SLAM pose time) for VIVID {seq}')
        ds, rg = s['dt_slam'], s['camera_dt']['rigid']
        a_s, b = diag_clock_ab(ds)
        if abs(b - float(rg['slope'])) > 1e-12:
            raise A.ConfigError(f'{self.vc.diag_file}: dt_slam and the rigid clock of {seq} have different slopes')
        e = float(diag_clock_at(ds, ds['t_ref']) - diag_clock_at(rg, ds['t_ref']))
        return dict(a_slam=a_s, b=b, e=e, delta=1e-3 * float(ds['delta_ms']), method=str(ds.get('method')))

    def _pose_times(self, seq: str, t_lidar: np.ndarray, t_img: np.ndarray, dt: float, drift: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """LiDAR device times whose pose-clock image gives T_w_dep and T_w_rgb (vivid.pose_time).
        stamp: t_lidar and the image time under the run's camera clock, (t_img - dt) / (1 + drift) (the expression of
        every earlier run, bit for bit). diag: t_lidar - e and (t_img - a_slam) / (1 + b) (dt-diag DT_slam)."""
        if self.vc.pose_time == 'stamp':
            return t_lidar, (t_img - dt) / (1.0 + drift)
        if self.vc.pose_time == 'diag':
            d = self.diag_slam(seq)
            return t_lidar - d['e'], (t_img - d['a_slam']) / (1.0 + d['b'])
        raise A.ConfigError(f'unknown vivid.pose_time {self.vc.pose_time!r}')

    def rgb_pose_at_image(self, seq: str, t_img: float) -> Optional[np.ndarray]:
        """T_w_rgb (session SLAM frame) of an arbitrary image stamp under this config's camera clock and pose time:
        the GT of an image that another run chose (e.g. the pilot's same-timestamp pairs in gate GR-1), not of the
        image this run pairs with the row. None outside the SLAM coverage. Within-session world (no alignment)."""
        S = self._seq(seq)
        dt, drift = self.cam_clock(seq)
        t_rgb = self._pose_times(seq, np.zeros(1), np.array([float(t_img)]), dt, drift)[1][0]
        T = interp_slam(S.P, self.pose_clock(seq)(t_rgb), self.vc.max_gap_s)
        return None if T is None else T @ self.calibration.T_lidar_rgb

    def cam_clock(self, seq: str) -> Tuple[float, float]:
        """(a, b) with camera_ts = lidar_ts + a + b * lidar_ts; b = 0 for the constant dt sources."""
        if self.vc.dt_source == 'line':
            if seq not in self.vc.dt_line_seqs:
                raise A.ConfigError(f'VIVID {seq} is not in vivid.dt_line_seqs (recorded on another day)')
            L = self.clock_line()
            return L['a'], L['b']
        if self.vc.dt_source == 'diag':
            return self.diag_cam_clock(seq)
        return self.dt(seq), 0.0

    def dt_info(self, seq: str) -> Dict[str, Any]:
        """The ONE camera offset of a sequence (camera_ts = lidar_ts + dt), used for match, retrieval, train and GT.
        Under dt_source line the value is the line at the sequence's middle scan (for reports); cam_clock gives the
        clock that rows and camera variants use."""
        src = self.vc.dt_source
        if src == 'line':
            if seq not in self.vc.dt_line_seqs:
                raise A.ConfigError(f'no camera dt for VIVID {seq} under dt_source line: {seq} is not in '
                                    f'vivid.dt_line_seqs')
            L = self.clock_line()
            S = self._seq(seq)
            tm = float(np.median(S.tl[:, 2]))
            return dict(value=L['a'] + L['b'] * tm, source='line', a=L['a'], b=L['b'], ppm=L['ppm'], t_mid=tm)
        if src == 'diag':
            S = self._seq(seq)
            tm = float(np.median(S.tl[:, 2]))
            rg = self.diag_session(seq)['camera_dt']['rigid']
            a, b = diag_clock_ab(rg)
            return dict(value=a + b * tm, source=f'diag:{self.vc.diag_file}', a=a, b=b, ppm=b * 1e6, t_mid=tm,
                        t_ref=float(rg['t_ref']), sigma_ms=float(rg.get('sigma_ms', float('nan'))),
                        n=int(rg.get('n', 0)), convention='rigid')
        if src == 'eval':
            v, used = self.vc.dt_offset.get(seq), 'eval'
        elif src == 'march':
            if seq in self.vc.dt_march:
                v, used = self.vc.dt_march[seq], 'march'
            else:
                v, used = self.vc.dt_offset.get(seq), 'eval'
        elif src == 'fitted':
            v, used = self._load_fitted().get(seq), f'fitted:{self.vc.dt_fitted_file}'
        else:
            raise A.ConfigError(f'unknown vivid.dt_source {src!r}')
        if v is None:
            raise A.ConfigError(f'no camera dt for VIVID {seq} under dt_source {src!r}; calibrate it (dt-diag) and '
                                f'use dt_source fitted with a file containing {seq}')
        return dict(value=float(v), source=used)

    def dt(self, seq: str) -> float:
        return self.dt_info(seq)['value']

    def _map_session(self, seq: str) -> str:
        db = self.vc.db
        if db == 'within':
            return seq
        if not db.startswith('cross:'):
            raise A.ConfigError(f"vivid.db must be 'within' or 'cross:<session>', got {db!r}")
        m = db[6:]
        return self.vc.train_seq[env_of(seq)] if m in ('train', '') else m

    def _alignment(self) -> Dict[str, Any]:
        """vivid.alignment_file (cross-session DB, Q2), normalised to {kind, path, sha256, sessions: {query_seq: ...}}.
          per_pass (GT v3, protocol new): format lc2rerun.xsession_gt.v3 (tools/xsession_gt.py), sessions[q] = {map,
                   convention, clocks, rows: {row: {t_lidar, row_pass, passes: [{pass_id, db_lidar_t [t0, t1],
                   T_map_seq 4x4, gate, ...}]}}}: one alignment per query row and database pass (no GPS).
          rigid    the old {query_seq: {"map": map_seq, "T_map_seq": 4x4}} single-transform format: legacy-only (a
                   rigid session alignment does not hold on VIVID; it is refused under protocol new)."""
        if self._align is None:
            path = self.vc.alignment_file
            if not path or not Path(path).exists():
                raise A.ConfigError(f'vivid.db {self.vc.db!r} needs an existing alignment_file (got {path!r}); a '
                                    'cross-session VIVID database is refused until a no-GPS alignment exists')
            raw = Path(path).read_bytes()
            blob = json.loads(raw)
            sha = hashlib.sha256(raw).hexdigest()
            if isinstance(blob, dict) and blob.get('format') == XS_FORMAT:
                self._align = dict(kind='per_pass', path=str(path), sha256=sha, sessions=blob['sessions'],
                                   gate=blob.get('gate'))
            else:
                if not self.cfg.is_legacy:
                    raise A.ConfigError(f'{path}: a single rigid session alignment (the old alignment_file format) is '
                                        f'legacy-only; protocol new needs the per-row, per-pass GT v3 file '
                                        f'({XS_FORMAT}, tools/xsession_gt.py)')
                self._align = dict(kind='rigid', path=str(path), sha256=sha, sessions=blob)
        return self._align

    def _xs_session(self, seq: str) -> Optional[Dict[str, Any]]:
        """The cross-session GT entry of a query session, or None when seq is not evaluated cross-session."""
        if self.vc.db == 'within' or seq not in self.vc.eval_seqs or self._map_session(seq) == seq:
            return None
        al = self._alignment()
        m = self._map_session(seq)
        s = al['sessions'].get(seq)
        if not s or s.get('map') != m:
            raise A.ConfigError(f'alignment_file has no {seq} -> {m} alignment')
        return s

    def gate_rows(self, seq: str) -> Optional[List[int]]:
        """Rows of a cross-session query session whose GT v3 passes the gate (every database pass within 40 m passes
        G1-G5); None when seq has no per-pass GT."""
        s = self._xs_session(seq)
        if s is None or self._alignment()['kind'] != 'per_pass':
            return None
        return sorted(int(r) for r, v in s['rows'].items() if v.get('row_pass'))

    # ── raw sequence data ────────────────────────────────────────────────────────────────────────────────────
    def _seq(self, seq: str) -> _Seq:
        if seq not in self._seqs:
            env = env_of(seq)
            d = self.root / seq
            if not (d / 'range_timelists.txt').exists():
                raise FileNotFoundError(f'VIVID {seq}: {d / "range_timelists.txt"} missing')
            tl = load_timelist(d)
            P = load_pose_rows(d)
            pcd = {float(p.stem): p for p in sorted((d / 'pcd').glob('*.pcd'))}
            pcd_ts = np.array(sorted(pcd))
            rows = np.arange(0, len(tl), int(self.vc.subsample), dtype=np.int64)
            self._seqs[seq] = _Seq(seq, env, d, tl, P, pcd_ts, [pcd[t] for t in pcd_ts], rows, A.stable_hash(P, 16))
        return self._seqs[seq]

    def _img_index(self, seq: str, source: str) -> Tuple[np.ndarray, List[Path]]:
        key = (seq, source)
        if key not in self._imgs:
            d = self._source_dir(seq, source)
            m = {float(p.stem): p for p in sorted(d.glob('*.png'))}
            if not m:
                raise FileNotFoundError(f'VIVID {seq}: no camera images for source {source!r} in {d}')
            ts = np.array(sorted(m))
            self._imgs[key] = (ts, [m[t] for t in ts])
        return self._imgs[key]

    def pose_clock(self, seq: str) -> PoseClock:
        return self._clock(seq)[0]

    def clock_info(self, seq: str) -> Dict[str, Any]:
        return dict(self._clock(seq)[1])

    def _clock(self, seq: str) -> Tuple[PoseClock, Dict[str, Any]]:
        if seq not in self._clocks:
            S = self._seq(seq)
            split = abs(S.P[0, 0] - S.tl[0, 2]) > CLOCK_SPLIT_S
            kind = self.vc.pose_clock
            if kind == 'const_pose0_minus_range0':
                c = (S.P[0, 0] - S.tl[0, 2]) if split else 0.0      # gt_utils expression
                clk, info = PoseClock('const', float(c)), dict(kind='const', c=float(c))
            elif kind == 'linear_fit':
                fit = fit_pose_clock(S.P[:, 0], S.tl[:, 2])
                clk = PoseClock('linear', fit['c0'], fit['alpha'], fit['beta'], fit['r0'])
                info = dict(kind='linear', **fit)
            elif kind == 'camera_dt':                                # legacy build_frames: camera DT as clock offset
                c = self.dt(seq) if split else 0.0
                clk, info = PoseClock('camera_dt', float(c)), dict(kind='camera_dt', c=float(c))
            else:
                raise A.ConfigError(f'unknown vivid.pose_clock {kind!r}')
            if kind != 'linear_fit':
                info['drift'] = fit_pose_clock(S.P[:, 0], S.tl[:, 2])   # drift bound of the constant model (Q8)
            self._clocks[seq] = (clk, info)
        return self._clocks[seq]

    def slam_lidar_pose(self, seq: str, t_pose: float) -> Optional[np.ndarray]:
        """Interpolated SLAM pose of the LiDAR frame at a pose-clock time (interp rule), or None."""
        return interp_slam(self._seq(seq).P, t_pose, self.vc.max_gap_s)

    # ── frame and GT tables ──────────────────────────────────────────────────────────────────────────────────
    def _nearest_pose(self, seq: str, ts_adj: np.ndarray) -> Tuple[List[Optional[np.ndarray]], np.ndarray]:
        """Legacy build_frames rule: nearest keyframe of the load_poses dict within 0.5 s (no interpolation)."""
        pose_ts, poses = self._poses_dict(seq)
        k = nearest_idx(pose_ts, ts_adj)
        ok = np.abs(pose_ts[k] - ts_adj) < NEAREST_POSE_S
        return [poses[pose_ts[kk]] if o else None for kk, o in zip(k, ok)], ok

    def _poses_dict(self, seq: str):
        S = self._seq(seq)
        if not hasattr(S, '_pd'):
            S._pd = load_poses_dict(S.dir)   # type: ignore[attr-defined]
        return S._pd                          # type: ignore[attr-defined]

    def _build(self, seq: str) -> Tuple[A.FrameTable, A.GTTable]:
        if seq in self._tables:
            return self._tables[seq]
        S = self._seq(seq)
        dt_inf = self.dt_info(seq)
        dt, drift = self.cam_clock(seq)          # camera_ts = lidar_ts + dt + drift * lidar_ts
        clk, clk_info = self._clock(seq)
        cal = self.calibration
        t_lidar = S.tl[S.rows, 2]
        N = len(t_lidar)
        # scans: nearest pcd within scan_match_s (eval_zeroshot_refill: |pcd_ts - ts| > 0.5 -> zero depth)
        ks = nearest_idx(S.pcd_ts, t_lidar)
        scan_dt = np.abs(S.pcd_ts[ks] - t_lidar)
        scan_ok = scan_dt <= self.vc.scan_match_s
        # match-purpose camera: nearest image to t_lidar + dt
        src = self._source(seq, 'match')
        img_ts, img_paths = self._img_index(seq, src)
        cam_t = t_lidar + dt + drift * t_lidar
        kc = nearest_idx(img_ts, cam_t)
        t_img = img_ts[kc]
        t_rgb_lidar = (t_img - dt) / (1.0 + drift)                 # image time in the LiDAR clock
        # GT (vivid.pose_time: stamp = the earlier model, bit for bit; diag = dt-diag SLAM pose time)
        gt_time = self.vc.gt_time
        if self.vc.frame_pose == 'interp':
            t_dep_pose, t_rgb_pose = self._pose_times(seq, t_lidar, t_img, dt, drift)
            slam_dep = [interp_slam(S.P, clk(t), self.vc.max_gap_s) for t in t_dep_pose]
            slam_rgb = ([interp_slam(S.P, clk(t), self.vc.max_gap_s) for t in t_rgb_pose] if gt_time == 'image'
                        else slam_dep)
            to_cam = cal.T_lidar_rgb                               # pilot: gtpose @ T_LIDAR_CAM (yaml T_lidar_rgb)
        elif self.vc.frame_pose == 'nearest_0p5':
            if self.vc.pose_time != 'stamp':
                raise A.ConfigError('vivid.frame_pose nearest_0p5 (legacy) needs pose_time stamp')
            t_dep_pose, t_rgb_pose = t_lidar, t_rgb_lidar
            slam_dep = self._nearest_pose(seq, np.array([clk(t) for t in t_lidar]))[0]
            slam_rgb = (self._nearest_pose(seq, np.array([clk(t) for t in t_rgb_lidar]))[0] if gt_time == 'image'
                        else slam_dep)
            to_cam = np.linalg.inv(cal.T_cam_lidar)                # old scripts: pose @ inv(calib.T_cam_lidar)
        else:
            raise A.ConfigError(f'unknown vivid.frame_pose {self.vc.frame_pose!r}')
        has_dep = np.array([T is not None for T in slam_dep])
        has_rgb = np.array([T is not None for T in slam_rgb])
        per_row = self.vc.frame_pose == 'nearest_0p5'              # old scripts: one 2D matmul per frame
        T_w_dep = self._stack_cam(slam_dep, has_dep, to_cam, per_row)
        T_w_rgb = T_w_dep if slam_rgb is slam_dep else self._stack_cam(slam_rgb, has_rgb, to_cam, per_row)
        # legacy arrays
        legacy: Dict[str, np.ndarray] = {}
        off = LEGACY_DT_OFFSETS[seq] if (seq in LEGACY_DT_OFFSETS and abs(self._poses_dict(seq)[0][0] - S.tl[0, 2])
                                         > CLOCK_SPLIT_S) else 0.0
        near, near_ok = self._nearest_pose(seq, t_lidar + off)
        T_lc_old = np.linalg.inv(cal.T_cam_lidar)
        nl = np.full((N, 4, 4), np.nan)
        for i, T in enumerate(near):
            if T is not None:
                nl[i] = T @ T_lc_old
        legacy['nearest_0p5'], legacy['has_nearest_0p5'] = nl, near_ok
        if self.vc.frame_pose == 'interp':
            lid3 = np.full((N, 3), np.nan)
            for i, T in enumerate(slam_dep):
                if T is not None:
                    lid3[i] = T[:3, 3]
        else:
            lid3 = np.full((N, 3), np.nan)
            for i, T in enumerate([interp_slam(S.P, clk(t), self.vc.max_gap_s) for t in t_lidar]):
                if T is not None:
                    lid3[i] = T[:3, 3]
        legacy['lidar3d'], legacy['lidar2d'] = lid3, lid3[:, :2].copy()
        if self.cfg.is_legacy:
            legacy['gps2d'] = S.tl[S.rows, :2].copy()             # GPS: legacy profiles only (settled decision)
        world_id = f'{DS}:{seq}'
        per_pass: Optional[Dict[str, Any]] = None
        xs = self._xs_session(seq)
        if xs is not None:
            al = self._alignment()
            m = self._map_session(seq)
            if al['kind'] == 'rigid':                                  # legacy single transform
                Al = np.asarray(xs['T_map_seq'], dtype=np.float64).reshape(4, 4)
                T_w_dep = Al @ T_w_dep
                T_w_rgb = T_w_dep if gt_time != 'image' else Al @ T_w_rgb
                legacy['nearest_0p5'] = Al @ legacy['nearest_0p5']
                lid3 = (Al[:3, :3] @ lid3.T).T + Al[:3, 3]
                legacy['lidar3d'], legacy['lidar2d'] = lid3, lid3[:, :2].copy()
                world_id = f'{DS}:{m}'
            else:                                                      # GT v3: one alignment per row and pass
                T_w_rgb, T_w_dep, has_rgb, has_dep, per_pass, lid3 = self._apply_per_pass(
                    seq, m, xs, t_lidar, T_w_rgb, T_w_dep, has_rgb, has_dep, lid3, gt_time)
                legacy['lidar3d'], legacy['lidar2d'] = lid3, lid3[:, :2].copy()
                legacy['nearest_0p5'] = np.full_like(legacy['nearest_0p5'], np.nan)   # no legacy GT across sessions
                legacy['has_nearest_0p5'] = np.zeros(N, dtype=bool)
                world_id = f'{DS}:{m}#perpass:{seq}'
        rule = dict(ds=DS, seq=seq, subsample=int(self.vc.subsample), scan_match_s=float(self.vc.scan_match_s),
                    cam_source=src, dt=dt, dt_source=dt_inf['source'], frame_pose=self.vc.frame_pose,
                    gt_time=gt_time, max_gap_s=float(self.vc.max_gap_s), clock=clk.id(), poses=S.poses_hash,
                    n_timelist=int(len(S.tl)))
        if drift:
            rule['cam_drift'] = float(drift)
        if self.vc.dt_source == 'diag' or self.vc.pose_time == 'diag':
            rule['diag_file_sha256'] = self._load_diag()['_sha256']
        if self.vc.pose_time != 'stamp':
            ps_ = self.diag_slam(seq)
            rule['pose_time'] = dict(kind=self.vc.pose_time, e=ps_['e'], a_slam=ps_['a_slam'], b=ps_['b'])
        if per_pass is not None:
            rule['xsession_gt'] = dict(sha256=self._alignment()['sha256'], map=per_pass['map'])
        frames = []
        for i in range(N):
            frames.append(A.Frame(
                idx=i, t_ref=float(t_lidar[i]), t_lidar=float(t_lidar[i]), t_cam=float(t_img[i]),
                cam_path=str(img_paths[kc[i]]), scan_path=str(S.pcd_paths[ks[i]]) if scan_ok[i] else None,
                has_gt_dep=bool(has_dep[i]), has_gt_rgb=bool(has_rgb[i]),
                extra=dict(raw_idx=int(S.rows[i]), scan_dt=float(scan_dt[i]), cam_dt=float(t_img[i] - cam_t[i]),
                           cam_source=src)))
        ft = A.FrameTable(DS, seq, frames, rule)
        disp = np.linalg.norm(T_w_rgb[:, :3, 3] - T_w_dep[:, :3, 3], axis=1)
        gt_rule = dict(rule, world_id=world_id, calib=cal.sha256, T_lidar_rgb=cal.T_lidar_rgb,
                       protocol_legacy=bool(self.cfg.is_legacy),
                       alignment=(self.vc.alignment_file if world_id != f'{DS}:{seq}' else None))
        meta = dict(dt=dt, cam_drift=float(drift), dt_source=dt_inf['source'], clock=clk_info, gt_time=gt_time,
                    frame_pose=self.vc.frame_pose, max_gap_s=float(self.vc.max_gap_s),
                    rgb_source=src, n_rows=N, n_dep=int(has_dep.sum()), n_rgb=int(has_rgb.sum()),
                    n_both=int((has_dep & has_rgb).sum()), n_scan=int(scan_ok.sum()),
                    rgb_minus_lidar_s=(t_rgb_lidar - t_lidar), rgb_dep_disp_m=disp,
                    legacy_keys=sorted(legacy), t_lidar=np.asarray(t_lidar, np.float64).copy(),
                    pose_time=self.vc.pose_time, t_dep_pose_minus_lidar_s=np.asarray(t_dep_pose - t_lidar),
                    t_rgb_pose_minus_lidar_s=np.asarray(t_rgb_pose - t_lidar))
        if per_pass is not None:
            meta['per_pass'] = per_pass
        gt = A.GTTable(DS, seq, A.stable_hash(gt_rule, 16), world_id, T_w_rgb, T_w_dep, has_rgb, has_dep, legacy,
                       meta=meta)
        self._tables[seq] = (ft, gt)
        return ft, gt

    def _apply_per_pass(self, seq: str, m: str, xs: Mapping[str, Any], t_lidar: np.ndarray, T_w_rgb: np.ndarray,
                        T_w_dep: np.ndarray, has_rgb: np.ndarray, has_dep: np.ndarray, lid3: np.ndarray, gt_time: str):
        """GT v3 of a cross-session query session: for every row with a gate-passing GT (every pass passes G1-G5),
        one pose pair per database pass, T_w_*^map(pass) = T_map_seq(row, pass) @ T_w_*^query (the session's own GT
        under this config's clock and pose time). The table's T_w_rgb / T_w_dep hold the primary pass (pass 0, the
        database pass nearest to the query); rows without a gate-passing GT lose their GT flags (they leave the
        query pool). Returns (T_w_rgb, T_w_dep, has_rgb, has_dep, per_pass, lid3)."""
        al = self._alignment()
        if not self.cfg.is_legacy:
            conv = xs.get('convention')
            if conv == 'slam' and self.vc.pose_time != 'diag':
                raise A.ConfigError(f'{al["path"]}: the {seq} GT was built in the SLAM pose-time convention; it needs '
                                    'vivid.pose_time diag')
            ck = (xs.get('clocks') or {}).get('sha256')
            if conv == 'slam' and ck and ck != self._load_diag()['_sha256']:
                raise A.ConfigError(f'{al["path"]}: the {seq} GT was built with another clocks file than '
                                    f'vivid.diag_file {self.vc.diag_file}')
        N = len(t_lidar)
        rows = xs['rows']
        nT_rgb = np.full_like(T_w_rgb, np.nan)
        nT_dep = np.full_like(T_w_dep, np.nan)
        n_has_rgb = np.zeros(N, dtype=bool)
        n_has_dep = np.zeros(N, dtype=bool)
        nlid = np.full_like(lid3, np.nan)
        passes: Dict[int, List[Dict[str, Any]]] = {}
        n_gate_fail = n_no_entry = 0
        for i in range(N):
            v = rows.get(str(i))
            if v is None:
                n_no_entry += 1
                continue
            if abs(float(v['t_lidar']) - float(t_lidar[i])) > 1e-6:
                raise A.ConfigError(f'{al["path"]}: {seq} row {i} stamp {v["t_lidar"]} != frame table {t_lidar[i]} '
                                    '(the GT file was built for another row definition)')
            if not (v.get('row_pass') and has_rgb[i] and has_dep[i]):
                n_gate_fail += int(not v.get('row_pass'))
                continue
            plist = []
            for p in sorted(v['passes'], key=lambda p: int(p['pass_i'])):
                Al = np.asarray(p['T_map_seq'], dtype=np.float64).reshape(4, 4)
                t0, t1 = (float(x) for x in p['db_lidar_t'])
                Tr = Al @ T_w_rgb[i]
                Td = Al @ T_w_dep[i]
                plist.append(dict(pass_id=str(p['pass_id']), t0=t0 - PASS_PAD_S, t1=t1 + PASS_PAD_S,
                                  T_w_rgb=Tr if gt_time == 'image' else Td, T_w_dep=Td, primary=int(p['pass_i']) == 0))
            if not plist:
                continue
            passes[i] = plist
            nT_rgb[i], nT_dep[i] = plist[0]['T_w_rgb'], plist[0]['T_w_dep']
            n_has_rgb[i] = n_has_dep[i] = True
            P0 = np.asarray(v['passes'][0]['T_map_seq'], dtype=np.float64).reshape(4, 4)
            if np.isfinite(lid3[i]).all():
                nlid[i] = P0[:3, :3] @ lid3[i] + P0[:3, 3]
        per_pass = dict(map=m, query=seq, file=al['path'], sha256=al['sha256'], pad_s=PASS_PAD_S, rows=passes,
                        n_rows_gt=len(passes), n_rows_gate_fail=n_gate_fail, n_rows_not_in_file=n_no_entry,
                        convention=xs.get('convention'))
        return nT_rgb, nT_dep, n_has_rgb, n_has_dep, per_pass, nlid

    @staticmethod
    def _stack_cam(slam: List[Optional[np.ndarray]], ok: np.ndarray, to_cam: np.ndarray,
                   per_row: bool = False) -> np.ndarray:
        out = np.full((len(slam), 4, 4), np.nan)
        if per_row:
            for i, T in enumerate(slam):
                if T is not None:
                    out[i] = T @ to_cam
        elif ok.any():
            out[ok] = np.stack([T for T in slam if T is not None]) @ to_cam   # stacked, as the pilot
        return out

    # ── contract: DatasetAdapter ─────────────────────────────────────────────────────────────────────────────
    def sequences(self, role: str) -> List[str]:
        ev = list(self.vc.eval_seqs)
        if role == 'eval':
            return ev
        if role == 'train':
            out = []
            for s in ev:
                t = self.vc.train_seq.get(env_of(s))
                if t and t not in out:
                    out.append(t)
            return out
        if role == 'map':
            out = []
            for s in ev:
                m = self._map_session(s)
                if m not in out:
                    out.append(m)
            return out
        raise ValueError(f"role must be 'eval' | 'train' | 'map', got {role!r}")

    def frame_table(self, seq: str) -> A.FrameTable:
        return self._build(seq)[0]

    def gt_table(self, seq: str) -> A.GTTable:
        return self._build(seq)[1]

    def cam_variant(self, seq: str, purpose: str) -> A.CamVariant:
        src = self._source(seq, purpose)
        if purpose == 'match':
            und = 'fisheye_b0'
        else:
            und = 'none' if self.vc.retrieval_camera == 'distorted' else 'fisheye_b0'
        dt, drift = self.cam_clock(seq)
        return A.CamVariant(DS, src, PINHOLE_SIZE[PINHOLE_OF_SOURCE[src]], dt=dt, undistort=und, scale=1.0,
                            drift=drift)

    def depth_variant(self, seq: str, role: str) -> A.DepthVariant:
        if role not in ('query', 'db'):
            raise ValueError(f"role must be 'query' | 'db', got {role!r}")
        dc = self.cfg.depth
        pin = PINHOLE_OF_SOURCE[self._source(seq, 'match')]     # depth renders in the matching camera's pinhole
        size = PINHOLE_SIZE[pin]
        if dc.variant == 's1':
            return A.DepthVariant(DS, 's1', pin, size, int(dc.fill_px), float(dc.r_min), float(dc.r_max))
        if dc.variant == 'acc5':
            if role == 'db':
                poses = 'gt'
            elif dc.acc_query_side == 'gt_upper_bound':
                poses = 'gt_upper_bound'
            else:
                raise A.ConfigError('VIVID has no odometry source for the acc5 query side; use acc_query_side '
                                    'gt_upper_bound (outputs are labelled upper bound)')
            return A.DepthVariant(DS, 'acc5', pin, size, int(dc.fill_px), float(dc.r_min), float(dc.r_max),
                                  half_window=int(dc.acc_half_window), poses=poses, deskew=bool(dc.acc_deskew))
        raise A.ConfigError(f'unknown depth.variant {dc.variant!r}')

    def calib(self, variant_id: str) -> A.Calib:
        parts = variant_id.split(':')
        if parts[0] == DS:                                         # camera variant
            if len(parts) < 5:
                raise ValueError(f'not a VIVID camera variant id: {variant_id!r}')
            source, und, size = parts[1], parts[-3], parts[-1]
            if und != 'fisheye_b0':
                raise ValueError(f'{variant_id}: a distorted camera variant has no pinhole (only fisheye_b0 does)')
            if source not in PINHOLE_OF_SOURCE:
                raise ValueError(f'{variant_id}: unknown source {source!r}')
            pin = PINHOLE_OF_SOURCE[source]
        else:                                                      # depth variant
            pins = [p[4:] for p in parts if p.startswith('pin=')]
            if len(parts) < 5 or not pins:
                raise ValueError(f'not a VIVID depth variant id: {variant_id!r}')
            pin, size = pins[0], parts[3]
        W, H = (int(v) for v in size.split('x'))
        if (W, H) != PINHOLE_SIZE.get(pin):
            raise ValueError(f'{variant_id}: size {W}x{H} does not match pinhole {pin} {PINHOLE_SIZE.get(pin)}')
        ph = self.calibration.pinhole(pin)
        return A.Calib(ph.K_pin.copy(), W, H, variant_id)

    def variant_from_id(self, seq: str, variant_id: str):
        """CamVariant / DepthVariant object of a variant id (PairKey sides carry ids). The run's own variants of seq
        are returned as configured (exact dt); other ids are parsed (dt as printed, 6 decimals)."""
        for purpose in ('match', 'retrieval', 'train'):
            try:
                v = self.cam_variant(seq, purpose)
            except A.ConfigError:
                continue
            if v.id() == variant_id:
                return v
        for role in ('db', 'query'):
            try:
                v = self.depth_variant(seq, role)
            except A.ConfigError:
                continue
            if v.id() == variant_id:
                return v
        parts = variant_id.split(':')
        if parts[0] == DS:
            dt = next((float(x[3:]) for x in parts if x.startswith('dt=')), None)
            drift = next((float(x[6:-3]) * 1e-6 for x in parts if x.startswith('drift=') and x.endswith('ppm')), 0.0)
            W, H = (int(x) for x in parts[-1].split('x'))
            return A.CamVariant(DS, parts[1], (W, H), dt=dt, undistort=parts[-3], scale=float(parts[-2][1:]),
                                drift=drift)
        kind, rng, fill, size = parts[:4]
        r_min, r_max = (float(x) for x in rng[1:].split('-'))
        W, H = (int(x) for x in size.split('x'))
        pin = next(x[4:] for x in parts if x.startswith('pin='))
        hw = next((int(x[1:]) for x in parts[5:] if x.startswith('w') and x[1:].isdigit()), 0)
        poses = next((x[2:] for x in parts if x.startswith('p=')), 'none')
        v = A.DepthVariant(DS, kind, pin, (W, H), int(fill[1:]), r_min, r_max, half_window=hw, poses=poses,
                           deskew='deskew' in parts)
        if v.id() != variant_id:
            raise ValueError(f'cannot parse depth variant id {variant_id!r}')
        return v

    def rgb_path(self, ref: A.FrameRef, variant: A.CamVariant) -> Path:
        """The image file a camera variant shows for a row: nearest image of variant.source to t_lidar + variant.dt
        (retrieval plug-ins may open it with PIL as the legacy scripts did)."""
        self._check_ref(ref)
        if variant.ds != DS or variant.dt is None:
            raise ValueError(f'not a VIVID camera variant with a dt: {variant}')
        f = self.frame_table(ref.seq).frames[ref.idx]
        ts, paths = self._img_index(ref.seq, variant.source)
        return paths[int(nearest_idx(ts, variant.camera_ts(f.t_lidar))[0])]

    def load_rgb(self, ref: A.FrameRef, variant: A.CamVariant) -> np.ndarray:
        import cv2
        path = self.rgb_path(ref, variant)
        img = cv2.imread(str(path))
        if img is None:
            raise OSError(f'cannot read {path}')
        W, H = variant.size
        if img.shape[1] != W or img.shape[0] != H:
            raise OSError(f'{path}: image {img.shape[1]}x{img.shape[0]} does not match variant size {W}x{H}')
        if variant.scale != 1.0:
            raise ValueError(f'VIVID camera variants have scale 1.0, got {variant.scale}')
        if variant.undistort == 'fisheye_b0':
            return self.calibration.pinhole(PINHOLE_OF_SOURCE[variant.source]).undistort(img)
        if variant.undistort == 'none':
            return img
        raise ValueError(f'unknown undistort {variant.undistort!r}')

    def render_depth(self, ref: A.FrameRef, variant: A.DepthVariant) -> np.ndarray:
        self._check_ref(ref)
        if variant.ds != DS:
            raise ValueError(f'not a VIVID depth variant: {variant}')
        ph = self.calibration.pinhole(variant.pinhole)
        if tuple(variant.size) != (ph.W, ph.H):
            raise ValueError(f'variant size {variant.size} != pinhole {variant.pinhole} {(ph.W, ph.H)}')
        T_cl, K = self.calibration.T_cam_lidar, ph.K_pin
        f = self.frame_table(ref.seq).frames[ref.idx]
        if variant.kind == 's1':
            if f.scan_path is None:                                # refill cache: zero depth without a scan
                return np.zeros((ph.H, ph.W), dtype=np.float32)
            return lidar_to_depth_pinhole(f.scan_path, T_cl, K, ph.W, ph.H, variant.r_min, variant.r_max,
                                          variant.fill_px)
        if variant.kind == 'acc5':
            if variant.deskew:
                raise ValueError('VIVID acc5 deskew is not implemented (no protocol uses it)')
            if variant.poses not in ('gt', 'gt_upper_bound'):
                raise ValueError(f'VIVID acc5 poses {variant.poses!r}: only gt / gt_upper_bound exist (no odometry)')
            pts = self._accumulate(ref.seq, f.t_lidar, int(variant.half_window))
            if pts is None:
                return np.zeros((ph.H, ph.W), dtype=np.float32)
            return render_points(pts, T_cl, K, ph.W, ph.H, variant.r_min, variant.r_max, variant.fill_px)
        raise ValueError(f'unknown depth kind {variant.kind!r}')

    def _lidar_poses_all(self, seq: str) -> List[Optional[np.ndarray]]:
        """city_settings_test.accum_depths: T_all = gt_poses(seq, all timelist stamps) under the run's clock."""
        if seq not in self._lidar_all:
            S = self._seq(seq)
            clk = self.pose_clock(seq)
            self._lidar_all[seq] = [interp_slam(S.P, clk(t), self.vc.max_gap_s) for t in S.tl[:, 2]]
        return self._lidar_all[seq]

    def _accumulate(self, seq: str, t: float, k: int) -> Optional[np.ndarray]:
        """Scans i-k..i+k (raw timelist entries) moved into the centre scan frame with the interpolated SLAM poses;
        a neighbour is used when it has a pose and a pcd within 50 ms (accum_depths)."""
        S = self._seq(seq)
        all_ts = S.tl[:, 2]
        T_all = self._lidar_poses_all(seq)
        if not hasattr(S, '_ts_sorted'):
            S._ts_sorted = bool(np.all(np.diff(all_ts) >= 0))   # type: ignore[attr-defined]
        i = int(nearest_idx(all_ts, t)[0]) if S._ts_sorted else int(np.argmin(np.abs(all_ts - t)))  # type: ignore
        Ti = T_all[i]
        if Ti is None:
            raise ValueError(f'VIVID {seq}: no SLAM pose at t={t:.6f}; acc5 needs GT rows')
        pts = []
        for j in range(i - k, i + k + 1):
            if 0 <= j < len(all_ts) and T_all[j] is not None:
                kk = int(nearest_idx(S.pcd_ts, all_ts[j])[0])
                if abs(S.pcd_ts[kk] - all_ts[j]) < ACC_SCAN_MATCH_S:
                    T = np.linalg.inv(Ti) @ T_all[j]
                    p = read_pcd(str(S.pcd_paths[kk]))
                    pts.append((T @ np.hstack([p, np.ones((len(p), 1))]).T).T[:, :3])
        return np.concatenate(pts) if pts else None

    def eligible_rows(self, seq: str) -> List[int]:
        """Rows that may be DB entries or queries: both GT poses and a scan (all rows under the old scripts)."""
        ft = self.frame_table(seq)
        if self.legacy_all_rows:
            return [f.idx for f in ft.frames]
        return [f.idx for f in ft.frames if f.has_gt and f.scan_path is not None]

    # ── query pool (uniform_gt) ──────────────────────────────────────────────────────────────────────────────
    def invariant_pool(self, seq: str) -> Tuple[List[int], Dict[str, Any]]:
        """Rows with a scan and both GT poses under EVERY clock / camera dt / gt_time / camera source that protocol
        new allows (pose_clock const_pose0_minus_range0 and linear_fit; dt eval and march; gt_time image and lidar;
        camera sources vpr_raw and img where they exist). A uniform_gt draw over this pool is the same for every such
        variant; a variant can only drop drawn rows (e.g. a fitted dt), never add or shift them. Rows are timelist
        entries every `subsample`, so a row index means the same LiDAR scan under every variant."""
        if self.vc.frame_pose != 'interp':
            raise A.ConfigError('vivid.query_pool invariant needs frame_pose interp')
        S = self._seq(seq)
        ft = self.frame_table(seq)
        t_lidar = S.tl[S.rows, 2]
        ok = np.array([f.scan_path is not None for f in ft.frames], dtype=bool)
        split = abs(S.P[0, 0] - S.tl[0, 2]) > CLOCK_SPLIT_S
        fit = fit_pose_clock(S.P[:, 0], S.tl[:, 2])
        clocks = {'const_pose0_minus_range0': PoseClock('const', float(S.P[0, 0] - S.tl[0, 2]) if split else 0.0),
                  'linear_fit': PoseClock('linear', fit['c0'], fit['alpha'], fit['beta'], fit['r0'])}
        # camera clocks (a, b): camera_ts = lidar_ts + a + b * lidar_ts. Constant alternatives have b = 0.
        clocks_cam = sorted({(float(v), 0.0) for v in (self.vc.dt_offset.get(seq), self.vc.dt_march.get(seq))
                             if v is not None})
        dt_basis = 'eval+march'
        if seq in self.vc.dt_line_seqs:   # the day line exists for every sequence of the recording day
            L = self.clock_line()
            clocks_cam.append((float(L['a']), float(L['b'])))
            dt_basis += '+line'
        diag = None
        if self.vc.diag_file:             # GT v3: the dt-diag camera clock and SLAM pose time are alternatives too
            try:
                self.diag_session(seq)
                diag = self.diag_slam(seq)
                clocks_cam.append(self.diag_cam_clock(seq))
                dt_basis += '+diag'
            except A.ConfigError:
                diag = None
        if not clocks_cam:                # a sequence off the recording day: the run's own clock only
            clocks_cam, dt_basis = [self.cam_clock(seq)], f'run ({self.vc.dt_source}; no eval, march or line dt)'
        dts = [a for a, _ in clocks_cam]
        sources = []
        for src in SOURCES:
            try:
                sources.append((src, self._img_index(seq, src)[0]))
            except FileNotFoundError:
                continue
        gap = float(self.vc.max_gap_s)
        lost: Dict[str, int] = {}
        pose_times = ['stamp'] + (['diag'] if diag is not None else [])
        for cname, clk in clocks.items():
            for pt in pose_times:
                t_dep = t_lidar if pt == 'stamp' else t_lidar - diag['e']
                dep = interp_ok(S.P, clk(t_dep), gap)
                key = cname if pt == 'stamp' else f'{cname}+pose_time_diag'
                lost[f'{key}/lidar'] = int((ok & ~dep).sum())
                ok &= dep                                               # gt_time lidar: T_w_rgb = T_w_dep
                for dt, drift in clocks_cam:
                    for src, img_ts in sources:
                        t_img = img_ts[nearest_idx(img_ts, t_lidar + dt + drift * t_lidar)]
                        t_rgb = ((t_img - dt) / (1.0 + drift) if pt == 'stamp'
                                 else (t_img - diag['a_slam']) / (1.0 + diag['b']))
                        rgb = interp_ok(S.P, clk(t_rgb), gap)                            # gt_time image
                        tag = f'dt={dt:.6f}' + (f',drift={drift * 1e6:.4f}ppm' if drift else '')
                        lost[f'{key}/image/{src}/{tag}'] = int((ok & ~rgb).sum())
                        ok &= rgb
        pool = [int(i) for i in np.flatnonzero(ok)]
        meta = dict(pool='invariant', n_pool=len(pool), clocks=sorted(clocks), dts=dts,
                    cam_clocks=[list(c) for c in clocks_cam], dt_basis=dt_basis,
                    sources=[s_ for s_, _ in sources], gt_times=['image', 'lidar'], max_gap_s=gap,
                    pose_times=pose_times, lost_per_variant=lost)
        gr = self.gate_rows(seq) if self.vc.db != 'within' else None
        if gr is not None:                # GT v3: only rows whose cross-session GT passes the gate (Q4)
            gset = set(gr)
            n_before = len(pool)
            pool = [i for i in pool if i in gset]
            al = self._alignment()
            meta.update(pool='invariant&gate', n_pool=len(pool), n_pool_before_gate=n_before,
                        n_gate_rows=len(gr), gate_rows_hash=A.stable_hash(gr), xsession_gt=al['path'],
                        xsession_gt_sha256=al['sha256'])
        return pool, meta

    def _frozen_path(self, seq: str, rule: A.QueryRule) -> Path:
        k: Dict[str, Any] = dict(rule=dataclasses.asdict(rule), pool=self.vc.query_pool,
                                 subsample=int(self.vc.subsample), scan_match_s=float(self.vc.scan_match_s),
                                 max_gap_s=float(self.vc.max_gap_s))
        gr = self.gate_rows(seq) if self.vc.db != 'within' else None
        if gr is not None:                # GT v3 pool (invariant & gate): a new GT file gives a new frozen list
            k['gate_rows'] = A.stable_hash(gr)
        if self.vc.diag_file:
            k['diag'] = True              # the pool includes the dt-diag alternatives
        key = A.stable_hash(k, 12)
        return Path(self.cfg.roots.work) / 'queries' / DS / 'frozen' / f'{seq}__{rule.rule}__{key}.json'

    def _frozen_payload(self, seq: str, rule: A.QueryRule, drawn: List[int], pool_meta: Mapping[str, Any]) -> Dict[str, Any]:
        S = self._seq(seq)
        return dict(ds=DS, seq=seq, rule=dataclasses.asdict(rule), pool_rule={k: v for k, v in pool_meta.items()
                                                                               if k != 'lost_per_variant'},
                    rows=[int(i) for i in drawn], raw_idx=[int(S.rows[i]) for i in drawn],
                    t_lidar=[float(S.tl[S.rows[i], 2]) for i in drawn], hash=A.stable_hash([int(i) for i in drawn]))

    def freeze_queries(self, seq: str) -> Optional[Path]:
        """Write the frozen uniform_gt draw of seq (rr frames). Kept when it exists and agrees; rewritten only under
        vivid.query_freeze refreeze. None when the rule or pool is not frozen (legacy profiles, viable_fixed)."""
        rule = self.vc.queries
        if self.cfg.is_legacy or rule.rule != 'uniform_gt' or self.vc.query_pool != 'invariant':
            return None
        self._queries.pop(seq, None)
        ql = self.queries(seq)                      # raises on a mismatch under query_freeze check
        path = self._frozen_path(seq, rule)
        payload = self._frozen_payload(seq, rule, ql.meta['drawn'], ql.meta)
        if path.exists() and self.vc.query_freeze != 'refreeze':
            return path
        from lc2rerun.store import save_atomic
        save_atomic(payload, path)
        ql.meta['frozen'] = dict(path=str(path), status='written', hash=payload['hash'])
        return path

    def _check_frozen(self, seq: str, rule: A.QueryRule, drawn: List[int], pool_meta: Mapping[str, Any]) -> Dict[str, Any]:
        path = self._frozen_path(seq, rule)
        if not path.exists():
            return dict(path=str(path), status='not frozen yet (rr frames writes it)')
        have = json.loads(path.read_text())
        mine = self._frozen_payload(seq, rule, drawn, pool_meta)
        if have.get('rows') == mine['rows'] and have.get('raw_idx') == mine['raw_idx']:
            return dict(path=str(path), status='matches', hash=have.get('hash'))
        n_same = len(set(have.get('rows') or []) & set(drawn))
        if self.vc.query_freeze == 'refreeze':
            return dict(path=str(path), status=f'differs ({n_same}/{len(drawn)} shared); refreeze', hash=mine['hash'])
        raise A.ConfigError(f'VIVID {seq}: the query draw differs from the frozen list {path} ({n_same}/{len(drawn)} '
                            'rows shared). The pool or the frame table changed; set vivid.query_freeze: refreeze to '
                            'accept the new draw explicitly')

    def queries(self, seq: str) -> A.QueryList:
        if seq in self._queries:
            return self._queries[seq]
        rule: A.QueryRule = self.vc.queries
        elig = self.eligible_rows(seq)
        meta: Dict[str, Any] = dict(n_eligible=len(elig), gt_time=self.vc.gt_time,
                                    frame_table=self.frame_table(seq).hash())
        if rule.rule == 'uniform_gt':
            if rule.seed is None:
                raise A.ConfigError('vivid.queries uniform_gt needs a seed')
            if self.vc.query_pool == 'invariant':
                pool, pool_meta = self.invariant_pool(seq)
            elif self.vc.query_pool == 'protocol':
                self._legacy_only('vivid.query_pool protocol')
                pool, pool_meta = list(elig), dict(pool='protocol', n_pool=len(elig))
            else:
                raise A.ConfigError(f'vivid.query_pool {self.vc.query_pool!r} unknown (invariant; legacy protocol)')
            if rule.n is None or rule.n >= len(pool):
                local = list(range(len(pool)))
            else:
                local = sorted(np.random.RandomState(rule.seed).choice(len(pool), rule.n, replace=False).tolist())
            drawn = [pool[i] for i in local]
            el = set(elig)
            idx = [i for i in drawn if i in el]
            dropped = [i for i in drawn if i not in el]
            meta.update(pool_meta, drawn=drawn, n_drawn=len(drawn), n_dropped=len(dropped), dropped=dropped)
            if self.vc.query_pool == 'invariant' and not self.cfg.is_legacy:
                meta['frozen'] = self._check_frozen(seq, rule, drawn, pool_meta)
        elif rule.rule == 'viable_fixed':
            idx, extra = self._viable_fixed(seq, rule, elig)
            meta.update(extra)
        elif rule.rule == 'lora_query_indices':
            self._legacy_only(rule.rule)
            path = Path((rule.ref_setting or f'{self.cfg.roots.lc2pp}/results/lora_query_indices_{{seq}}.json')
                        .format(seq=seq))
            idx = [int(i) for i in json.loads(path.read_text())]
            meta.update(source=str(path))
        elif rule.rule == 'viable_per_row':
            self._legacy_only(rule.rule)
            if not rule.ref_setting or ':' not in rule.ref_setting:
                raise A.ConfigError("viable_per_row needs ref_setting '<c2l|l2c>:<features.pt path with {seq}>'")
            direction, path = rule.ref_setting.split(':', 1)
            gps = self.gt_table(seq).legacy.get('gps2d')
            if gps is None:
                raise A.ConfigError('viable_per_row uses GPS and exists only under protocol old:*')
            if len(gps) != len(self.frame_table(seq)):
                raise A.ConfigError('viable_per_row needs all rows')
            idx, n_viable = legacy_viable_queries(path.format(seq=seq), direction, gps,
                                                  n=rule.n or 200, seed=42 if rule.seed is None else rule.seed,
                                                  radius_m=rule.radius_m)
            meta.update(source=path.format(seq=seq), direction=direction, n_viable=n_viable)
        else:
            raise A.ConfigError(f'VIVID query rule {rule.rule!r} unknown (uniform_gt, viable_fixed; legacy '
                                'lora_query_indices, viable_per_row)')
        n_rows = len(self.frame_table(seq))
        bad = [i for i in idx if not (0 <= i < n_rows)]
        if bad:
            raise A.ConfigError(f'{seq}: query rows outside the frame table: {bad[:5]}')
        if not self.cfg.is_legacy:
            el = set(elig)
            out = [i for i in idx if i not in el]
            if out:
                raise A.ConfigError(f'{seq}: {len(out)} queries lack GT or a scan under protocol new, e.g. {out[:5]}')
        ql = A.QueryList(DS, seq, rule, [int(i) for i in idx], meta)
        self._queries[seq] = ql
        return ql

    def _legacy_only(self, what: str) -> None:
        if not self.cfg.is_legacy:
            raise A.ConfigError(f'{what} is legacy-only (protocol old:*)')

    def _viable_fixed(self, seq: str, rule: A.QueryRule, elig: List[int]) -> Tuple[List[int], Dict[str, Any]]:
        """One fixed reference retrieval reused by every setting and direction (Q4 alternative). Reference file
        (written by the retrieval step): npz with q_rows [Nq], db_rows [Ndb], top [Nq, K] (positions in db_rows) and
        direction; ref_setting is that file's path or a name resolved to
        {work}/queries/vivid/{seq}/viable_ref__{ref_setting}.npz. Distances: SLAM optical centres, 3D."""
        if not rule.ref_setting:
            raise A.ConfigError('vivid.queries viable_fixed needs ref_setting (the fixed reference retrieval)')
        p = Path(rule.ref_setting.format(seq=seq))
        if not p.suffix:
            p = Path(self.cfg.roots.work) / 'queries' / DS / seq / f'viable_ref__{rule.ref_setting}.npz'
        if not p.exists():
            raise A.ConfigError(f'viable_fixed reference retrieval {p} missing; run the reference retrieval first')
        z = np.load(p, allow_pickle=False)
        q_rows, db_rows, top = z['q_rows'].astype(int), z['db_rows'].astype(int), z['top'].astype(int)
        direction = str(z['direction']) if 'direction' in z else 'c2l'
        gq, gd = self.gt_table(seq), self.gt_table(self._map_session(seq))
        if gq.world_id != gd.world_id:
            raise A.ConfigError(f'{seq}: query and DB GT live in different worlds ({gq.world_id}, {gd.world_id})')
        q_app = 'rgb' if direction in ('c2l', 'c2c') else 'depth'
        d_app = 'rgb' if direction in ('l2c', 'c2c') else 'depth'
        cq = (gq.T_w_rgb if q_app == 'rgb' else gq.T_w_dep)[:, :3, 3]
        cd = (gd.T_w_rgb if d_app == 'rgb' else gd.T_w_dep)[:, :3, 3]
        el = set(elig)
        keep = [qi for qi, q in enumerate(q_rows) if q in el]
        top_rows = db_rows[top[keep]]
        seed = 46 if rule.seed is None else rule.seed
        idx = viable_from_tops(q_rows[keep], top_rows, cq, cd, rule.radius_m, rule.n, seed)
        return idx, dict(source=str(p), direction=direction, n_viable_pool=len(keep))

    def db(self, seq: str, direction: str) -> A.DbList:
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
        m = self._map_session(seq)
        if m != seq:
            self._alignment()                                      # refuse an unaligned cross-session DB
            if seq in self.vc.eval_seqs:
                self._xs_session(seq)                              # ... and a query session without its GT
            if env_of(m) != env_of(seq):
                raise A.ConfigError(f'{seq}: map session {m} is from another environment')
        rows = self.eligible_rows(m)
        rule = dict(kind=self.vc.db, db_seq=m, rows='all' if self.legacy_all_rows else 'gt_scan',
                    exclude_same_ts=bool(self.vc.db_exclude_same_ts), frame_table=self.frame_table(m).hash())
        return A.DbList(DS, [A.FrameRef(DS, m, int(i)) for i in rows], rule)

    def exclude_positions(self, q: A.QueryList, db: A.DbList) -> np.ndarray:
        """retrieve(exclude=...) input: position of each query's same-timestamp row in db.refs when
        vivid.db_exclude_same_ts (Q3), else -1."""
        out = np.full(len(q.idx), -1, dtype=np.int64)
        if not self.vc.db_exclude_same_ts:
            return out
        pos = {r: k for k, r in enumerate(db.refs)}
        for i, r in enumerate(q.refs()):
            out[i] = pos.get(r, -1)
        return out

    def _train_session(self, seq: str) -> str:
        if seq in self.vc.train_seq.values():
            return seq
        return self.vc.train_seq[env_of(seq)]

    def train_rows(self, seq: str, purpose: str) -> List[A.FrameRef]:
        """lora / query_mean / plaus_bounds: eligible rows of the training session of seq's environment (seq itself
        when it is a training session), chronological; the LoRA trainer splits them 80/20 (val_frac). vocab /
        db_mean: the DB rows of seq (DB-modality data). Never contains evaluation queries under protocol new."""
        if purpose in ('lora', 'query_mean', 'plaus_bounds'):
            sess = self._train_session(seq)
            refs = [A.FrameRef(DS, sess, i) for i in self.eligible_rows(sess)]
            if sess in self.vc.eval_seqs:
                msg = f'{sess} is both an evaluation sequence and the {env_of(sess)} training session'
                if not self.cfg.is_legacy:
                    raise A.ConfigError(msg + ' (legacy-only)')
            return refs
        if purpose in ('vocab', 'db_mean'):
            return list(self.db(seq, 'c2l').refs)
        raise ValueError(f"purpose must be lora | vocab | query_mean | db_mean | plaus_bounds, got {purpose!r}")

    def mounting_vertical(self, seq: str) -> np.ndarray:
        """plaus_bounds.py: g = R_lidar_rgb^T [0, 0, -1] (LiDAR z through T_lidar_rgb), in the camera frame."""
        env_of(seq)
        return self.calibration.T_lidar_rgb[:3, :3].T @ np.array([0, 0, -1.0])

    def summary(self, seq: str) -> Dict[str, Any]:
        """Counts printed by `prepare` and checked by gate G-N."""
        ft, gt = self._build(seq)
        out = dict(rows=len(ft), gt_dep=int(gt.has_dep.sum()), gt_rgb=int(gt.has_rgb.sum()),
                   gt_both=int((gt.has_dep & gt.has_rgb).sum()), scans=int(sum(f.scan_path is not None
                                                                              for f in ft.frames)),
                   eligible=len(self.eligible_rows(seq)), dt=gt.meta['dt'], dt_source=gt.meta['dt_source'],
                   clock=self.pose_clock(seq).id(), gt_time=self.vc.gt_time,
                   cam_dt_abs_max_s=float(max(abs(f.extra['cam_dt']) for f in ft.frames)),
                   rgb_dep_disp_m_median=float(np.nanmedian(gt.meta['rgb_dep_disp_m'])))
        pp = gt.meta.get('per_pass')
        if pp is not None:
            npass = [len(v) for v in pp['rows'].values()]
            out['xsession'] = dict(map=pp['map'], rows_with_gt=pp['n_rows_gt'], rows_gate_fail=pp['n_rows_gate_fail'],
                                   rows_not_in_file=pp['n_rows_not_in_file'],
                                   passes_per_row=dict(zip(*np.unique(npass, return_counts=True))) if npass else {})
            out['xsession']['passes_per_row'] = {int(k): int(v) for k, v in out['xsession']['passes_per_row'].items()}
        if self.vc.pose_time == 'diag':
            out['pose_time'] = dict(kind='diag', **{k: v for k, v in self.diag_slam(seq).items()})
        if seq in self.vc.eval_seqs:
            out['queries'] = len(self.queries(seq).idx)
        return out

    def _check_ref(self, ref: A.FrameRef) -> None:
        if ref.ds != DS:
            raise ValueError(f'not a VIVID frame: {ref}')
        n = len(self.frame_table(ref.seq))
        if not (0 <= ref.idx < n):
            raise IndexError(f'{ref.id()} outside the frame table ({n} rows)')

    def validate(self) -> List[str]:
        """Problems that must stop a run (empty = ok)."""
        p: List[str] = []
        vc, legacy = self.vc, self.cfg.is_legacy
        if not Path(self.cfg.roots.vivid_calib).exists():
            p.append(f'VIVID calibration {self.cfg.roots.vivid_calib} missing')
        else:
            try:
                R = self.calibration.T_lidar_rgb[:3, :3]
                if not (np.allclose(R @ R.T, np.eye(3), atol=1e-6) and abs(np.linalg.det(R) - 1) < 1e-6):
                    p.append('T_lidar_rgb is not a rigid transform')
            except Exception as e:  # noqa: BLE001
                p.append(f'cannot read VIVID calibration: {e!r}')
        if not legacy:
            if vc.frame_pose != 'interp':
                p.append(f'vivid.frame_pose {vc.frame_pose!r} is legacy-only')
            if vc.pose_clock == 'camera_dt':
                p.append('vivid.pose_clock camera_dt is legacy-only')
            if vc.queries.rule not in ('uniform_gt', 'viable_fixed'):
                p.append(f'vivid.queries rule {vc.queries.rule!r} is legacy-only')
        if vc.queries.rule == 'viable_fixed' and not vc.queries.ref_setting:
            p.append('vivid.queries viable_fixed needs ref_setting')
        dc = self.cfg.depth
        if dc.variant == 'acc5':
            if dc.acc_query_side != 'gt_upper_bound':
                p.append('VIVID acc5: no odometry exists for the query side; acc_query_side must be gt_upper_bound')
            if dc.acc_deskew:
                p.append('VIVID acc5 deskew is not implemented')
        try:
            used = list(dict.fromkeys(self.sequences('eval') + self.sequences('train') + self.sequences('map')))
        except Exception as e:  # noqa: BLE001
            p.append(f'VIVID sequences: {e}')
            return p
        for s in used:
            if s not in KNOWN_SEQS:
                p.append(f'VIVID sequence {s!r} unknown (known {KNOWN_SEQS})')
            try:
                self.dt_info(s)
            except A.ConfigError as e:
                p.append(str(e))
            if vc.pose_time == 'diag':
                try:
                    self.diag_slam(s)
                except A.ConfigError as e:
                    p.append(str(e))
            d = self.root / s
            for f in ('range_timelists.txt', 'poses/poses.txt', 'pcd'):
                if not (d / f).exists():
                    p.append(f'VIVID {s}: {d / f} missing')
            for purpose in ('match', 'retrieval', 'train'):
                try:
                    src = self._source(s, purpose)
                except A.ConfigError as e:
                    p.append(str(e))
                    continue
                if not self._source_dir(s, src).exists():
                    p.append(f'VIVID {s}: camera source {src} for {purpose} missing ({self._source_dir(s, src)})')
        for s in self.sequences('eval'):
            try:
                t = vc.train_seq.get(env_of(s))
            except A.ConfigError as e:
                p.append(str(e))
                continue
            if t == s and not legacy:
                p.append(f'{s} is evaluated with an adapter / VLAD mean trained on it (legacy-only)')
            m = self._map_session(s)
            if m != s:
                if m in vc.eval_seqs:
                    p.append(f'cross-session map {m} is also an evaluation sequence')
                if env_of(m) != env_of(s):
                    p.append(f'{s}: map session {m} is from another environment')
                try:
                    self._xs_session(s)
                    if self._alignment()['kind'] == 'per_pass' and not self.gate_rows(s):
                        p.append(f'alignment_file: no {s} row passes the cross-session GT gate')
                except A.ConfigError as e:
                    p.append(str(e))
        if p:
            return p
        for s in used:                                             # data-level checks once the config is sound
            try:
                if vc.pose_clock == 'linear_fit':
                    fit = self.clock_info(s)
                    if fit['n_inliers'] < 0.8 * fit['n'] or fit['resid_ms_std'] > 15.0:
                        p.append(f'VIVID {s}: linear clock fit is poor ({fit["n_inliers"]}/{fit["n"]} inliers, '
                                 f'std {fit["resid_ms_std"]:.1f} ms)')
                elig = self.eligible_rows(s)
                if not elig:
                    p.append(f'VIVID {s}: no eligible (GT + scan) rows')
                if s in vc.eval_seqs and vc.queries.rule == 'uniform_gt' and vc.queries.n:
                    n_pool = (len(self.invariant_pool(s)[0]) if vc.query_pool == 'invariant' and
                              vc.frame_pose == 'interp' else len(elig))
                    if n_pool < vc.queries.n:
                        p.append(f'VIVID {s}: query pool of {n_pool} rows < {vc.queries.n} queries')
            except Exception as e:  # noqa: BLE001
                p.append(f'VIVID {s}: {e!r}')
        return p


def make_adapter(cfg: A.RunConfig) -> A.DatasetAdapter:
    return VividAdapter(cfg)
