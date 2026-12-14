"""KITTI-360 adapter of the rerun harness (spec RERUN_SPEC_v2 sections 6.1, 7.2, 8.1; api.DatasetAdapter).

Ports, with identical arithmetic, from ~/ws_xloc/lc2pp/eval_zeroshot_kitti_all.py (03-31 confhi run):
  load_calibration  -> _load_calibration   (calib_cam_to_velo.txt, calib_cam_to_pose.txt image_00, perspective.txt)
  velodyne_to_depth -> _velodyne_to_depth  (0.5 < r < r_max, proj = P_rect_00 R_rect_00 inv(T_cam_velo), z > 0.1,
                                            int truncation, far-first painting, EDT nearest fill <= fill_px)
  load_poses        -> _load_poses         (data_poses/<seq>/poses.txt, IMU/pose -> world)
and the frame rule of every KITTI script: rows = sorted image_00/data_rect frames [::subsample] that have a pose.

Ground truth (api.GTTable): T_w_rgb = T_w_dep = poses[f] @ T_cam_pose @ inv(R_rect)   (rectified image_00 frame,
the frame of the rendered depth, of K = P_rect_00[:3, :3] and therefore of every PnP estimate); evaluated row by row
with the same expression as pilot_20261016/kitti_zs_match.py, so the values equal the pilot's Tcam bit for bit.
kitti360.pose_source cam0_to_world reads data_poses/<seq>/cam0_to_world.txt instead (gate G-K1: equal within 2 mm).
Legacy arrays (gt.legacy): 'T_w_unrect' = poses[f] @ T_cam_pose (what every old script compared against),
'imu_pos' = poses[f][:3, 3] (old keyframe distance), 'T_w_rect' (the rectified pose whatever the protocol).
Under the legacy pose_frame 'unrectified' T_w_rgb = T_w_dep = T_w_unrect; the L->C inversion of the old scripts is
geometry.gt_relative(legacy_invert=True), not an adapter matter.

Camera and Velodyne share the frame index (synchronised capture; no time offset). t_ref = frame / 10 Hz.

Rendering note: s1 depth is rendered here with the legacy 3x4 projection (proj @ [p, 1]) rather than through a
camera-frame z-buffer, because a different matrix association can move a point across a pixel boundary; the
render-equivalence test compares against results/cache_within_kitti/0000/db_depth_float32 bit for bit. acc5 moves
the neighbour scans f-w..f+w into the centre Velodyne frame (GT poses on the DB side and for the labelled upper bound,
KISS-ICP odometry on the query side), concatenates, range-filters in the centre frame and renders the union with the
same projection and fill (city_settings_test.accum_depths logic). A neighbour frame that poses.txt skips is
interpolated (slerp + linear, gt_utils.gt_poses) across gaps of <= 1 s, else dropped, as VIVID drops stops.

Extensions beyond api.DatasetAdapter (used by the trainer, import_pilot, gates and legacy readers):
frame_numbers / frame_number / row_of (KITTI frame number <-> row), n_train, depth_variant(seq, 'train') (LoRA
training depth at lora.fill_px), train_rows(seq, 'lora_val' | 'db_mean'), load_cam0_to_world, poses, pose_at,
kiss_icp_poses, neighbour_transforms, legacy_cache_path, kitti_calib.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun import geometry as G   # kitti_cam_pose, mounting_vertical, interp_pose: one place for each convention

NAME = 'kitti360'
PINHOLE = 'kitti360_rect00'          # depth variants render in the rectified image_00 pinhole (K = P_rect_00[:3, :3])
CAMERA_SOURCE = 'image_00_rect'
CAMERA_SOURCES = ('image_00_rect', 'image_00_rect_rgb')   # [Q34] the second reads roots.kitti_rect_rgb (colour, all seqs)
FPS = 10.0                           # KITTI-360 perspective camera and Velodyne frame rate (frame index = time * 10)

SEQ_MAP: Dict[str, str] = {
    '0000': '2013_05_28_drive_0000_sync', '0002': '2013_05_28_drive_0002_sync',
    '0003': '2013_05_28_drive_0003_sync', '0004': '2013_05_28_drive_0004_sync',
    '0005': '2013_05_28_drive_0005_sync', '0006': '2013_05_28_drive_0006_sync',
    '0007': '2013_05_28_drive_0007_sync', '0009': '2013_05_28_drive_0009_sync',
    '0010': '2013_05_28_drive_0010_sync', '0018': '2013_05_28_drive_0018_sync',
}
LC2_TRAIN_SEQS: Tuple[str, ...] = ('0002', '0004', '0005', '0006')   # kitti360.vlad_train_mean: lc2_train_seqs (Q27)
KISS_ICP_SEQS: Tuple[str, ...] = ('0000', '0009')                    # results/kiss_icp/seq{seq}/kiss_icp_poses.npy
MAX_GAP_FRAMES = 10   # acc5 neighbour-pose interpolation across poses.txt gaps of <= 1 s (vivid.max_gap_s analogue)

# documented counts (spec 8.1, PROVENANCE "Protocol as implemented"); checked by validate() and gate G-N
DOC_ROWS = {'0000': 2107, '0003': 202, '0007': 576, '0009': 2650, '0010': 606}
DOC_QUERIES = {'0000': 422, '0003': 41, '0007': 116, '0009': 530, '0010': 122}
DOC_TRAIN = {'0000': 1685, '0003': 161, '0007': 460, '0009': 2120, '0010': 484}

# pilot_20261016/kitti_zs_match.py PLAN: 0007 all validation queries, 0000 100 of 422 with RandomState(47)
PILOT_PLAN = {'0007': None, '0000': 100}
PILOT_SEED = 47

QUERY_RULES = ('eval_block', 'pilot_plan')            # pilot_plan is legacy (old:pilot)
TRAIN_PURPOSES = ('lora', 'lora_val', 'vocab', 'query_mean', 'db_mean', 'plaus_bounds')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Ports of eval_zeroshot_kitti_all.py (identical arithmetic)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, eq=False)
class KittiCalibration:
    """eval_zeroshot_kitti_all.Calibration: proj = P_rect @ R_rect @ T_velo_cam (Velodyne -> rectified pixels)."""
    proj: np.ndarray
    T_cam_pose: np.ndarray       # image_00 (unrectified) -> pose/IMU frame
    R_rect: np.ndarray           # 4x4, unrectified image_00 -> rectified image_00
    T_velo_cam: np.ndarray       # Velodyne -> unrectified image_00 (inverse of calib_cam_to_velo.txt)
    K: np.ndarray                # P_rect_00[:3, :3]
    W: int
    H: int
    files_sha: str = ''


def _load_calibration(calib_dir: Path) -> KittiCalibration:
    """Port of eval_zeroshot_kitti_all.load_calibration (same parsing, same matrix products)."""
    h = hashlib.blake2b(digest_size=16)
    with open(calib_dir / 'calib_cam_to_velo.txt') as f:
        txt = f.read()
        h.update(txt.encode())
        T_cam_velo = np.eye(4)
        T_cam_velo[:3, :] = np.array(list(map(float, txt.split()))).reshape(3, 4)
    T_velo_cam = np.linalg.inv(T_cam_velo)

    T_cam_pose = None
    with open(calib_dir / 'calib_cam_to_pose.txt') as f:
        txt = f.read()
        h.update(txt.encode())
    for line in txt.splitlines():
        if line.startswith('image_00:'):
            T_cam_pose = np.eye(4)
            T_cam_pose[:3, :] = np.array(list(map(float, line.split(':')[1].split()))).reshape(3, 4)
            break
    if T_cam_pose is None:
        raise A.ConfigError(f'{calib_dir}/calib_cam_to_pose.txt has no image_00 line')

    calib: Dict[str, np.ndarray] = {}
    with open(calib_dir / 'perspective.txt') as f:
        txt = f.read()
        h.update(txt.encode())
    for line in txt.splitlines():
        if ':' in line:
            key, val = line.split(':', 1)
            try:
                calib[key.strip()] = np.array(list(map(float, val.split())))
            except ValueError:
                pass

    P_rect = calib['P_rect_00'].reshape(3, 4)
    R_rect = np.eye(4)
    R_rect[:3, :3] = calib['R_rect_00'].reshape(3, 3)
    proj = P_rect @ R_rect @ T_velo_cam
    W, H = calib['S_rect_00'].astype(int)
    K = P_rect[:3, :3]
    return KittiCalibration(proj=proj, T_cam_pose=T_cam_pose, R_rect=R_rect, T_velo_cam=T_velo_cam, K=K,
                            W=int(W), H=int(H), files_sha=h.hexdigest())


def _load_poses(pose_file: Path) -> Dict[int, np.ndarray]:
    """Port of eval_zeroshot_kitti_all.load_poses: {frame: 4x4 pose(IMU) -> world}."""
    poses = {}
    with open(pose_file) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            idx = int(parts[0])
            T = np.eye(4)
            T[:3, :] = np.array(list(map(float, parts[1:]))).reshape(3, 4)
            poses[idx] = T
    return poses


def _load_cam0_to_world(path: Path) -> Dict[int, np.ndarray]:
    """data_poses/<seq>/cam0_to_world.txt: frame + 16 values (rectified image_00 -> world)."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            out[int(parts[0])] = np.array(list(map(float, parts[1:17]))).reshape(4, 4)
    return out


def _range_filter(pts: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    r = np.linalg.norm(pts, axis=1)
    return pts[(r > r_min) & (r < r_max)]


def _zbuffer_proj(pts: np.ndarray, proj: np.ndarray, W: int, H: int) -> np.ndarray:
    """velodyne_to_depth projection step: proj @ [p, 1], z > 0.1, int truncation, far-first painting."""
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_proj = (proj @ pts_h.T).T
    Z = pts_proj[:, 2]
    ok = Z > 0.1
    u = (pts_proj[ok, 0] / Z[ok]).astype(np.int32)
    v = (pts_proj[ok, 1] / Z[ok]).astype(np.int32)
    d = Z[ok].astype(np.float32)
    ib = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, d = u[ib], v[ib], d[ib]
    depth = np.zeros((H, W), dtype=np.float32)
    order = np.argsort(-d)
    depth[v[order], u[order]] = d[order]
    return depth


def _edt_fill(depth: np.ndarray, fill_px: int) -> np.ndarray:
    """velodyne_to_depth fill step: nearest valid pixel by scipy EDT, zero beyond fill_px (no-op at 0)."""
    raw_valid = depth > 0
    if raw_valid.any() and fill_px > 0:
        from scipy.ndimage import distance_transform_edt
        dist_nn, indices = distance_transform_edt(~raw_valid, return_indices=True)
        filled = depth[indices[0], indices[1]]
        filled[dist_nn > fill_px] = 0
        return filled
    return depth


def _read_scan(bin_path: str) -> np.ndarray:
    """Velodyne .bin -> float32 [N, 3]. Raises OSError when the file is missing, empty (a bundle listing
    placeholder) or truncated."""
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size == 0:
        raise OSError(f'{bin_path}: empty scan (0 bytes; a bundle listing placeholder is not data)')
    if raw.size % 4:
        raise OSError(f'{bin_path}: size {raw.size} floats is not a multiple of 4')
    return raw.reshape(-1, 4)[:, :3]


def _velodyne_to_depth(bin_path: str, calib: KittiCalibration, fill_px: int, r_min: float = 0.5,
                       r_max: float = 80.0) -> np.ndarray:
    """Port of eval_zeroshot_kitti_all.velodyne_to_depth with the fill radius as a parameter (DEPTH_INFILL_PX=15
    there; the r80 trainer's velodyne_to_camera_depth_infilled used max_dist=10, same arithmetic)."""
    pts = _range_filter(_read_scan(bin_path), r_min, r_max)
    return _edt_fill(_zbuffer_proj(pts, calib.proj, calib.W, calib.H), fill_px)


def _rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))


def _file_sha(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _as_rule(q: Any) -> A.QueryRule:
    if isinstance(q, A.QueryRule):
        return q
    if isinstance(q, dict):
        return A.QueryRule(**q)
    raise A.ConfigError(f'kitti360.queries must be a QueryRule or a mapping, got {type(q).__name__}')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Adapter
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class Kitti360Adapter:
    """api.DatasetAdapter for KITTI-360 under one RunConfig. Deterministic; in-memory caches only."""

    name = NAME

    def __init__(self, cfg: A.RunConfig):
        self.cfg = cfg
        self.kc: A.KittiCfg = cfg.kitti360
        self.root = Path(cfg.roots.kitti)
        self.lc2pp = Path(cfg.roots.lc2pp)
        if self.kc.camera not in CAMERA_SOURCES:
            raise A.ConfigError(f'kitti360.camera must be one of {CAMERA_SOURCES}, got {self.kc.camera!r}')
        self._calib: Optional[KittiCalibration] = None
        self._poses: Dict[str, Dict[int, np.ndarray]] = {}
        self._c2w: Dict[str, Dict[int, np.ndarray]] = {}
        self._tables: Dict[str, A.FrameTable] = {}
        self._gt: Dict[str, A.GTTable] = {}
        self._kiss: Dict[str, np.ndarray] = {}
        self._f2r: Dict[str, Dict[int, int]] = {}
        self._pose_tum: Dict[str, np.ndarray] = {}

    # ── paths and raw data ──────────────────────────────────────────────────────────────────────────────────

    @staticmethod
    def seq_name(seq: str) -> str:
        if seq not in SEQ_MAP:
            raise A.ConfigError(f'unknown KITTI-360 sequence {seq!r}; known: {sorted(SEQ_MAP)}')
        return SEQ_MAP[seq]

    def img_dir(self, seq: str) -> Path:
        """The dataset's data_rect listing; it defines the rows under every camera source."""
        return self.root / 'data_2d_raw' / self.seq_name(seq) / 'image_00' / 'data_rect'

    def cam_dir(self, seq: str) -> Path:
        """Where the pixels of the configured camera source live (image_00_rect_rgb: the colour root, which holds
        only the selected rows, so it is never listed)."""
        if self.kc.camera == 'image_00_rect_rgb':
            return Path(self.cfg.roots.kitti_rect_rgb) / 'data_2d_raw' / self.seq_name(seq) / 'image_00' / 'data_rect'
        return self.img_dir(seq)

    def velo_dir(self, seq: str) -> Path:
        return self.root / 'data_3d_raw' / self.seq_name(seq) / 'velodyne_points' / 'data'

    def pose_file(self, seq: str) -> Path:
        return self.root / 'data_poses' / self.seq_name(seq) / 'poses.txt'

    def cam0_to_world_file(self, seq: str) -> Path:
        return self.root / 'data_poses' / self.seq_name(seq) / 'cam0_to_world.txt'

    def kiss_icp_file(self, seq: str) -> Path:
        return self.lc2pp / 'results' / 'kiss_icp' / f'seq{seq}' / 'kiss_icp_poses.npy'

    def legacy_cache_path(self, ref: A.FrameRef) -> Path:
        """r80 evaluation depth cache (eval_pnp_rerank_0009_within.py, 15 px; exists for 0000 only)."""
        return (self.lc2pp / 'results' / 'cache_within_kitti' / ref.seq / 'db_depth_float32'
                / f'{self.frame_number(ref):010d}.npy')

    def kitti_calib(self) -> KittiCalibration:
        if self._calib is None:
            self._calib = _load_calibration(self.root / 'calibration')
        return self._calib

    def poses(self, seq: str) -> Dict[int, np.ndarray]:
        if seq not in self._poses:
            self._poses[seq] = _load_poses(self.pose_file(seq))
        return self._poses[seq]

    def load_cam0_to_world(self, seq: str) -> Dict[int, np.ndarray]:
        if seq not in self._c2w:
            self._c2w[seq] = _load_cam0_to_world(self.cam0_to_world_file(seq))
        return self._c2w[seq]

    def kiss_icp_poses(self, seq: str) -> np.ndarray:
        """KISS-ICP absolute Velodyne poses [N_scans, 4, 4]; row i = i-th scan file = frame i (KITTI-360)."""
        if seq not in self._kiss:
            p = self.kiss_icp_file(seq)
            if not p.exists():
                raise A.ConfigError(f'no KISS-ICP odometry for KITTI {seq} ({p}); it exists for {KISS_ICP_SEQS}')
            self._kiss[seq] = np.load(p)
        return self._kiss[seq]

    # ── sequences, rows, GT ─────────────────────────────────────────────────────────────────────────────────

    def sequences(self, role: str) -> List[str]:
        seqs = list(self.kc.seqs)
        if role in ('eval', 'map'):
            return seqs
        if role == 'train':
            out = list(seqs)                       # one LoRA adapter per sequence, trained on its first-80 % block
            if self.kc.vlad_train_mean == 'lc2_train_seqs':
                out += [s for s in LC2_TRAIN_SEQS if s not in out]
            return out
        raise ValueError(f'role must be eval|train|map, got {role!r}')

    def frame_table(self, seq: str) -> A.FrameTable:
        if seq in self._tables:
            return self._tables[seq]
        name = self.seq_name(seq)
        img_dir, velo_dir, cam_dir = self.img_dir(seq), self.velo_dir(seq), self.cam_dir(seq)
        poses = self.poses(seq)
        all_frames = sorted(int(p[:-4]) for p in os.listdir(img_dir) if p.endswith('.png'))
        step = int(self.kc.subsample)
        frames = [f for f in all_frames[::step] if f in poses]
        scans = set(os.listdir(velo_dir)) if velo_dir.exists() else set()
        rows = []
        for i, f in enumerate(frames):
            scan = f'{f:010d}.bin'
            t = f / FPS
            rows.append(A.Frame(idx=i, t_ref=t, t_lidar=t, t_cam=t, cam_path=str(cam_dir / f'{f:010d}.png'),
                                scan_path=str(velo_dir / scan) if scan in scans else None, has_gt_dep=True,
                                has_gt_rgb=True, extra={'frame': f}))
        rule = dict(ds=NAME, seq=seq, seq_name=name, rows='sorted image_00/data_rect [::subsample] with a pose',
                    subsample=step, pose_file=f'data_poses/{name}/poses.txt', scan='velodyne_points/data (same frame)',
                    t_ref='frame/10')
        if self.kc.camera != CAMERA_SOURCE:
            rule['camera'] = self.kc.camera                         # pixels from roots.kitti_rect_rgb
        tab = A.FrameTable(ds=NAME, seq=seq, frames=rows, rule=rule)
        self._tables[seq] = tab
        return tab

    def frame_numbers(self, seq: str) -> List[int]:
        """KITTI frame numbers of the rows (row i -> frame_numbers[i]); equals features.pt['frames'] of old runs."""
        return [int(fr.extra['frame']) for fr in self.frame_table(seq).frames]

    def frame_number(self, ref: A.FrameRef) -> int:
        return int(self.frame_table(ref.seq).frames[ref.idx].extra['frame'])

    def row_of(self, seq: str, frame: int) -> int:
        """Row index of a KITTI frame number (legacy artifacts and the pilot store key frames by number)."""
        if seq not in self._f2r:
            self._f2r[seq] = {int(fr.extra['frame']): fr.idx for fr in self.frame_table(seq).frames}
        return self._f2r[seq][int(frame)]

    def n_train(self, seq: str) -> int:
        """N_train = int(N * train_frac) (chronological split of every KITTI script)."""
        return int(len(self.frame_table(seq)) * self.kc.train_frac)

    def _pose_frame(self) -> str:
        pf = self.kc.pose_frame
        if pf not in ('rectified', 'unrectified'):
            raise A.ConfigError(f'kitti360.pose_frame {pf!r} unknown')
        if pf == 'unrectified' and not self.cfg.is_legacy:
            raise A.ConfigError('kitti360.pose_frame unrectified is legacy-only (protocol old:*)')
        return pf

    def gt_table(self, seq: str) -> A.GTTable:
        if seq in self._gt:
            return self._gt[seq]
        calib = self.kitti_calib()
        poses = self.poses(seq)
        frames = self.frame_numbers(seq)
        pf = self._pose_frame()
        src = self.kc.pose_source
        if src not in ('poses_x_calib', 'cam0_to_world'):
            raise A.ConfigError(f'kitti360.pose_source {src!r} unknown')
        n = len(frames)
        T_rect = np.empty((n, 4, 4))
        T_unrect = np.empty((n, 4, 4))
        imu = np.empty((n, 3))
        for i, f in enumerate(frames):
            # geometry.kitti_cam_pose = (poses[f] @ T_cam_pose) @ inv(R_rect), the association of kitti_zs_match.py
            # (Tcam / Tcam_unrect / pos), so the values agree with the pilot bit for bit (tests/test_kitti.py)
            T_rect[i] = G.kitti_cam_pose(poses[f], calib.T_cam_pose, calib.R_rect, 'rectified')
            T_unrect[i] = G.kitti_cam_pose(poses[f], calib.T_cam_pose, calib.R_rect, 'unrectified')
            imu[i] = poses[f][:3, 3]
        has = np.ones(n, bool)
        legacy: Dict[str, np.ndarray] = {'T_w_unrect': T_unrect, 'imu_pos': imu, 'T_w_rect': T_rect}
        if pf == 'unrectified':
            T = T_unrect.copy()
            used = 'poses @ T_cam_pose (unrectified image_00; legacy)'
        elif src == 'cam0_to_world':
            c2w = self.load_cam0_to_world(seq)
            T = np.full((n, 4, 4), np.nan)
            for i, f in enumerate(frames):
                if f in c2w:
                    T[i] = c2w[f]
                else:
                    has[i] = False
            used = 'data_poses/<seq>/cam0_to_world.txt (rectified image_00)'
        else:
            T = T_rect.copy()
            used = 'poses @ T_cam_pose @ inv(R_rect) (rectified image_00)'
        rule = dict(ds=NAME, seq=seq, pose_frame=pf, pose_source=src if pf == 'rectified' else 'poses_x_calib',
                    poses_sha=_file_sha(self.pose_file(seq)), calib_sha=calib.files_sha,
                    c2w_sha=_file_sha(self.cam0_to_world_file(seq)) if (pf == 'rectified' and src == 'cam0_to_world')
                    else None, frames=A.stable_hash(frames))
        meta = dict(formula=used, R_rect_deg=_rot_angle_deg(calib.R_rect), synchronised=True, time_offset_s=0.0,
                    n_rows=n, n_missing=int((~has).sum()))
        gt = A.GTTable(ds=NAME, seq=seq, gt_id=A.stable_hash(rule), world_id=f'{NAME}:{seq}', T_w_rgb=T,
                       T_w_dep=T.copy(), has_rgb=has.copy(), has_dep=has.copy(), legacy=legacy, meta=meta)
        self._gt[seq] = gt
        return gt

    # ── variants and calibration ────────────────────────────────────────────────────────────────────────────

    def _size(self) -> Tuple[int, int]:
        c = self.kitti_calib()
        return (c.W, c.H)

    def cam_variant(self, seq: str, purpose: str) -> A.CamVariant:
        if purpose not in ('match', 'retrieval', 'train'):
            raise ValueError(f'purpose must be match|retrieval|train, got {purpose!r}')
        self.seq_name(seq)
        return A.CamVariant(NAME, self.kc.camera, self._size())

    def depth_variant(self, seq: str, role: str) -> A.DepthVariant:
        """role 'query' | 'db' (api); 'train' (extension) = the LoRA training depth (lora.fill_px if set, e.g. the
        legacy r80 10 px, else depth.fill_px; map-side poses for acc5)."""
        if role not in ('query', 'db', 'train'):
            raise ValueError(f'role must be query|db|train, got {role!r}')
        self.seq_name(seq)
        dc = self.cfg.depth
        fill = dc.fill_px
        if role == 'train' and self.cfg.lora.fill_px is not None:
            fill = int(self.cfg.lora.fill_px)
        base = dict(ds=NAME, pinhole=PINHOLE, size=self._size(), fill_px=int(fill), r_min=float(dc.r_min),
                    r_max=float(dc.r_max))
        if dc.variant == 's1':
            return A.DepthVariant(kind='s1', **base)
        if dc.variant != 'acc5':
            raise A.ConfigError(f'depth.variant {dc.variant!r} unknown')
        if dc.acc_deskew:
            raise A.ConfigError('depth.acc_deskew is not supported for KITTI-360 (no per-point timestamps)')
        if role in ('db', 'train'):
            poses = 'gt'
        elif dc.acc_query_side == 'gt_upper_bound':
            poses = 'gt_upper_bound'
        elif dc.acc_query_side == 'odometry':
            if self.kc.acc_odometry != 'kiss_icp':
                raise A.ConfigError('depth.acc_query_side odometry needs kitti360.acc_odometry kiss_icp')
            if seq not in KISS_ICP_SEQS:
                raise A.ConfigError(f'KISS-ICP odometry exists only for KITTI {KISS_ICP_SEQS}, not {seq}')
            poses = 'odometry:kiss_icp'
        else:
            raise A.ConfigError(f'depth.acc_query_side {dc.acc_query_side!r} unknown')
        return A.DepthVariant(kind='acc5', half_window=int(dc.acc_half_window), poses=poses, deskew=False, **base)

    def calib(self, variant_id: str) -> A.Calib:
        c = self.kitti_calib()
        size = f'{c.W}x{c.H}'
        is_cam = any(variant_id.startswith(f'{NAME}:{src}:') for src in CAMERA_SOURCES) and variant_id.endswith(size)
        parts = variant_id.split(':')
        is_dep = f'pin={PINHOLE}' in parts and size in parts and parts[0] in ('s1', 'acc5')
        if not (is_cam or is_dep):
            raise ValueError(f'not a KITTI-360 rectified image_00 variant: {variant_id!r}')
        return A.Calib(K=np.array(c.K, np.float64), W=c.W, H=c.H, variant=variant_id)

    # ── pixels ──────────────────────────────────────────────────────────────────────────────────────────────

    def load_rgb(self, ref: A.FrameRef, variant: A.CamVariant) -> np.ndarray:
        """cv2.imread (BGR) of the row's image: image_00_rect reads data_rect, which is grey for 0000/0002/0003/
        0005/0006/0009 on this disk (3 equal channels) and colour for 0004/0007/0010; image_00_rect_rgb reads the
        colour root for every sequence. PIL reads the same values, so retrieval inputs agree too."""
        if variant.ds != NAME or variant.source != self.kc.camera or tuple(variant.size) != self._size() \
                or variant.undistort != 'none' or variant.scale != 1.0 or variant.dt is not None:
            raise ValueError(f'unsupported KITTI-360 camera variant {variant.id()}')
        import cv2
        fr = self.frame_table(ref.seq).frames[ref.idx]
        img = cv2.imread(fr.cam_path)
        if img is None:
            raise OSError(f'cannot read image {fr.cam_path}')
        if img.shape[:2] != (variant.size[1], variant.size[0]):
            raise OSError(f'{fr.cam_path}: size {img.shape[1]}x{img.shape[0]} != {variant.size}')
        return img

    def _check_depth_variant(self, variant: A.DepthVariant) -> None:
        if variant.ds != NAME or variant.pinhole != PINHOLE or tuple(variant.size) != self._size():
            raise ValueError(f'unsupported KITTI-360 depth variant {variant.id()}')
        if variant.kind not in ('s1', 'acc5'):
            raise ValueError(f'depth kind {variant.kind!r} unknown')
        if variant.deskew:
            raise ValueError('deskew is not supported for KITTI-360')

    def _scan_path(self, seq: str, frame: int) -> Path:
        return self.velo_dir(seq) / f'{int(frame):010d}.bin'

    def pose_at(self, seq: str, frame: int) -> Optional[np.ndarray]:
        """poses.txt pose (IMU -> world) at a raw frame. poses.txt skips some registered frames (mostly single
        frames; long gaps are stops): a missing frame is interpolated (slerp + linear, as gt_utils.gt_poses) between
        the bracketing registered frames when they are <= MAX_GAP_FRAMES apart, else None. Used for acc5 only;
        rows are always registered frames."""
        poses = self.poses(seq)
        f = int(frame)
        if f in poses:
            return poses[f]
        P = self._pose_tum.get(seq)
        if P is None:     # [N, 8] (t = frame / 10, x, y, z, qx, qy, qz, qw) for geometry.interp_pose
            from scipy.spatial.transform import Rotation as Rot
            ks = sorted(poses)
            q = Rot.from_matrix(np.stack([poses[k][:3, :3] for k in ks])).as_quat()
            P = self._pose_tum[seq] = np.column_stack([np.array(ks, np.float64) / FPS,
                                                       np.stack([poses[k][:3, 3] for k in ks]), q])
        # gap rule of gt_utils.gt_poses in frames: bracketing registered frames <= MAX_GAP_FRAMES apart (the half
        # frame keeps exactly 10 frames inside despite the /10 rounding)
        return G.interp_pose(P, f / FPS, max_gap=(MAX_GAP_FRAMES + 0.5) / FPS)

    def _velo_pose_gt(self, seq: str, frame: int) -> Optional[np.ndarray]:
        """World pose of the Velodyne at a raw frame: pose_at(f) @ T_cam_pose @ T_velo_cam (None without a pose)."""
        P = self.pose_at(seq, frame)
        if P is None:
            return None
        c = self.kitti_calib()
        return P @ c.T_cam_pose @ c.T_velo_cam

    def neighbour_transforms(self, ref: A.FrameRef, variant: A.DepthVariant) -> List[Tuple[int, np.ndarray]]:
        """acc5: [(raw frame j, T_{velo_f <- velo_j})] for j in f-w..f+w that have a scan and a pose of the variant's
        source; the centre scan carries the exact identity."""
        f = self.frame_number(ref)
        w = int(variant.half_window)
        if variant.poses in ('gt', 'gt_upper_bound'):
            Tf = self._velo_pose_gt(ref.seq, f)
            get = lambda j: self._velo_pose_gt(ref.seq, j)  # noqa: E731
        elif variant.poses == 'odometry:kiss_icp':
            kiss = self.kiss_icp_poses(ref.seq)
            Tf = kiss[f] if 0 <= f < len(kiss) else None
            get = lambda j: kiss[j] if 0 <= j < len(kiss) else None  # noqa: E731
        else:
            raise ValueError(f'acc5 pose source {variant.poses!r} unknown')
        if Tf is None:
            raise OSError(f'KITTI {ref.seq} frame {f}: no {variant.poses} pose for the centre scan')
        inv_Tf = np.linalg.inv(Tf)
        out = []
        for j in range(f - w, f + w + 1):
            if not self._scan_path(ref.seq, j).exists():
                continue
            if j == f:
                out.append((j, np.eye(4)))
                continue
            Tj = get(j)
            if Tj is None:
                continue
            out.append((j, inv_Tf @ Tj))
        return out

    def render_depth(self, ref: A.FrameRef, variant: A.DepthVariant) -> np.ndarray:
        self._check_depth_variant(variant)
        calib = self.kitti_calib()
        f = self.frame_number(ref)
        if variant.kind == 's1':
            path = self._scan_path(ref.seq, f)
            if not path.exists():
                raise OSError(f'missing Velodyne scan {path}')
            return _velodyne_to_depth(str(path), calib, variant.fill_px, variant.r_min, variant.r_max)
        pts = []
        for j, T in self.neighbour_transforms(ref, variant):
            p = _read_scan(str(self._scan_path(ref.seq, j)))
            if j == f:
                pts.append(p.astype(np.float64))
            else:
                pts.append((T @ np.hstack([p, np.ones((len(p), 1))]).T).T[:, :3])
        if not pts:
            raise OSError(f'KITTI {ref.seq} frame {f}: no scan to accumulate')
        allp = _range_filter(np.concatenate(pts), variant.r_min, variant.r_max)
        return _edt_fill(_zbuffer_proj(allp, calib.proj, calib.W, calib.H), variant.fill_px)

    # ── queries, database, training rows ────────────────────────────────────────────────────────────────────

    def queries(self, seq: str) -> A.QueryList:
        rule = _as_rule(self.kc.queries)
        tab = self.frame_table(seq)
        N, n_tr = len(tab), self.n_train(seq)
        block = list(range(n_tr, N))
        if rule.rule == 'eval_block':
            if rule.n is not None and rule.n < len(block):
                seed = 0 if rule.seed is None else int(rule.seed)
                pick = sorted(np.random.RandomState(seed).choice(len(block), rule.n, replace=False).tolist())
                idx = [block[i] for i in pick]
            else:
                idx = block
        elif rule.rule == 'pilot_plan':
            if not self.cfg.is_legacy:
                raise A.ConfigError('kitti360.queries pilot_plan is legacy-only (old:pilot)')
            if seq not in PILOT_PLAN:
                raise A.ConfigError(f'pilot_plan covers KITTI {sorted(PILOT_PLAN)} only, not {seq}')
            nq = PILOT_PLAN[seq]
            seed = PILOT_SEED if rule.seed is None else int(rule.seed)
            pick = list(range(len(block))) if nq is None else \
                sorted(np.random.RandomState(seed).choice(len(block), nq, replace=False).tolist())
            idx = [block[i] for i in pick]
        else:
            raise A.ConfigError(f'kitti360.queries.rule {rule.rule!r} unknown; known {QUERY_RULES}')
        return A.QueryList(ds=NAME, seq=seq, rule=rule, idx=idx,
                           meta=dict(N=N, N_train=n_tr, train_frac=self.kc.train_frac, block=[n_tr, N]))

    def db(self, seq: str, direction: str) -> A.DbList:
        modality = {'c2l': 'depth', 'l2l': 'depth', 'l2c': 'rgb', 'c2c': 'rgb'}.get(direction)
        if modality is None:
            raise ValueError(f'direction {direction!r} unknown')
        tab = self.frame_table(seq)
        return A.DbList(ds=NAME, refs=[tab.ref(i) for i in range(len(tab))],
                        rule=dict(rule='within_all_rows', seq=seq, modality=modality, same_ts='kept',
                                  frames=tab.hash()))

    def _lora_ckpt(self) -> str:
        ck = self.cfg.lora.ckpt
        return ck.get(NAME, 'last') if isinstance(ck, dict) else str(ck)

    def train_rows(self, seq: str, purpose: str) -> List[A.FrameRef]:
        """lora: rows the adapter trains on (first-80 % block; [0, 0.7) with ckpt inner_val; the first
        (1 - val_frac) of the block with best_val). lora_val (extension): checkpoint-selection rows ([] for last,
        [0.7, 0.8) for inner_val, the block's last val_frac for best_val, the evaluation queries for the legacy
        best_on_eval). vocab / db_mean: the DB rows (DB-modality map data, every row). query_mean: first-80 % block
        (Q27 first80_block) or every row of the LC2 training sequences 0002/0004/0005/0006 (lc2_train_seqs).
        plaus_bounds: the first-80 % block. Only best_on_eval lora_val intersects the queries (legacy only)."""
        tab = self.frame_table(seq)
        N, n_tr = len(tab), self.n_train(seq)
        refs = lambda a, b: [tab.ref(i) for i in range(a, b)]  # noqa: E731
        if purpose in ('lora', 'lora_val'):
            ck = self._lora_ckpt()
            if ck == 'last':
                return refs(0, n_tr) if purpose == 'lora' else []
            if ck == 'inner_val':
                lo, hi = self.cfg.lora.inner_val
                a, b = int(N * lo), int(N * hi)
                if not (0 < a < b <= n_tr):
                    raise A.ConfigError(f'lora.inner_val {self.cfg.lora.inner_val} must lie inside the training block')
                return refs(0, a) if purpose == 'lora' else refs(a, b)
            if ck == 'best_val':
                cut = int(n_tr * (1.0 - self.cfg.lora.val_frac))
                return refs(0, cut) if purpose == 'lora' else refs(cut, n_tr)
            if ck == 'best_on_eval':
                if not self.cfg.is_legacy:
                    raise A.ConfigError('lora.ckpt best_on_eval is legacy-only (selects on evaluation queries)')
                return refs(0, n_tr) if purpose == 'lora' else refs(n_tr, N)
            raise A.ConfigError(f'lora.ckpt {ck!r} unknown')
        if purpose in ('vocab', 'db_mean'):
            return [r for r in self.db(seq, 'c2l').refs]
        if purpose == 'query_mean':
            if self.kc.vlad_train_mean == 'first80_block':
                return refs(0, n_tr)
            if self.kc.vlad_train_mean == 'lc2_train_seqs':
                out = []
                for s in LC2_TRAIN_SEQS:
                    t = self.frame_table(s)
                    out += [t.ref(i) for i in range(len(t))]
                return out
            raise A.ConfigError(f'kitti360.vlad_train_mean {self.kc.vlad_train_mean!r} unknown')
        if purpose == 'plaus_bounds':
            return refs(0, n_tr)
        raise ValueError(f'purpose must be one of {TRAIN_PURPOSES}, got {purpose!r}')

    # ── plausibility and validation ─────────────────────────────────────────────────────────────────────────

    def mounting_vertical(self, seq: str) -> np.ndarray:
        """Gravity direction (down) in the rectified image_00 frame: R_pc^T [0, 0, -1] with R_pc the rotation of
        T_cam_pose @ inv(R_rect) (pilot plaus_bounds.py g_kitti), normalised to unit length (the rounded
        calibration rotations leave the pilot's vector 1.5e-7 longer). Always rectified: PnP estimates live there."""
        self.seq_name(seq)
        c = self.kitti_calib()
        R_pc = (c.T_cam_pose @ np.linalg.inv(c.R_rect))[:3, :3]     # rectified image_00 -> pose/IMU
        return G.mounting_vertical(R_pc.T, (0.0, 0.0, -1.0))

    def validate(self) -> List[str]:
        probs: List[str] = []
        cal = self.root / 'calibration'
        for f in ('calib_cam_to_velo.txt', 'calib_cam_to_pose.txt', 'perspective.txt'):
            if not (cal / f).exists():
                probs.append(f'missing calibration file {cal / f}')
        if probs:
            return probs
        try:
            c = self.kitti_calib()
        except Exception as e:  # noqa: BLE001
            return [f'calibration unreadable: {e!r}']
        if self.kc.camera not in CAMERA_SOURCES:
            probs.append(f'kitti360.camera {self.kc.camera!r} unsupported')
        if not self.cfg.is_legacy:
            if self.kc.pose_frame != 'rectified':
                probs.append(f'kitti360.pose_frame {self.kc.pose_frame!r} is legacy-only')
            qr = _as_rule(self.kc.queries)
            if qr.rule != 'eval_block':
                probs.append(f'kitti360.queries.rule {qr.rule!r} is legacy-only')
            elif qr.n is not None:
                probs.append(f'kitti360.queries n={qr.n}: protocol new evaluates the full block frames[N_train:]')
            if self._lora_ckpt() == 'best_on_eval':
                probs.append('lora.ckpt best_on_eval is legacy-only')
            if self.cfg.lora.fill_px is not None and self.cfg.lora.fill_px != self.cfg.depth.fill_px:
                probs.append(f'lora.fill_px {self.cfg.lora.fill_px} != depth.fill_px {self.cfg.depth.fill_px}')
        if self.kc.pose_source not in ('poses_x_calib', 'cam0_to_world'):
            probs.append(f'kitti360.pose_source {self.kc.pose_source!r} unknown')
        dc = self.cfg.depth
        if dc.variant == 'acc5':
            if dc.acc_deskew:
                probs.append('depth.acc_deskew is not supported for KITTI-360')
            if dc.acc_query_side == 'odometry':
                if self.kc.acc_odometry != 'kiss_icp':
                    probs.append('depth.acc_query_side odometry needs kitti360.acc_odometry kiss_icp')
                for s in self.kc.seqs:
                    if s not in KISS_ICP_SEQS or not self.kiss_icp_file(s).exists():
                        probs.append(f'KITTI {s}: no KISS-ICP odometry ({self.kiss_icp_file(s)})')
        seqs = list(dict.fromkeys(list(self.kc.seqs) + self.sequences('train')))
        default_split = (int(self.kc.subsample) == 5 and abs(self.kc.train_frac - 0.8) < 1e-12)
        for s in seqs:
            if s not in SEQ_MAP:
                probs.append(f'unknown KITTI-360 sequence {s!r}')
                continue
            for p in (self.img_dir(s), self.velo_dir(s), self.pose_file(s)):
                if not p.exists():
                    probs.append(f'KITTI {s}: missing {p}')
            if self.kc.pose_source == 'cam0_to_world' and not self.cam0_to_world_file(s).exists():
                probs.append(f'KITTI {s}: missing {self.cam0_to_world_file(s)}')
            if any(not p.exists() for p in (self.img_dir(s), self.velo_dir(s), self.pose_file(s))):
                continue
            tab = self.frame_table(s)
            if self.kc.camera != CAMERA_SOURCE:
                miss = [fr.idx for fr in tab.frames if not os.path.exists(fr.cam_path)]
                if miss:
                    probs.append(f'KITTI {s}: {len(miss)} rows without a {self.kc.camera} image under '
                                 f'{self.cam_dir(s)}, e.g. rows {miss[:3]}')
            nos = [fr.idx for fr in tab.frames if fr.scan_path is None]
            if nos:
                probs.append(f'KITTI {s}: {len(nos)} rows without a Velodyne scan, e.g. rows {nos[:3]}')
            if s in self.kc.seqs:
                q = self.queries(s)
                if default_split and s in DOC_ROWS and (len(tab) != DOC_ROWS[s] or
                                                        (q.rule.rule == 'eval_block' and q.rule.n is None
                                                         and len(q.idx) != DOC_QUERIES[s])):
                    probs.append(f'KITTI {s}: {len(tab)} rows / {len(q.idx)} queries, documented '
                                 f'{DOC_ROWS[s]} / {DOC_QUERIES[s]}')
                if not self.cfg.is_legacy:
                    qs = set(q.idx)
                    for purpose in ('lora', 'lora_val', 'query_mean', 'plaus_bounds'):
                        try:
                            rows = self.train_rows(s, purpose)
                        except A.ConfigError as e:
                            probs.append(f'KITTI {s} train_rows({purpose}): {e}')
                            continue
                        clash = [r.idx for r in rows if r.seq == s and r.idx in qs]
                        if clash:
                            probs.append(f'KITTI {s}: train_rows({purpose}) holds {len(clash)} evaluation queries')
                if self.kc.pose_source == 'cam0_to_world' and self.cam0_to_world_file(s).exists():
                    c2w = self.load_cam0_to_world(s)
                    miss = [f for f in self.frame_numbers(s) if f not in c2w]
                    if miss:
                        probs.append(f'KITTI {s}: {len(miss)} rows without cam0_to_world, e.g. frames {miss[:3]}')
        if not self.kc.seqs:
            probs.append('kitti360.seqs is empty')
            return probs
        try:
            import cv2
            s0 = self.kc.seqs[0]
            img = cv2.imread(self.frame_table(s0).frames[0].cam_path, cv2.IMREAD_UNCHANGED)
            if img is None or img.shape[:2] != (c.H, c.W):
                probs.append(f'KITTI {s0}: first image unreadable or not {c.W}x{c.H}')
        except Exception as e:  # noqa: BLE001
            probs.append(f'KITTI image check failed: {e!r}')
        return probs


def make_adapter(cfg: A.RunConfig) -> A.DatasetAdapter:
    return Kitti360Adapter(cfg)


__all__ = ['make_adapter', 'Kitti360Adapter', 'KittiCalibration', 'SEQ_MAP', 'PINHOLE', 'CAMERA_SOURCE', 'CAMERA_SOURCES',
           'DOC_ROWS', 'DOC_QUERIES', 'DOC_TRAIN', 'LC2_TRAIN_SEQS', 'KISS_ICP_SEQS', 'PILOT_PLAN']
