"""Geometry and ground truth of the LC2++ rerun harness (docs/RERUN_SPEC_v2.md section 7).

This is the ONLY module that builds a ground-truth relative pose. Convention (api.py, non-negotiable):

    a = the frame whose image gives the 2D points, b = the frame whose depth lifts the 3D points.
    PnP returns T_ab (b-camera points into the a camera); ground truth T_ab = inv(T_w_a) @ T_w_b with
    T_w_a = T_w_rgb[a] if a shows RGB else T_w_dep[a], and T_w_b = T_w_dep[b] always.

Besides the contract functions (api.geometry_api) this module holds the pose helpers every dataset adapter needs,
so that the GT arithmetic lives in one file that gates G, F, P, GR, R0 and R3 hash (api.GATE_DEPS):

  * SE(3) helpers (se3, inv_se3, rt_of);
  * the KITTI-360 rectified image_00 pose  poses[f] @ T_cam_pose @ inv(R_rect)  (and the legacy unrectified one);
  * the Boreas depth-frame pose  lidar_pose @ inv(T_camera_lidar);
  * the VIVID SLAM interpolation of gt_utils.gt_poses / prepare_pilot.gt_poses (slerp + linear between keyframes at
    most max_gap_s apart; a time equal to the first keyframe or outside the trajectory has no pose), bit for bit;
  * the LiDAR-to-pose clock: constant c = pose0 - range0 when the clocks differ by more than 1e6 s (city), else 0
    (campus), and a linear keyframe-to-scan fit (vivid.pose_clock: linear_fit, open decision Q8);
  * the evaluation-side wrapper gt_for() that enforces "legacy_invert only under old:* and only for l2c";
  * cross-session GT v3 (VIVID): per-pass tables, the pass of a database row by its LiDAR stamp, pass-explicit
    gt_relative_pass / kf_dist_pass / gt_for_pass (gt_relative refuses a database row outside every pass).

Imports only numpy (+ scipy for the slerp, imported lazily), so it is cheap for workers and tests.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import api as A

# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# SE(3) helpers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 float64 transform from a 3x3 rotation and a translation."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, np.float64).reshape(3)
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform. np.linalg.inv is used on purpose: every legacy script inverted poses with it,
    so stored legacy errors (gate GR-3) are reproduced to the last bit, not only to 1e-6."""
    return np.linalg.inv(np.asarray(T, np.float64))


def rt_of(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, np.float64)
    return T[:3, :3].copy(), T[:3, 3].copy()


def is_pose(T: Optional[np.ndarray]) -> bool:
    """True for a finite 4x4 transform (GT tables are NaN-filled where a row has no pose)."""
    return T is not None and np.shape(T) == (4, 4) and bool(np.isfinite(T).all())


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Contract functions (api.geometry_api)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def _check_table(gt: A.GTTable, ref: A.FrameRef) -> None:
    if gt.ds != ref.ds or gt.seq != ref.seq:
        raise ValueError(f'GT table {gt.ds}/{gt.seq} used for frame {ref.id()}')


def side_pose(gt: A.GTTable, side: A.SideRef, is_b: bool) -> np.ndarray:
    """World pose of the pinhole frame a side's measurements live in: a -> T_w_rgb if a shows rgb else T_w_dep;
    b -> T_w_dep always (b's depth lifts the points, whatever b shows). A per-pass (cross-session GT v3) table gives
    its primary pass (the database pass nearest to the query); pair GT goes through gt_relative, which resolves the
    pass of the other side's row."""
    _check_table(gt, side.frame)
    which = 'dep' if (is_b or side.appearance == 'depth') else 'rgb'
    T = gt.pose(side.frame.idx, which)
    if not is_pose(T):
        raise KeyError(f'{side.frame.id()} has a {which} GT flag but a non-finite pose ({gt.gt_id})')
    return np.asarray(T, np.float64)


# ── cross-session GT v3: one query pose per database pass ───────────────────────────────────────────────────
#
# A per-pass table (VIVID query session against another session's map) carries gt.meta['per_pass'] = {map, query,
# rows: {row: [{pass_id, t0, t1, T_w_rgb, T_w_dep, primary}, ...]}}: the query row's GT in the map session's SLAM
# frame, one per database pass within 40 m (the map SLAM is not consistent between passes). The map session's own
# table (world 'vivid:<map>') carries meta['t_lidar']. A database row belongs to the pass whose time window
# [t0, t1] holds its LiDAR stamp, so a query pose of one pass is never paired with a database pose of another.

def per_pass(gt: A.GTTable) -> Optional[Mapping[str, Any]]:
    pp = (gt.meta or {}).get('per_pass')
    return pp if isinstance(pp, Mapping) else None


def _pp_sides(gt_x: A.GTTable, gt_y: A.GTTable):
    """('x' | 'y' | None, query table, map table) for a pair of tables of which one may be per-pass."""
    px, py = per_pass(gt_x), per_pass(gt_y)
    if px is None and py is None:
        return None, None, None
    if px is not None and py is not None:
        raise ValueError(f'two per-pass tables ({gt_x.seq}, {gt_y.seq}): a cross-session pair needs the map session '
                         'on one side')
    q, m = (gt_x, gt_y) if px is not None else (gt_y, gt_x)
    pp = per_pass(q)
    if m.seq != pp['map'] or m.world_id != f'{m.ds}:{pp["map"]}':
        raise ValueError(f'per-pass GT of {q.seq} lives in the {pp["map"]} SLAM frame; {m.seq} ({m.world_id}) is not '
                         'that map session (refusing to mix passes or worlds)')
    return ('x' if px is not None else 'y'), q, m


def pass_of(gt_q: A.GTTable, q_idx: int, gt_m: A.GTTable, m_idx: int) -> Tuple[Mapping[str, Any], str, float]:
    """(pass entry, status, dt_s) of a database row for a query row of a per-pass table: status 'inside' when the
    row's LiDAR stamp lies in the pass window (dt_s = 0), else 'outside' with the pass nearest in time (dt_s = the
    time from its window). KeyError when the query row has no per-pass GT."""
    pp = per_pass(gt_q)
    plist = pp['rows'].get(int(q_idx))
    if not plist:
        raise KeyError(f'{gt_q.seq}/{q_idx} has no cross-session GT (gate or coverage) in {pp["file"]}')
    tl = (gt_m.meta or {}).get('t_lidar')
    if tl is None:
        raise ValueError(f'{gt_m.seq}: GT table has no per-row t_lidar (needed to pick the database pass)')
    t = float(tl[int(m_idx)])
    best, best_d = None, np.inf
    for p in plist:
        d = 0.0 if p['t0'] <= t <= p['t1'] else min(abs(t - p['t0']), abs(t - p['t1']))
        if d < best_d:
            best, best_d = p, d
    return best, ('inside' if best_d == 0.0 else 'outside'), float(best_d)


def _pp_pose(p: Mapping[str, Any], side: A.SideRef, is_b: bool) -> np.ndarray:
    which = 'T_w_dep' if (is_b or side.appearance == 'depth') else 'T_w_rgb'
    T = np.asarray(p[which], np.float64)
    if not is_pose(T):
        raise KeyError(f'{side.frame.id()}: non-finite per-pass {which}')
    return T


def gt_relative_pass(key: A.PairKey, gt_a: A.GTTable, gt_b: A.GTTable, *, legacy_invert: bool = False,
                     allow_outside: bool = False) -> Tuple[np.ndarray, Optional[str]]:
    """gt_relative with the pass made explicit: (T_ab, pass label). The label is None for ordinary tables, the
    pass id when the database row lies inside one of the query row's passes, 'outside:<pass id>' when it lies
    outside every pass and allow_outside is set (the pass nearest in time is used; such a candidate is > 40 m from
    the query in the map frame). Without allow_outside a row outside every pass raises ValueError."""
    who, q, m = _pp_sides(gt_a, gt_b)
    if who is None:
        if gt_a.world_id != gt_b.world_id:
            raise ValueError(f'GT tables live in different worlds ({gt_a.world_id} vs {gt_b.world_id}); '
                             f'a cross-session pair needs an alignment (open decision Q2)')
        T_ab = inv_se3(side_pose(gt_a, key.a, False)) @ side_pose(gt_b, key.b, True)
        return (inv_se3(T_ab) if legacy_invert else T_ab), None
    q_side, m_side = (key.a, key.b) if who == 'x' else (key.b, key.a)
    _check_table(q, q_side.frame)
    _check_table(m, m_side.frame)
    p, status, dt_s = pass_of(q, q_side.frame.idx, m, m_side.frame.idx)
    if status != 'inside' and not allow_outside:
        raise ValueError(f'{m_side.frame.id()} lies outside every database pass of {q_side.frame.id()} '
                         f'(nearest {p["pass_id"]}, {dt_s:.1f} s away): refusing to mix passes')
    if who == 'x':
        T_w_a, T_w_b = _pp_pose(p, key.a, False), side_pose(m, key.b, True)
    else:
        T_w_a, T_w_b = side_pose(m, key.a, False), _pp_pose(p, key.b, True)
    T_ab = inv_se3(T_w_a) @ T_w_b
    label = p['pass_id'] if status == 'inside' else f'outside:{p["pass_id"]}'
    return (inv_se3(T_ab) if legacy_invert else T_ab), label


def gt_relative(key: A.PairKey, gt_a: A.GTTable, gt_b: A.GTTable, *, legacy_invert: bool = False) -> np.ndarray:
    """T_ab = inv(T_w_a) @ T_w_b. Raises ValueError when gt_a.world_id != gt_b.world_id. legacy_invert returns
    inv(T_ab) (the old L->C bug) and is legal only under protocol old:* for l2c. A per-pass (cross-session GT v3)
    table pairs only with its map session's table: the pass is the one whose time window holds the database row
    (ValueError when none does: passes are never mixed)."""
    return gt_relative_pass(key, gt_a, gt_b, legacy_invert=legacy_invert)[0]


def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """angle(R_est R_gt^T): trace clipped to [-1, 3], then arccos of clip((tr - 1) / 2, -1, 1) in degrees
    (identical to rotation_error_deg of the evaluation scripts)."""
    trace = np.clip(np.trace(np.asarray(R_est, np.float64) @ np.asarray(R_gt, np.float64).T), -1.0, 3.0)
    return float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))


def pose_errors(R: np.ndarray, t: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    """(rte = ||t - t_gt||, rre = rot_err_deg(R, R_gt))."""
    T_gt = np.asarray(T_gt, np.float64)
    rte = float(np.linalg.norm(np.asarray(t, np.float64).reshape(3) - T_gt[:3, 3]))
    return rte, rot_err_deg(R, T_gt[:3, :3])


# Legacy keyframe-distance centres: mode -> GTTable.legacy array names tried in order ({app} = 'rgb' | 'dep').
# Dataset adapters fill these arrays (row-indexed, NaN where missing) when a legacy profile asks for them.
# gt.meta['legacy_keys'] = {mode: name | {'rgb': name, 'depth': name}} declared by an adapter takes precedence.
LEGACY_CENTRE_KEYS: Dict[str, Tuple[str, ...]] = {
    'imu': ('imu_pos', 'imu'),                                  # KITTI poses[f][:3, 3] (IMU/GPS frame)
    'sensor': ('sensor_pos_{app}', 'sensor_{app}', 'sensor_pos'),  # Boreas applanix sensor positions (0.68 m apart)
    'gps2d': ('gps2d',),                                        # VIVID timelist northing/easting
    'lidar3d': ('lidar3d', 'lidar_pos'),                        # pilot: SLAM LiDAR position (x, y, z)
    'lidar2d': ('lidar2d', 'lidar_pos'),                        # pilot retrieval json: the first two coordinates
}
GLOBAL_FRAME_MODES = ('gps2d',)                   # GPS is a global frame: no world_id check (legacy only)


def centre(gt: A.GTTable, ref: A.FrameRef, appearance: str, mode: str) -> np.ndarray:
    """Position used for keyframe distance. mode 'optical': translation of T_w_rgb (appearance rgb) or T_w_dep
    (depth); legacy 'imu' (KITTI poses[f][:3,3]), 'sensor' (Boreas sensor positions), 'gps2d' (VIVID timelist),
    'lidar3d'/'lidar2d' (pilot) read gt.legacy."""
    _check_table(gt, ref)
    if appearance not in ('rgb', 'depth'):
        raise ValueError(f'appearance must be rgb|depth, got {appearance!r}')
    if mode == 'optical':
        return np.asarray(gt.pose(ref.idx, 'rgb' if appearance == 'rgb' else 'dep'), np.float64)[:3, 3].copy()
    if mode not in LEGACY_CENTRE_KEYS:
        raise ValueError(f'unknown keyframe-centre mode {mode!r}')
    app = 'rgb' if appearance == 'rgb' else 'dep'
    declared = (gt.meta or {}).get('legacy_keys', {}).get(mode)
    if isinstance(declared, Mapping):
        declared = declared.get(appearance, declared.get(app))
    names = ((declared,) if declared else ()) + tuple(n.format(app=app) for n in LEGACY_CENTRE_KEYS[mode])
    for name in names:
        if name in gt.legacy:
            p = np.asarray(gt.legacy[name][ref.idx], np.float64).reshape(-1)
            return p[:2].copy() if mode == 'lidar2d' else p.copy()
    raise KeyError(f'kf_centre {mode!r} needs one of {LEGACY_CENTRE_KEYS[mode]} in the legacy arrays of '
                   f'{gt.ds}/{gt.seq} ({gt.gt_id}); has {sorted(gt.legacy)}')


def kf_dist_pass(q: A.SideRef, d: A.SideRef, gt_q: A.GTTable, gt_d: A.GTTable, mode: str = 'optical'
                 ) -> Tuple[float, Optional[str]]:
    """kf_dist and the pass label (as gt_relative_pass with allow_outside: a candidate outside every pass of the
    query row is measured with the pass nearest in time; it is > 40 m away in the map frame either way)."""
    who, qt, mt = _pp_sides(gt_q, gt_d)
    if who is None:
        if mode not in GLOBAL_FRAME_MODES and gt_q.world_id != gt_d.world_id:
            raise ValueError(f'keyframe distance across worlds {gt_q.world_id} / {gt_d.world_id} needs an alignment')
        return float(np.linalg.norm(centre(gt_q, q.frame, q.appearance, mode)
                                    - centre(gt_d, d.frame, d.appearance, mode))), None
    if mode != 'optical':
        raise ValueError(f'keyframe-centre mode {mode!r} is legacy-only; cross-session GT v3 needs optical')
    q_side, m_side = (q, d) if who == 'x' else (d, q)
    _check_table(qt, q_side.frame)
    _check_table(mt, m_side.frame)
    p, status, _ = pass_of(qt, q_side.frame.idx, mt, m_side.frame.idx)
    cq = np.asarray(p['T_w_rgb' if q_side.appearance == 'rgb' else 'T_w_dep'], np.float64)[:3, 3]
    cm = centre(mt, m_side.frame, m_side.appearance, mode)
    return float(np.linalg.norm(cq - cm)), (p['pass_id'] if status == 'inside' else f'outside:{p["pass_id"]}')


def kf_dist(q: A.SideRef, d: A.SideRef, gt_q: A.GTTable, gt_d: A.GTTable, mode: str = 'optical') -> float:
    """Distance between the query's and the candidate's centres; each side's appearance selects its pose
    (per-pass tables: the database row's pass, or the pass nearest in time for a row outside every pass)."""
    return kf_dist_pass(q, d, gt_q, gt_d, mode)[0]


def query_world(key: A.PairKey, query_is_a: bool, T_w_db: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """World pose of the query implied by the estimate T_ab, using the map (DB) pose only:
    query is a (c2l): T_w_q = T_w_db @ inv(T_ab); query is b (l2c): T_w_q = T_w_db @ T_ab."""
    T_ab = se3(R, t)
    T_w_db = np.asarray(T_w_db, np.float64)
    return T_w_db @ inv_se3(T_ab) if query_is_a else T_w_db @ T_ab


def plausible(R: np.ndarray, t: np.ndarray, g: np.ndarray, bounds: Mapping[str, float]) -> bool:
    """angle(R g, g) <= bounds['tilt_deg'], |g . t| <= bounds['height_m'], ||t|| <= bounds['trans_m']."""
    g = np.asarray(g, np.float64).reshape(3)
    g = g / np.linalg.norm(g)
    R = np.asarray(R, np.float64)
    t = np.asarray(t, np.float64).reshape(3)
    tilt = float(np.degrees(np.arccos(np.clip(g @ (R @ g), -1, 1))))
    return (tilt <= float(bounds['tilt_deg']) and abs(float(g @ t)) <= float(bounds['height_m'])
            and float(np.linalg.norm(t)) <= float(bounds['trans_m']))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Evaluation-side helpers (not in the contract; used by candidates / gates)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def db_side_pose(key: A.PairKey, query_is_a: bool, gt_db: A.GTTable) -> np.ndarray:
    """The DB-side pose query_world() composes with: c2l (query = a) -> T_w_dep of b; l2c (query = b) -> the a pose
    (T_w_rgb when a shows RGB). With the GT estimate this returns exactly the query's own side pose."""
    return side_pose(gt_db, key.b, True) if query_is_a else side_pose(gt_db, key.a, False)


def legacy_invert_allowed(cfg: Any, direction: str) -> bool:
    """legacy_invert is legal only under protocol old:* (eval.l2c_gt: inverted) and only for l2c."""
    return bool(getattr(cfg, 'is_legacy', False)) and direction == 'l2c' and cfg.eval.l2c_gt == 'inverted'


def gt_for(cfg: Any, key: A.PairKey, direction: str, gt_a: A.GTTable, gt_b: A.GTTable) -> np.ndarray:
    """gt_relative under a RunConfig: applies eval.l2c_gt and refuses 'inverted' outside old:* / outside l2c."""
    return gt_for_pass(cfg, key, direction, gt_a, gt_b)[0]


def gt_for_pass(cfg: Any, key: A.PairKey, direction: str, gt_a: A.GTTable, gt_b: A.GTTable, *,
                allow_outside: bool = False) -> Tuple[np.ndarray, Optional[str]]:
    """gt_for with the database pass of a cross-session GT v3 pair (gt_relative_pass)."""
    inverted = cfg.eval.l2c_gt == 'inverted'
    if inverted and not legacy_invert_allowed(cfg, direction):
        if not getattr(cfg, 'is_legacy', False):
            raise A.ConfigError('eval.l2c_gt: inverted is legal only under protocol old:*')
        inverted = False   # legacy profiles invert only the l2c direction (c2l was always correct)
    return gt_relative_pass(key, gt_a, gt_b, legacy_invert=inverted, allow_outside=allow_outside)


def pose_ok(rte: Optional[float], rre: Optional[float], thr: Sequence[Optional[float]]) -> bool:
    """rte < thr[0] and (thr[1] is None or rre < thr[1]); (5, None) is the legacy rte-only rule."""
    if rte is None or not np.isfinite(rte):
        return False
    if not rte < float(thr[0]):
        return False
    return thr[1] is None or (rre is not None and rre < float(thr[1]))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Dataset pose compositions (the adapters call these, so the arithmetic is hashed with geometry.py)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def kitti_cam_pose(pose_imu: np.ndarray, T_cam_pose: np.ndarray, R_rect: np.ndarray,
                   frame: str = 'rectified') -> np.ndarray:
    """KITTI-360 image_00 pose: rectified (default) = poses[f] @ T_cam_pose @ inv(R_rect) (= cam0_to_world.txt);
    'unrectified' (legacy) = poses[f] @ T_cam_pose. R_rect is the 4x4 (or 3x3) R_rect_00."""
    R4 = np.eye(4)
    Rr = np.asarray(R_rect, np.float64)
    R4[:3, :3] = Rr[:3, :3]
    T = np.asarray(pose_imu, np.float64) @ np.asarray(T_cam_pose, np.float64)
    if frame == 'rectified':
        return T @ np.linalg.inv(R4)
    if frame == 'unrectified':
        return T
    raise ValueError(f'unknown KITTI pose frame {frame!r}')


def boreas_dep_pose(T_w_lidar: np.ndarray, T_camera_lidar: np.ndarray) -> np.ndarray:
    """Boreas depth-image frame (camera pinhole at LiDAR time): lidar_poses(t_scan) @ inv(T_camera_lidar)."""
    return np.asarray(T_w_lidar, np.float64) @ np.linalg.inv(np.asarray(T_camera_lidar, np.float64))


def vivid_cam_pose(T_w_lidar: np.ndarray, T_lidar_rgb: np.ndarray) -> np.ndarray:
    """VIVID camera pinhole frame: SLAM(t) @ T_lidar_rgb (rgblidar.yaml cam0.T_lidar_rgb)."""
    return np.asarray(T_w_lidar, np.float64) @ np.asarray(T_lidar_rgb, np.float64)


def mounting_vertical(R_cam_up: np.ndarray, up_axis: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Unit vector g in the camera frame of a platform axis: g = R_cam_up @ up_axis (e.g. R_cam_lidar for the LiDAR
    z axis, or R_cam_pose for the IMU z axis)."""
    g = np.asarray(R_cam_up, np.float64)[:3, :3] @ np.asarray(up_axis, np.float64)
    return g / np.linalg.norm(g)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# SLAM trajectories: loading, clock offset, interpolation (port of pilot gt_utils.gt_poses)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════


def load_tum_poses(path: Path) -> np.ndarray:
    """VIVID poses/poses.txt ('# timestamp x y z qx qy qz qw') as [N, 8] float64 rows sorted by time, parsed exactly
    as gt_utils.gt_poses: np.array(sorted([float(v) for v in l.split()[:8]] for l in open(path) if not '#'))."""
    with open(path) as f:
        rows = sorted([float(v) for v in l.split()[:8]] for l in f if not l.startswith('#') and l.strip())
    P = np.array(rows, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 8:
        raise ValueError(f'{path}: expected 8 columns, got shape {P.shape}')
    return P


def clock_offset_const(pose_t0: float, range_t0: float, min_gap: float = 1e6) -> float:
    """c = pose0 - range0 when the two clocks differ by more than 1e6 s (VIVID city: ROS time vs LiDAR clock),
    else 0 (campus: same clock). range_t0 is the FIRST range-timelist stamp (the [::5] list starts with it)."""
    d = float(pose_t0) - float(range_t0)
    return d if abs(d) > min_gap else 0.0


def interp_pose(P: np.ndarray, t: float, max_gap: float = 1.0) -> Optional[np.ndarray]:
    """SLAM pose (4x4) at pose-clock time t: slerp + linear between the keyframes j-1, j with
    j = searchsorted(P[:, 0], t); None when j == 0, j >= N or the keyframes are more than max_gap apart.
    Same arithmetic as gt_utils.gt_poses (bit for bit)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    j = int(np.searchsorted(P[:, 0], t))
    if j == 0 or j >= len(P) or P[j, 0] - P[j - 1, 0] > max_gap:
        return None
    a = (t - P[j - 1, 0]) / (P[j, 0] - P[j - 1, 0])
    T = np.eye(4)
    T[:3, :3] = Slerp([0, 1], Rot.from_quat(P[[j - 1, j], 4:8]))([a]).as_matrix()[0]
    T[:3, 3] = (1 - a) * P[j - 1, 1:4] + a * P[j, 1:4]
    return T


def interp_poses(P: np.ndarray, times: Sequence[float], max_gap: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """interp_pose for many pose-clock times: ([N, 4, 4] float64 NaN-filled, [N] bool valid)."""
    out = np.full((len(times), 4, 4), np.nan)
    ok = np.zeros(len(times), bool)
    for i, t in enumerate(times):
        T = interp_pose(P, float(t), max_gap)
        if T is not None:
            out[i], ok[i] = T, True
    return out, ok


def nearest_pose(P: np.ndarray, t: float, max_dt: float = 0.5) -> Optional[np.ndarray]:
    """Legacy VIVID GT (vivid.frame_pose: nearest_0p5): the keyframe nearest to t if within max_dt, else None
    (eval_zeroshot_refill.build_frames: argmin |pose_ts - t|, dt < 0.5)."""
    from scipy.spatial.transform import Rotation as Rot
    idx = int(np.argmin(np.abs(P[:, 0] - t)))
    if not abs(P[idx, 0] - t) < max_dt:
        return None
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(P[idx, 4:8]).as_matrix()
    T[:3, 3] = P[idx, 1:4]
    return T


def fit_linear_clock(pose_ts: np.ndarray, range_ts: np.ndarray, c0: Optional[float] = None,
                     gate_s: float = 0.02, windows: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)) -> Dict[str, Any]:
    """Linear LiDAR-to-pose clock t_pose = a (t_lidar - t_ref) + t_ref + b (vivid.pose_clock: linear_fit, Q8).

    SLAM keyframes are created from scans, so every keyframe stamp is one scan stamp in the pose clock. Scans are
    0.1 s apart while the constant model drifts by ~80 ms over a drive, so pairing every keyframe with its nearest
    scan under the constant model aliases at the end of the drive. The fit therefore grows a time window: starting
    from c0 (default clock_offset_const), keyframes of the first `windows[0]` of the scan span are paired with their
    nearest predicted scan, pairs with |residual| > gate_s are dropped and (a, b) refitted by least squares; the
    window is then widened and the pairing redone with the refined model, up to the whole span.
    Scan stamps form a regular grid, so the pairing fixes the offset only modulo the scan spacing: c0 must be right to
    within half a scan period (c = pose0 - range0 assumes, as the pilot did, that SLAM starts at the first scan).
    Returns a, b, t_ref, the drift in ppm, residual statistics, the number of pairs used and the largest error of the
    constant model c0 over the span (the drift bound dt-diag reports).
    """
    pose_ts = np.sort(np.asarray(pose_ts, np.float64))
    range_ts = np.sort(np.asarray(range_ts, np.float64))
    if c0 is None:
        c0 = clock_offset_const(pose_ts[0], range_ts[0])
    t_ref = float(range_ts[0])            # centred regressor: no cancellation with 1.6e9 s stamps
    span = float(range_ts[-1] - range_ts[0])
    a, b = 1.0, float(c0)
    used = np.zeros(0, int)
    resid = np.zeros(0)
    for frac in windows:
        pred = a * (range_ts - t_ref) + t_ref + b              # scan stamps mapped to the pose clock
        j = np.clip(np.searchsorted(pred, pose_ts), 1, len(pred) - 1)
        j = np.where(np.abs(pred[j - 1] - pose_ts) <= np.abs(pred[j] - pose_ts), j - 1, j)
        r = pose_ts - pred[j]
        keep = (np.abs(r) <= gate_s) & (range_ts[j] - t_ref <= frac * span + 1e-9)
        if keep.sum() < 2:
            continue
        x = range_ts[j[keep]] - t_ref
        y = pose_ts[keep] - t_ref
        X = np.stack([x, np.ones_like(x)], 1)
        (a_, b_), *_ = np.linalg.lstsq(X, y, rcond=None)
        if np.ptp(x) > 0:
            a, b = float(a_), float(b_)
        else:
            b = float(np.mean(y - x))
        used = np.nonzero(keep)[0]
        resid = y - (a * x + b)
    const_err = float(max(abs(b - c0), abs((a - 1.0) * span + (b - c0))))
    return dict(a=a, b=b, t_ref=t_ref, c0=float(c0), drift_ppm=(a - 1.0) * 1e6, n_pairs=int(len(used)),
                resid_med_s=float(np.median(np.abs(resid))) if len(resid) else None,
                resid_max_s=float(np.max(np.abs(resid))) if len(resid) else None,
                span_s=span, const_model_max_err_s=const_err)


def pose_clock(t_lidar: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
    """Map LiDAR stamps to the pose clock: {'kind': 'const', 'c': c} -> t + c (pilot arithmetic);
    {'kind': 'linear', 'a', 'b', 't_ref'} -> a (t - t_ref) + t_ref + b."""
    t = np.asarray(t_lidar, np.float64)
    if model.get('kind', 'const') == 'const':
        return t + float(model['c'])
    return float(model['a']) * (t - float(model['t_ref'])) + float(model['t_ref']) + float(model['b'])
