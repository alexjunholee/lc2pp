"""dt-diag: VIVID camera, LiDAR and SLAM clocks from sensor content (GT v3, 2026-10-17; contract api.dt_diag_api).

Port of the 2026-10-17 probe (work/probes/dt_diag: dtlib.py, dt_probe.py, joint_curves.py, joint_fit.py,
visual_rot.py, lidar_rot.py, cam_lidar_rot.py, make_clock_file.py). Nothing here uses GPS (only the stamp column of
range_timelists.txt is parsed) or a localisation result. Read-only on the data; writes under --out (default
{work}/gt_vivid_v3/dt_diag) and the clocks file (default {work}/gt_vivid_v3/clocks.json).

Conventions (every time in seconds; t without suffix = LiDAR device clock, the pcd file stamps)
  pcd stamp      start of the Ouster sweep (column 0, LiDAR +x, backward); point time t in [0, 0.1) s; the camera
                 field of view is swept 37-63 ms after the stamp (probe sweep_timing.json, fov_phase.json).
  camera clock   camera_ts = lidar_ts + DT(t), DT(t) = dt_at_t_ref + slope (t - t_ref): one slope for the recording
                 day (84.17 ppm, the first-frame line; the LiDAR was never switched off), one offset per session.
                   physical (deskewed) convention: true capture time of the image;
                   rigid convention: the dt under which a RAW (undeskewed) scan placed at its stamp matches the image
                   (the harness depth model: render.py renders the single raw scan). rigid - physical = phi, the
                   field-of-view phase of the sweep (~50 ms).
  SLAM time      SLAM(clock(t)) = X(t + delta): the SLAM pose evaluated at the pose-clock image of device time t is
                 the vehicle pose at true time t + delta (delta = where in time a SLAM pose sits; ~35 ms campus,
                 ~140 ms city where poses.txt is host-stamped). DT_slam = DT_phys + delta is the dt with
                 T_w_rgb = SLAM(clock(t_img - DT_slam)) at the camera's true pose; the depth image of the raw scan
                 is at true time t_lidar + phi, so T_w_dep = SLAM(clock(t_lidar + DT_rigid - DT_slam)).
                 e = DT_slam - DT_rigid = delta - phi is the one number the harness GT needs besides DT_rigid.

Methods (each one a subcommand; per-session stage-1 outputs are written incrementally and skipped when present)
  curves    edge alignment: LiDAR range-discontinuity points (destaggered organized grid, true jumps and sky
            silhouettes) placed in the world with the session's SLAM, either rigidly at the stamp ('rigid') or each
            column at its own capture time ('deskew'), projected into the 640x512 equidistant fisheye image at
            SLAM(t_img - DT_first - d), scored on a Levinson-Thrun edge field, for d in [-200, 200] ms (2 ms) and a
            grid of camera-frame rotation corrections (yaw x pitch). One file per sample (pcd index).
  fit       joint fit over the sessions: one shared rotation correction, per-session linear clocks, every sample
            curve normalised to unit peak height; constant / fixed-slope (84.17 ppm) / free-slope alternatives,
            sample bootstrap, turn-group offsets, a global day line.
  visrot    camera-vs-SLAM rotation: frame-to-frame camera rotation (tracked features, essential matrix) against
            the SLAM rotation over the same interval; stage 2 (in `clocks`) estimates delta with the physical clock
            (common slope) per session, yaw-only (preferred: sparse keyframes do not follow pitch/roll) and full.
  lidarrot  LiDAR-only SLAM time: ICP rotation increments of deskewed scan pairs against SLAM increments (delta_L,
            independent of the camera).
  camlidar  SLAM-free camera-LiDAR check: camera rotation increments against LiDAR ICP increments (physical DT).
  clocks    assemble clocks.json from the fit and the rotation checks.
  sweep     field-of-view phase of the sweep (where the camera image sits in the 100 ms sweep).

Run from the rerun root (CPU, nice 19), e.g.
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python3 -m lc2rerun.tools.dt_diag curves --seq campus_val1
  ... visrot --seq S ; ... lidarrot --seq S ; ... fit ; ... clocks
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

ALL_SEQS = ('campus_day1', 'campus_day2', 'campus_val1', 'campus_val2', 'city_day1', 'city_day2', 'city_val1',
            'city_val2')
TRAIN_SEQS = ('campus_day1', 'city_day1')
SLOPE = 84.172e-6            # recomputed first-frame day line (adapter clock_line: 84.172 ppm); probe used 84.17 ppm
THETA_MAX = 1.0              # rad: the rgblidar.yaml equidistant polynomial is monotonic only to ~1.11 rad
D_GRID = np.round(np.arange(-200.0, 200.0 + 1e-9, 2.0), 6) * 1e-3
YAW = np.round(np.arange(-1.2, 0.3 + 1e-9, 0.15), 4)
PITCH = np.round(np.arange(-0.2, 0.6 + 1e-9, 0.1), 4)
MARGIN_PX = 4
FIELD_N = dict(sigma=1.0, gamma=0.7, kmax=4, alpha=0.5)
EDGES = dict(jump_m=0.5, rel=0.1, cont=0.3, r_min=1.5, r_max=60.0, vertical=True, sky=True, refl_edges=False)
HOOD_V = 360                 # undistorted rows below this are the hood / dashboard reflections
ROT_GRID = np.round(np.arange(-250.0, 250.0 + 1e-9, 2.0), 6) * 1e-3
S_GRID = np.round(np.arange(-300.0, 150.0 + 1e-9, 2.0), 6) * 1e-3


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    os.replace(tmp, path)


def _save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def parab(x: np.ndarray, y: np.ndarray, i: int, sign: float = 1.0) -> float:
    """Parabolic refinement of an extremum at grid index i (sign +1 for a maximum, -1 for a minimum)."""
    if 0 < i < len(y) - 1:
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if sign * den < 0:
            return float(x[i] + 0.5 * (y[i - 1] - y[i + 1]) / den * (x[1] - x[0]))
    return float(x[i])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Data access (no GPS)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_NP = {('F', 4): '<f4', ('F', 8): '<f8', ('U', 1): 'u1', ('U', 2): '<u2', ('U', 4): '<u4',
       ('I', 1): 'i1', ('I', 2): '<i2', ('I', 4): '<i4'}


def read_pcd_full(path) -> Tuple[np.ndarray, int, int]:
    """Structured array of every point of an organized VIVID pcd (index = col * HEIGHT + ring: column-major)."""
    with open(path, 'rb') as f:
        hdr: Dict[str, List[str]] = {}
        while True:
            b = f.readline()
            if not b:
                raise OSError(f'{path}: no DATA line (empty or truncated pcd)')
            line = b.decode('ascii').strip()
            if not line or line.startswith('#'):
                continue
            k, *v = line.split()
            hdr[k] = v
            if k == 'DATA':
                if v[0] != 'binary':
                    raise OSError(f'{path}: DATA {v[0]} not supported')
                break
        names, sizes, types = hdr['FIELDS'], [int(s) for s in hdr['SIZE']], hdr['TYPE']
        counts = [int(c) for c in hdr.get('COUNT', ['1'] * len(names))]
        dt = []
        for i, (n, s, t, c) in enumerate(zip(names, sizes, types, counts)):
            nm = n if n != '_' else f'_pad{i}'
            dt.append((nm, _NP[(t, s)]) if c == 1 else (nm, _NP[(t, s)], (c,)))
        dtype = np.dtype(dt)
        N, W, H = int(hdr['POINTS'][0]), int(hdr['WIDTH'][0]), int(hdr['HEIGHT'][0])
        raw = f.read(N * dtype.itemsize)
        if len(raw) != N * dtype.itemsize:
            raise OSError(f'{path}: truncated')
    return np.frombuffer(raw, dtype=dtype), W, H


class Seq:
    """One VIVID session: pcd / img stamps from the file names, the SLAM keyframes and the harness pose clock."""

    def __init__(self, seq: str, data_root, pose_clock: str = 'linear_fit'):
        from lc2rerun.datasets import vivid as V
        self.V = V
        self.seq = seq
        self.dir = Path(data_root) / seq
        self.pcd = sorted((self.dir / 'pcd').glob('*.pcd'), key=lambda p: float(p.stem))
        self.pcd_ts = np.array([float(p.stem) for p in self.pcd])
        self.img = sorted((self.dir / 'img').glob('*.png'), key=lambda p: float(p.stem))
        self.img_ts = np.array([float(p.stem) for p in self.img])
        self.tl_ts = np.loadtxt(self.dir / 'range_timelists.txt', usecols=(2,), dtype=np.float64, ndmin=1)
        self.P = V.load_pose_rows(self.dir)
        self.split = abs(self.P[0, 0] - self.tl_ts[0]) > V.CLOCK_SPLIT_S
        self.fit = V.fit_pose_clock(self.P[:, 0], self.tl_ts)
        if pose_clock == 'linear_fit':
            f = self.fit
            self.clock = V.PoseClock('linear', f['c0'], f['alpha'], f['beta'], f['r0'])
        elif pose_clock == 'const_pose0_minus_range0':
            self.clock = V.PoseClock('const', float(self.P[0, 0] - self.tl_ts[0]) if self.split else 0.0)
        else:
            raise A.ConfigError(f'dt-diag: pose_clock {pose_clock!r} unsupported')
        self.dt_first = float(self.img_ts[0] - self.tl_ts[0])

    def slam(self, t_dev: float) -> Optional[np.ndarray]:
        return self.V.interp_slam(self.P, self.clock(t_dev), 1.0)

    def velocity(self, t_dev: float, h: float = 0.05):
        A_, B_ = self.slam(t_dev - h), self.slam(t_dev + h)
        if A_ is None or B_ is None:
            return None
        from scipy.spatial.transform import Rotation as Rot
        D = np.linalg.inv(A_) @ B_
        rv = Rot.from_matrix(D[:3, :3]).as_rotvec() / (2 * h)
        return float(np.linalg.norm(D[:3, 3] / (2 * h))), float(rv[2]), D[:3, 3] / (2 * h)


class Cam:
    """cam0 of rgblidar.yaml at 640x512 (the harness 'vivid_pinhole' camera before undistortion)."""

    def __init__(self, calib_path):
        from lc2rerun.datasets import vivid as V
        self.cal = V.VividCalib(calib_path)
        ph = self.cal.pinhole('vivid_pinhole')
        self.K = ph.K_fisheye.copy()
        self.D = ph.D.reshape(-1).copy()
        self.W, self.H = ph.W, ph.H
        self.T_lidar_rgb = self.cal.T_lidar_rgb.copy()
        self.T_cam_lidar = self.cal.T_cam_lidar.copy()

    def project(self, Pc: np.ndarray, image_bounds: bool = False):
        """Equidistant (OpenCV fisheye) projection of points [..., 3] in the camera frame: (u, v, ok)."""
        x, y, z = Pc[..., 0], Pc[..., 1], Pc[..., 2]
        r = np.sqrt(x * x + y * y)
        th = np.arctan2(r, z)
        k1, k2, k3, k4 = self.D
        th2 = th * th
        thd = th * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
        with np.errstate(divide='ignore', invalid='ignore'):
            s = np.where(r > 1e-9, thd / r, 1.0)
        u = self.K[0, 0] * x * s + self.K[0, 2]
        v = self.K[1, 1] * y * s + self.K[1, 2]
        ok = (z > 0.3) & (th < THETA_MAX)
        if image_bounds:
            ok &= (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1)
        return u, v, ok


def se3_apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


def load_gray(path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f'cannot read {path}')
    return img.astype(np.float32)


def edge_field(gray: np.ndarray, sigma: float = 1.0, gamma: float = 0.9, kmax: int = 12,
               alpha: float = 0.35) -> np.ndarray:
    """Levinson-Thrun edge field: robustly normalised gradient magnitude E, then
    alpha E + (1 - alpha) max_k gamma^k dilate_k(E) (a basin that decays away from edges)."""
    import cv2
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    E = np.sqrt(gx * gx + gy * gy)
    E = np.clip(E / max(float(np.percentile(E, 99)), 1e-6), 0, 1)
    M = E.copy()
    for k in range(1, kmax + 1):
        M = np.maximum(M, (gamma ** k) * cv2.dilate(E, np.ones((2 * k + 1, 2 * k + 1), np.uint8)))
    return (alpha * E + (1 - alpha) * M).astype(np.float32)


def bilinear(F: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = F.shape
    u = np.clip(u, 0, W - 1.001)
    v = np.clip(v, 0, H - 1.001)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    a = u - u0
    b = v - v0
    return ((1 - a) * (1 - b) * F[v0, u0] + a * (1 - b) * F[v0, u0 + 1] + (1 - a) * b * F[v0 + 1, u0]
            + a * b * F[v0 + 1, u0 + 1])


def ring_shifts(arr: np.ndarray, W: int, H: int) -> np.ndarray:
    """Per-ring column shift removing the Ouster channel azimuth stagger (median azimuth offset of the ring)."""
    def grid(name):
        return arr[name].astype(np.float64).reshape(W, H).T
    x, y = grid('x'), grid('y')
    r = np.sqrt(x * x + y * y)
    az = np.degrees(np.arctan2(y, x))
    nom = -360.0 * np.arange(W) / W
    sh = np.zeros(H, dtype=int)
    for i in range(H):
        m = r[i] > 2.0
        if m.sum() < 20:
            continue
        dd = (az[i, m] - nom[m] + 180.0) % 360.0 - 180.0
        sh[i] = int(np.round(-np.median(dd) / (360.0 / W)))
    return sh


def lidar_edges(arr: np.ndarray, W: int, H: int, jump_m: float = 0.5, rel: float = 0.1, cont: float = 0.3,
                r_min: float = 1.5, r_max: float = 60.0, vertical: bool = True, sky: bool = True,
                refl_edges: bool = False, refl_db: float = 1.0) -> Dict[str, np.ndarray]:
    """Foreground side of true range discontinuities on the destaggered grid (probe dtlib.lidar_edges_v2): p is an
    edge when the neighbour a on one side is farther by > max(jump_m, rel R_p) and the surface continues on the other
    side (|R_b - R_p| < cont (R_a - R_p)); sky silhouettes (two no-return neighbours, continuous other side).
    Returns xyz (LiDAR frame), t (s), w, kind (0 along ring, 1 across rings), ring, col."""
    def grid(name):
        return arr[name].astype(np.float64).reshape(W, H).T
    x, y, z = grid('x'), grid('y'), grid('z')
    t = grid('t') * 1e-9
    refl = grid('reflectivity')
    col = np.tile(np.arange(W), (H, 1))
    shifts = ring_shifts(arr, W, H)

    def rolled(A_):
        return np.stack([np.roll(A_[i], shifts[i]) for i in range(H)])
    x, y, z, t, refl, col = (rolled(A_) for A_ in (x, y, z, t, refl, col))
    rng = np.sqrt(x * x + y * y + z * z)
    valid = np.isfinite(rng) & (rng > r_min) & (rng < r_max)
    noret = ~np.isfinite(rng) | (rng < 0.05)
    R = np.where(valid, rng, np.nan)
    w = np.zeros((H, W))
    kind = np.full((H, W), -1)

    def nb(A_, axis, s):
        B = np.roll(A_, s, axis=axis)
        if axis == 0:
            if s > 0:
                B[:s] = np.nan if B.dtype.kind == 'f' else False
            else:
                B[s:] = np.nan if B.dtype.kind == 'f' else False
        return B

    axes = [(1, 0)] + ([(0, 1)] if vertical else [])
    with np.errstate(invalid='ignore'):
        for axis, kd in axes:
            for s in (1, -1):
                Ra, Rb = nb(R, axis, s), nb(R, axis, -s)
                j = Ra - R
                ok = valid & np.isfinite(Ra) & np.isfinite(Rb) & (j > np.maximum(jump_m, rel * R)) & \
                    (np.abs(Rb - R) < cont * j)
                if sky:
                    na1 = nb(noret.astype(float), axis, s) > 0.5
                    na2 = nb(noret.astype(float), axis, 2 * s) > 0.5
                    Rb2 = nb(R, axis, -2 * s)
                    sk = valid & na1 & na2 & np.isfinite(Rb) & np.isfinite(Rb2) & \
                        (np.abs(Rb - R) < 0.05 * R + 0.1) & (np.abs(Rb2 - Rb) < 0.05 * R + 0.1)
                    jj = np.where(sk, 3.0, np.minimum(j, 3.0))
                    ok = ok | sk
                else:
                    jj = np.minimum(j, 3.0)
                ww = np.where(ok, np.sqrt(np.nan_to_num(jj, nan=0.0)), 0.0)
                upd = ww > w
                w = np.where(upd, ww, w)
                kind = np.where(upd, kd, kind)
        if refl_edges:
            lr = np.log10(np.maximum(refl, 1.0))
            for s in (1, -1):
                Ra, Rb = nb(R, 1, s), nb(R, 1, -s)
                la, lb = nb(lr, 1, s), nb(lr, 1, -s)
                contin = np.isfinite(Ra) & np.isfinite(Rb) & (np.abs(Ra - R) < 0.05 + 0.01 * R) & \
                    (np.abs(Rb - R) < 0.05 + 0.01 * R)
                st = np.abs(la - lr)
                ok = valid & contin & (st > refl_db / 10.0) & (np.abs(lb - lr) < 0.3 * st) & (kind < 0)
                ww = np.where(ok, 0.7, 0.0)
                upd = ww > w
                w = np.where(upd, ww, w)
                kind = np.where(upd, 2, kind)
    m = w > 0
    rows, _ = np.nonzero(m)
    return dict(xyz=np.stack([x[m], y[m], z[m]], 1), t=t[m], w=w[m], kind=kind[m], ring=rows, col=col[m])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stage 1a: edge-alignment curves (one file per sample)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def select_samples(S: Seq, bins: int, min_speed: float = 3.0) -> List[Tuple[Tuple[int, float, float, float], str]]:
    """Per time bin: the scan with the largest |yaw rate| (if > 0.08 rad/s) and the fastest straight scan
    (|yaw rate| < 0.03 rad/s), speed > min_speed, SLAM covering [stamp - 0.3 s, stamp + 0.35 s] (probe rule)."""
    ts = S.pcd_ts
    rows = []
    for k in range(0, len(ts), 2):
        t0 = ts[k]
        if any(S.slam(t0 + o) is None for o in (-0.30, -0.15, 0.0, 0.1, 0.2, 0.35)):
            continue
        vel = S.velocity(t0 + 0.05, 0.1)
        if vel is None:
            continue
        sp, yaw, _ = vel
        if sp > min_speed:
            rows.append((int(k), float(t0), sp, yaw))
    if not rows:
        return []
    R = np.array([(r[1], r[2], r[3]) for r in rows])
    edges = np.linspace(ts[0], ts[-1], bins + 1)
    picks = []
    for b in range(bins):
        m = np.nonzero((R[:, 0] >= edges[b]) & (R[:, 0] < edges[b + 1]))[0]
        if len(m) == 0:
            continue
        ay = np.abs(R[m, 2])
        j = m[np.argmax(ay)]
        got_turn = abs(R[j, 2]) > 0.08
        if got_turn:
            picks.append((rows[j], 'turn'))
        st = m[ay < 0.03]
        if len(st):
            j2 = st[np.argmax(R[st, 1])]
            if not got_turn or abs(rows[j2][1] - rows[j][1]) > 2.0:
                picks.append((rows[j2], 'straight'))
    return picks


def rot_grid(yaw=YAW, pitch=PITCH, roll=0.0):
    from scipy.spatial.transform import Rotation as Rot
    combos, rots = [], []
    for y in yaw:
        for p in pitch:
            combos.append((float(y), float(p), float(roll)))
            rots.append(Rot.from_euler('yxz', [y, p, roll], degrees=True).as_matrix())
    return combos, np.stack(rots)


class EdgeSample:
    """One scan and the image nearest to its stamp + DT_first: edge points in the world (rigid and deskew)."""

    def __init__(self, S: Seq, cam: Cam, k: int, kind: str):
        from lc2rerun.datasets import vivid as V
        self.S, self.cam, self.k, self.kind = S, cam, k, kind
        self.t_s = float(S.pcd_ts[k])
        j = int(V.nearest_idx(S.img_ts, self.t_s + S.dt_first)[0])
        self.t_img = float(S.img_ts[j])
        self.img_path = S.img[j]
        gray = load_gray(self.img_path)
        if gray.shape != (cam.H, cam.W):
            raise OSError(f'{self.img_path}: {gray.shape} != {(cam.H, cam.W)}')
        self.FN = edge_field(gray, **FIELD_N)
        arr, W, H = read_pcd_full(S.pcd[k])
        e = lidar_edges(arr, W, H, **EDGES)
        Pc0 = se3_apply(cam.T_cam_lidar, e['xyz'])
        u, v, ok = cam.project(Pc0)
        keep = ok & (u >= MARGIN_PX) & (u < cam.W - MARGIN_PX) & (v >= MARGIN_PX) & (v < cam.H - MARGIN_PX)
        self.p, self.tp, self.w = e['xyz'][keep], e['t'][keep], e['w'][keep]
        self.n = int(keep.sum())
        if self.n < 50:
            raise RuntimeError(f'only {self.n} edge points in the image')
        T0 = S.slam(self.t_s)
        self.Pw = {'rigid': se3_apply(T0, self.p)}
        Pw = np.empty_like(self.p)
        for tc in np.unique(self.tp):
            m = self.tp == tc
            T = S.slam(self.t_s + tc)
            if T is None:
                raise RuntimeError('SLAM gap inside the sweep')
            Pw[m] = se3_apply(T, self.p[m])
        self.Pw['deskew'] = Pw
        vel = S.velocity(self.t_s + 0.05, 0.1)
        self.speed, self.yaw, _ = vel

    def curves(self, model: str, rots: np.ndarray, d_grid: np.ndarray = D_GRID) -> np.ndarray:
        """[n_rot, n_d] weighted mean edge-field value of the projected edge points."""
        cam = self.cam
        Pw = self.Pw[model]
        Pc = np.empty((len(d_grid), self.n, 3))
        for i, d in enumerate(d_grid):
            Tw_l = self.S.slam(self.t_img - self.S.dt_first - d)
            Pc[i] = se3_apply(np.linalg.inv(Tw_l @ cam.T_lidar_rgb), Pw)
        out = np.zeros((len(rots), len(d_grid)), np.float32)
        wsum = self.w.sum()
        for ri, R in enumerate(rots):
            u, v, ok = cam.project(Pc @ R.T, image_bounds=True)
            val = np.zeros(u.shape)
            val[ok] = bilinear(self.FN, u[ok], v[ok])
            out[ri] = (val @ self.w) / wsum
        return out


def run_curves(cfg: A.RunConfig, seq: str, out: Path, bins: int = 50, min_speed: float = 3.0,
               min_edges: int = 150, part: int = 0, nparts: int = 1, limit: int = 0) -> Dict[str, Any]:
    """Per-sample curve files {out}/curves/{seq}/k{k:05d}.npz (skipped when present)."""
    t0 = time.time()
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    cam = Cam(cfg.roots.vivid_calib)
    combos, rots = rot_grid()
    picks = select_samples(S, bins, min_speed)
    if limit:
        picks = picks[:limit]
    d = out / 'curves' / seq
    d.mkdir(parents=True, exist_ok=True)
    n_new = n_skip = n_err = 0
    for i, (row, kind) in enumerate(picks):
        if i % nparts != part:
            continue
        k = row[0]
        f = d / f'k{k:05d}.npz'
        if f.exists() or (d / f'k{k:05d}.err.json').exists():
            n_skip += 1
            continue
        try:
            smp = EdgeSample(S, cam, k, kind)
            if smp.n < min_edges:
                raise RuntimeError(f'only {smp.n} edge points')
        except Exception as ex:  # noqa: BLE001 - recorded per sample, never hidden
            _save_json(dict(k=k, kind=kind, error=repr(ex)), d / f'k{k:05d}.err.json')
            n_err += 1
            continue
        C = {m: smp.curves(m, rots) for m in ('rigid', 'deskew')}
        meta = dict(k=k, kind=kind, t_stamp=smp.t_s, t_img=smp.t_img, img=smp.img_path.name, speed=smp.speed,
                    yaw_rate=smp.yaw, n_edges=smp.n, phase_ms_w=float(1e3 * np.average(smp.tp, weights=smp.w)),
                    img_minus_pred_ms=1e3 * (smp.t_img - (smp.t_s + S.dt_first)), bins=bins)
        _save_npz(f, rigid=C['rigid'], deskew=C['deskew'], meta=json.dumps(meta))
        n_new += 1
        log(f'{seq} k={k} {kind} n={smp.n} ({n_new} new) {time.time() - t0:.0f} s')
    info = dict(seq=seq, dt_first=S.dt_first, t_first=float(S.pcd_ts[0]), t_last=float(S.pcd_ts[-1]),
                clock=S.clock.id(), clock_fit=S.fit, combos=combos, d_grid_ms=[-200, 200, 2],
                params=dict(min_speed=min_speed, min_edges=min_edges, yaw_deg=YAW.tolist(), pitch_deg=PITCH.tolist(),
                            field=FIELD_N, edges=EDGES, theta_max_rad=THETA_MAX, margin_px=MARGIN_PX,
                            image_rule='nearest image to scan_stamp + DT_first'))
    info_path = out / 'curves' / f'{seq}.info.json'
    if part == 0:
        prev = json.loads(info_path.read_text()) if info_path.exists() else {}
        info['bins_run'] = sorted(set(prev.get('bins_run', [])) | {bins})
        _save_json(info, info_path)
    return dict(seq=seq, new=n_new, skipped=n_skip, errors=n_err, picks=len(picks), elapsed_s=time.time() - t0)


EDGE_EXCLUDE_MS = 20.0       # a sample whose own curve peaks within this of the +-200 ms window ends is not used


class SeqCurves:
    """Every curve file of one session (joint fit input).

    Sample rule (added 2026-10-17 after the city_val2 fit with 138 samples locked onto +164.6 ms in both models):
    a sample enters the fit only when its rigid AND its deskew curve (zero rotation correction) have their maximum
    inside the offset window, more than EDGE_EXCLUDE_MS from either end. A curve maximal at the window edge carries
    no timing information inside the window (a ramp: at speed, moving the camera back compresses the projected
    points towards the image centre); 66 of the 138 city_val2 samples did so, against 1-6 per session elsewhere.
    Effect on the other seven sessions <= 1.8 ms (campus_val2 rigid), < 1 ms on the six well-sampled ones."""

    def __init__(self, seq: str, out: Path, exclude_bins: Sequence[int] = (), edge_ms: float = EDGE_EXCLUDE_MS):
        info = json.loads((out / 'curves' / f'{seq}.info.json').read_text())
        self.seq = seq
        self.meta = info
        files = sorted((out / 'curves' / seq).glob('k*.npz'))
        R, Dk, smp = [], [], []
        for f in files:
            z = np.load(f)
            m = json.loads(str(z['meta']))
            if m.get('bins') in exclude_bins:
                continue
            R.append(z['rigid'])
            Dk.append(z['deskew'])
            smp.append(m)
        if not smp:
            raise FileNotFoundError(f'no curve samples for {seq} in {out / "curves" / seq}')
        self.combos = [tuple(c) for c in info['combos']]
        r0 = self.combos.index((0.0, 0.0, 0.0))
        lim = D_GRID[-1] - 1e-3 * edge_ms
        keep = [i for i in range(len(smp)) if abs(D_GRID[int(np.argmax(R[i][r0]))]) < lim
                and abs(D_GRID[int(np.argmax(Dk[i][r0]))]) < lim]
        self.excluded = [dict(k=smp[i]['k'], kind=smp[i]['kind'], t_stamp=smp[i]['t_stamp'],
                              peak_rigid_ms=float(1e3 * D_GRID[int(np.argmax(R[i][r0]))]),
                              peak_deskew_ms=float(1e3 * D_GRID[int(np.argmax(Dk[i][r0]))]))
                         for i in range(len(smp)) if i not in set(keep)]
        self.n_files = len(smp)
        R, Dk, smp = [R[i] for i in keep], [Dk[i] for i in keep], [smp[i] for i in keep]
        self.samples = smp
        self.d = D_GRID
        self.t = np.array([s['t_stamp'] for s in smp])
        self.tm = 0.5 * (info['t_first'] + info['t_last'])
        self.x = self.t - self.tm
        self.yaw = np.array([s['yaw_rate'] for s in smp])
        self.speed = np.array([s['speed'] for s in smp])
        self.r0 = self.combos.index((0.0, 0.0, 0.0))
        self.z = {}
        for model, C in (('rigid', np.array(R, np.float64)), ('deskew', np.array(Dk, np.float64))):
            base = C[:, self.r0, :]
            med = np.median(base, 1)
            h = base.max(1) - med
            h = np.maximum(h, 0.25 * np.median(h))
            self.z[model] = (C - med[:, None, None]) / h[:, None, None]

    def shifted(self, model: str, r: int, b: float, a_grid: np.ndarray) -> np.ndarray:
        Zr = self.z[model][:, r, :]
        out = np.empty((len(self.x), len(a_grid)))
        for i in range(len(self.x)):
            out[i] = np.interp(a_grid + b * self.x[i], self.d, Zr[i], left=0.0, right=0.0)
        return out

    def best_ab(self, model: str, r: int, weights=None, b_grid=None, a_grid=None):
        a_grid = np.round(np.arange(-200.0, 200.0 + 1e-9, 1.0), 6) * 1e-3 if a_grid is None else a_grid
        b_grid = np.round(np.arange(-100.0, 300.0 + 1e-9, 5.0), 6) * 1e-6 if b_grid is None else b_grid
        w = np.ones(len(self.x)) if weights is None else weights
        G = np.empty((len(b_grid), len(a_grid)))
        for j, b in enumerate(b_grid):
            G[j] = w @ self.shifted(model, r, b, a_grid)
        jb, ja = np.unravel_index(np.argmax(G), G.shape)
        return float(G[jb, ja]), float(a_grid[ja]), float(b_grid[jb]), G


def _refine_ab(sc: SeqCurves, model: str, r: int, a0: float, b0: float):
    ag = a0 + np.arange(-6e-3, 6e-3 + 1e-12, 0.25e-3)
    bg = b0 + np.arange(-15e-6, 15e-6 + 1e-15, 1e-6)
    J, a, b, G = sc.best_ab(model, r, None, bg, ag)
    jb, ja = np.unravel_index(np.argmax(G), G.shape)
    return J, parab(ag, G[jb], ja), parab(bg, G[:, ja], jb)


def _refine_fixed(sc: SeqCurves, model: str, r: int, slope: float, a0: float) -> float:
    ag = a0 + np.arange(-4e-3, 4e-3 + 1e-12, 0.25e-3)
    g = sc.shifted(model, r, slope, ag).sum(0)
    return parab(ag, g, int(np.argmax(g)))


def run_fit(cfg: A.RunConfig, out: Path, seqs: Optional[Sequence[str]] = None, rot_from: str = 'all',
            n_boot: int = 300, tag: str = '', slope: float = SLOPE) -> Dict[str, Any]:
    """Joint fit (port of the probe joint_fit.py). Writes {out}/dt_fit{tag}.json."""
    rng = np.random.default_rng(7)
    seqs = list(seqs or [s for s in ALL_SEQS if (out / 'curves' / f'{s}.info.json').exists()])
    SC = {s: SeqCurves(s, out) for s in seqs}
    combos = SC[seqs[0]].combos
    nr = len(combos)
    res: Dict[str, Any] = dict(seqs=seqs, rot_from=rot_from, combos=combos, slope_fixed_ppm=1e6 * slope,
                               n_samples={s: int(len(SC[s].x)) for s in seqs},
                               n_sample_files={s: SC[s].n_files for s in seqs},
                               sample_rule=f'curve maxima more than {EDGE_EXCLUDE_MS} ms inside the window (rigid and '
                                           'deskew, zero rotation)',
                               excluded={s: SC[s].excluded for s in seqs}, per_seq={})
    Jr = {m: {s: np.array([SC[s].best_ab(m, r)[0] for r in range(nr)]) for s in seqs} for m in ('deskew', 'rigid')}
    yaws = sorted(set(c[0] for c in combos))
    pits = sorted(set(c[1] for c in combos))

    def grid_of(v):
        G = np.zeros((len(yaws), len(pits)))
        for r, c in enumerate(combos):
            G[yaws.index(c[0]), pits.index(c[1])] = v[r]
        return G

    def peak2d(v):
        G = grid_of(v)
        iy, ip = np.unravel_index(np.argmax(G), G.shape)
        y_ref = parab(np.array(yaws), G[:, ip], iy) if 0 < iy < len(yaws) - 1 else yaws[iy]
        p_ref = parab(np.array(pits), G[iy], ip) if 0 < ip < len(pits) - 1 else pits[ip]
        return dict(grid_best=(yaws[iy], pits[ip]), refined=(y_ref, p_ref),
                    at_edge=bool(iy in (0, len(yaws) - 1) or ip in (0, len(pits) - 1)))

    out_J = {}
    r0 = SC[seqs[0]].r0
    for m in ('deskew', 'rigid'):
        tot = sum(Jr[m][s] for s in seqs)
        tr = [s for s in seqs if s in TRAIN_SEQS]
        held = [s for s in seqs if s not in TRAIN_SEQS]
        out_J[m] = dict(all=peak2d(tot), J_zero_all=float(tot[r0]), J_best_all=float(tot.max()),
                        gain_pct=float(100 * (tot.max() / tot[r0] - 1)),
                        per_seq={s: peak2d(Jr[m][s]) for s in seqs})
        if tr:
            Jt = sum(Jr[m][s] for s in tr)
            out_J[m]['train'] = peak2d(Jt)
            if held:
                Jh = sum(Jr[m][s] for s in held)
                rt = int(np.argmax(Jt))
                out_J[m]['held_out'] = peak2d(Jh)
                out_J[m]['held_out_gain_at_train_best_pct'] = float(100 * (Jh[rt] / Jh[r0] - 1))
                out_J[m]['held_out_gain_at_own_best_pct'] = float(100 * (Jh.max() / Jh[r0] - 1))
    res['J'] = out_J
    src = {'all': sum(Jr['deskew'][s] for s in seqs),
           'train': sum(Jr['deskew'][s] for s in seqs if s in TRAIN_SEQS) if any(s in TRAIN_SEQS for s in seqs)
           else None, 'zero': None}[rot_from]
    r_star = r0 if src is None else int(np.argmax(src))
    res['r_star'] = combos[r_star]
    log('chosen rotation correction (yaw, pitch, roll deg):', combos[r_star])
    for s in seqs:
        sc = SC[s]
        ps: Dict[str, Any] = dict(t_first=sc.meta['t_first'], t_last=sc.meta['t_last'], t_mid=sc.tm,
                                  dt_first=sc.meta['dt_first'], n=int(len(sc.x)),
                                  span_s=sc.meta['t_last'] - sc.meta['t_first'])
        for m in ('deskew', 'rigid'):
            mm: Dict[str, Any] = {}
            for label, r in (('dR', r_star), ('zero', sc.r0)):
                J, a0, b0, _ = sc.best_ab(m, r)
                Jf, af, bf = _refine_ab(sc, m, r, a0, b0)
                Jc, ac, _, _ = sc.best_ab(m, r, None, np.array([0.0]))
                Jl, al, _, _ = sc.best_ab(m, r, None, np.array([slope]))
                mm[label] = dict(J=Jf, a_ms=1e3 * af, b_ppm=1e6 * bf, J_const=Jc, a_const_ms=1e3 * ac,
                                 J_fixed=Jl, a_fixed_ms=1e3 * _refine_fixed(sc, m, r, slope, al))
            J, a0, b0, _ = sc.best_ab(m, r_star)
            n = len(sc.x)
            ag = a0 + np.arange(-40e-3, 40e-3 + 1e-12, 1e-3)
            bg = np.round(np.arange(-60.0, 260.0 + 1e-9, 5.0), 6) * 1e-6
            S3 = np.stack([sc.shifted(m, r_star, b, ag) for b in bg])
            ib0 = int(np.argmin(np.abs(bg)))
            Sl = sc.shifted(m, r_star, slope, ag)
            bs_a, bs_b, bs_c, bs_l = [], [], [], []
            for _ in range(n_boot):
                w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                G = np.tensordot(S3, w, axes=([1], [0]))
                jb, ja = np.unravel_index(np.argmax(G), G.shape)
                bs_a.append(ag[ja])
                bs_b.append(bg[jb])
                bs_c.append(ag[int(np.argmax(G[ib0]))])
                gl = w @ Sl
                bs_l.append(parab(ag, gl, int(np.argmax(gl))))
            bs_a, bs_b, bs_c, bs_l = (1e3 * np.array(bs_a), 1e6 * np.array(bs_b), 1e3 * np.array(bs_c),
                                      1e3 * np.array(bs_l))
            mm['boot'] = dict(a_ms_std=float(bs_a.std()), b_ppm_p16_p50_p84=np.percentile(bs_b, [16, 50, 84]).tolist(),
                              b_ppm_std=float(bs_b.std()), a_const_ms_std=float(bs_c.std()),
                              a_fixed_ms_std=float(bs_l.std()), n_boot=n_boot)
            Zr = sc.z[m][:, r_star, :]
            mm['sample_peaks_ms'] = [1e3 * parab(sc.d, Zr[i], int(np.argmax(Zr[i]))) for i in range(n)]
            a_f, b_f = mm['dR']['a_fixed_ms'] * 1e-3, slope
            dg = np.arange(-60e-3, 60e-3 + 1e-12, 1e-3)
            groups = {}
            for name, mk in (('right', sc.yaw < -0.08), ('left', sc.yaw > 0.08), ('straight', np.abs(sc.yaw) < 0.03)):
                idx = np.nonzero(mk)[0]
                if len(idx) < 3:
                    groups[name] = dict(n=int(len(idx)))
                    continue
                curves_g = np.array([np.interp(a_f + b_f * sc.x[i] + dg, sc.d, Zr[i], left=0.0, right=0.0)
                                     for i in idx])
                tot = curves_g.sum(0)
                bsg = []
                for _ in range(200):
                    tt = curves_g[rng.integers(0, len(idx), len(idx))].sum(0)
                    bsg.append(dg[int(np.argmax(tt))])
                groups[name] = dict(n=int(len(idx)), offset_ms=1e3 * parab(dg, tot, int(np.argmax(tot))),
                                    boot_std_ms=float(1e3 * np.std(bsg)))
            mm['turn_groups_fixed_slope'] = groups
            ps[m] = mm
        ps['t'] = sc.t.tolist()
        ps['yaw_rate'] = sc.yaw.tolist()
        ps['speed'] = sc.speed.tolist()
        ps['phase_ms_w'] = [s_['phase_ms_w'] for s_ in sc.samples]
        res['per_seq'][s] = ps
        d_, r_ = ps['deskew']['dR'], ps['rigid']['dR']
        log(f"{s:12s} n={ps['n']:3d} rigid fixed-slope {r_['a_fixed_ms']:+6.1f} +- {ps['rigid']['boot']['a_fixed_ms_std']:.1f} ms"
            f" | deskew {d_['a_fixed_ms']:+6.1f} +- {ps['deskew']['boot']['a_fixed_ms_std']:.1f} ms | free slopes "
            f"{r_['b_ppm']:+.0f} / {d_['b_ppm']:+.0f} ppm")
    # one day line through every session (content-based), fixed rotation r_star
    first_a = _first_frame_line(cfg)
    a_l, b_l = first_a['a'], first_a['b']
    dA = np.round(np.arange(-150.0, 150.0 + 1e-9, 1.0), 6) * 1e-3
    Bg = np.round(np.arange(70.0, 100.0 + 1e-9, 0.25), 6) * 1e-6
    res['first_frame_line'] = first_a
    res['global_line'] = {}
    for m in ('deskew', 'rigid'):
        per = {}
        for s in seqs:
            sc = SC[s]
            Zr = sc.z[m][:, r_star, :]
            G = np.zeros((len(Bg), len(dA)))
            for jb, B in enumerate(Bg):
                base = a_l + B * sc.t - sc.meta['dt_first']
                for i in range(len(sc.t)):
                    G[jb] += np.interp(base[i] + dA, sc.d, Zr[i], left=0.0, right=0.0)
            per[s] = G
        tot = sum(per.values())
        jb, ja = np.unravel_index(np.argmax(tot), tot.shape)
        B_hat = parab(Bg, tot[:, ja], jb)
        dA_hat = parab(dA, tot[jb], ja)
        offs = {s: 1e3 * (parab(dA, per[s][jb], int(np.argmax(per[s][jb]))) - dA_hat) for s in seqs}
        res['global_line'][m] = dict(B_ppm=1e6 * B_hat, A=a_l + dA_hat, A_minus_first_frame_line_ms=1e3 * dA_hat,
                                     per_seq_offset_about_line_ms=offs, B_at_grid_edge=bool(jb in (0, len(Bg) - 1)))
    path = out / f'dt_fit{tag}.json'
    _save_json(res, path)
    log('wrote', path)
    return res


def _first_frame_line(cfg: A.RunConfig) -> Dict[str, Any]:
    """Least-squares line through the first-frame offsets (first img file stamp - first range stamp) of the 8
    sessions of the recording day (the adapter's clock_line uses img_timelists; the stamps agree)."""
    t0, off = [], []
    for s in ALL_SEQS:
        d = Path(cfg.roots.vivid) / s
        img0 = min(float(p.stem) for p in (d / 'img').glob('*.png'))
        with open(d / 'range_timelists.txt') as f:
            r0 = float(f.readline().split()[2])
        t0.append(r0)
        off.append(img0 - r0)
    t0, off = np.array(t0), np.array(off)
    tm = float(t0.mean())
    b, a_c = np.polyfit(t0 - tm, off - off.mean(), 1)
    a = float(off.mean() + a_c - b * tm)
    return dict(a=a, b=float(b), ppm=float(1e6 * b), resid_ms={s: float(1e3 * (o - (a + b * t)))
                                                                 for s, o, t in zip(ALL_SEQS, off, t0)})


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stage 1b: rotation increments (camera, LiDAR) for the time checks
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def camera_rotation(cv2, g1, g2, K, mask):
    """Rotation of camera 2 in camera-1 axes from tracked features (essential matrix, RANSAC), or None."""
    p1 = cv2.goodFeaturesToTrack(g1, maxCorners=600, qualityLevel=0.01, minDistance=8, mask=mask)
    if p1 is None or len(p1) < 40:
        return None
    p2, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p1, None, winSize=(21, 21), maxLevel=3)
    p1b, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, p2, None, winSize=(21, 21), maxLevel=3)
    fb = np.linalg.norm((p1 - p1b).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5)
    if ok.sum() < 40:
        return None
    a, b = p1[ok].reshape(-1, 2), p2[ok].reshape(-1, 2)
    E, inl = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=0.6)
    if E is None or E.shape != (3, 3):
        return None
    n_in, R, t, _ = cv2.recoverPose(E, a, b, K, mask=inl)
    if n_in < 30:
        return None
    return R.T, int(n_in)


def run_visrot_pairs(cfg: A.RunConfig, seq: str, out: Path, stride: int = 2, gap: int = 6, min_yaw: float = 0.06,
                     min_speed: float = 1.5) -> Dict[str, Any]:
    """Camera rotation increments over `gap` frames at turns (probe visual_rot.py, gap 6 / stride 2 as run).
    Writes {out}/visrot/{seq}.npz (resumable in blocks of 200 candidates)."""
    import cv2
    from scipy.spatial.transform import Rotation as Rot
    cv2.setNumThreads(1)
    t0 = time.time()
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    cam = Cam(cfg.roots.vivid_calib)
    ph = cam.cal.pinhole('vivid_pinhole')
    K = ph.K_pin
    mask = np.zeros((ph.H, ph.W), np.uint8)
    mask[20:HOOD_V, 10:ph.W - 10] = 255
    cand = []
    for k in range(0, len(S.img_ts) - gap, stride):
        tau = S.img_ts[k] - S.dt_first
        v = S.velocity(tau + 0.05, 0.1)
        if v is None or S.slam(tau - 0.3) is None or S.slam(tau + 0.3 + gap / 30.0) is None:
            continue
        if v[0] > min_speed and abs(v[1]) > min_yaw:
            cand.append(k)
    d = out / 'visrot' / seq
    d.mkdir(parents=True, exist_ok=True)
    blocks = [cand[i:i + 200] for i in range(0, len(cand), 200)]
    for bi, blk in enumerate(blocks):
        f = d / f'block{bi:04d}.npz'
        if f.exists():
            continue
        ks, rv, nin = [], [], []
        for k in blk:
            g1 = ph.undistort(cv2.imread(str(S.img[k]), cv2.IMREAD_GRAYSCALE))
            g2 = ph.undistort(cv2.imread(str(S.img[k + gap]), cv2.IMREAD_GRAYSCALE))
            r = camera_rotation(cv2, g1, g2, K, mask)
            if r is None:
                continue
            ks.append(k)
            rv.append(Rot.from_matrix(r[0]).as_rotvec())
            nin.append(r[1])
        _save_npz(f, k=np.array(ks, np.int64), rotvec=np.array(rv).reshape(-1, 3), n_in=np.array(nin, np.int64))
        log(f'{seq} visrot block {bi + 1}/{len(blocks)}: {len(ks)} pairs, {time.time() - t0:.0f} s')
    meta = dict(seq=seq, gap=gap, stride=stride, min_yaw=min_yaw, min_speed=min_speed, n_candidates=len(cand),
                n_blocks=len(blocks), dt_first=S.dt_first, clock=S.clock.id(), elapsed_s=time.time() - t0)
    _save_json(meta, out / 'visrot' / f'{seq}.info.json')
    return meta


def load_visrot(out: Path, seq: str) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    meta = json.loads((out / 'visrot' / f'{seq}.info.json').read_text())
    ks, rv, nin = [], [], []
    for bi in range(meta['n_blocks']):
        z = np.load(out / 'visrot' / seq / f'block{bi:04d}.npz')
        ks.append(z['k'])
        rv.append(z['rotvec'])
        nin.append(z['n_in'])
    return meta, np.concatenate(ks), np.concatenate(rv), np.concatenate(nin)


def deskewed_scan(S: Seq, k: int, r_min: float = 2.0, r_max: float = 60.0) -> np.ndarray:
    """Points of scan k in the LiDAR frame at its stamp (SLAM relative motion inside the sweep)."""
    arr, W, H = read_pcd_full(S.pcd[k])
    xyz = np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float64)
    t = arr['t'].astype(np.float64) * 1e-9
    r = np.linalg.norm(xyz, axis=1)
    m = np.isfinite(r) & (r > r_min) & (r < r_max)
    xyz, t = xyz[m], t[m]
    t0 = S.pcd_ts[k]
    T0inv = np.linalg.inv(S.slam(t0))
    out = np.empty_like(xyz)
    for tc in np.unique(t):
        mm = t == tc
        out[mm] = se3_apply(T0inv @ S.slam(t0 + tc), xyz[mm])
    return out


def run_lidarrot_pairs(cfg: A.RunConfig, seq: str, out: Path, step: int = 3, gap: int = 2, min_yaw: float = 0.06,
                       min_speed: float = 2.0, voxel: float = 0.25) -> Dict[str, Any]:
    """ICP increments between deskewed scans (k, k + gap) at turns (probe lidar_rot.py). {out}/lidarrot/{seq}.npz."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    t0 = time.time()
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)

    def to_pc(P):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc = pc.voxel_down_sample(voxel)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
        return pc

    pairs = []
    for k in range(0, len(S.pcd_ts) - gap, step):
        tk = S.pcd_ts[k]
        if any(S.slam(tk + o) is None for o in (-0.35, 0.0, 0.1, gap * 0.1 + 0.1, gap * 0.1 + 0.2)):
            continue
        v = S.velocity(tk + 0.1, 0.1)
        if v is None or v[0] < min_speed or abs(v[1]) < min_yaw:
            continue
        pairs.append(k)
    d = out / 'lidarrot' / seq
    d.mkdir(parents=True, exist_ok=True)
    blocks = [pairs[i:i + 100] for i in range(0, len(pairs), 100)]
    for bi, blk in enumerate(blocks):
        f = d / f'block{bi:04d}.npz'
        if f.exists():
            continue
        ks, Ts, fit, rmse = [], [], [], []
        for k in blk:
            A_, B_ = deskewed_scan(S, k), deskewed_scan(S, k + gap)
            T_init = np.linalg.inv(S.slam(S.pcd_ts[k])) @ S.slam(S.pcd_ts[k + gap])
            r = reg.registration_icp(to_pc(B_), to_pc(A_), 0.6, T_init, reg.TransformationEstimationPointToPlane(),
                                     reg.ICPConvergenceCriteria(max_iteration=60, relative_fitness=1e-7,
                                                                relative_rmse=1e-7))
            if r.fitness < 0.5:
                continue
            ks.append(k)
            Ts.append(np.asarray(r.transformation).copy())
            fit.append(float(r.fitness))
            rmse.append(float(r.inlier_rmse))
        _save_npz(f, k=np.array(ks, np.int64), T=np.array(Ts).reshape(-1, 4, 4), fitness=np.array(fit),
                  rmse=np.array(rmse))
        log(f'{seq} lidarrot block {bi + 1}/{len(blocks)}: {len(ks)} pairs, {time.time() - t0:.0f} s')
    meta = dict(seq=seq, step=step, gap=gap, min_yaw=min_yaw, min_speed=min_speed, voxel=voxel,
                n_candidates=len(pairs), n_blocks=len(blocks), clock=S.clock.id(), elapsed_s=time.time() - t0)
    _save_json(meta, out / 'lidarrot' / f'{seq}.info.json')
    return meta


def load_blocks(out: Path, kind: str, seq: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    meta = json.loads((out / kind / f'{seq}.info.json').read_text())
    parts: Dict[str, List[np.ndarray]] = {}
    for bi in range(meta['n_blocks']):
        z = np.load(out / kind / seq / f'block{bi:04d}.npz')
        for k in z.files:
            parts.setdefault(k, []).append(z[k])
    return meta, {k: np.concatenate(v) for k, v in parts.items()}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stage 2: time estimates from the rotation increments
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _robust_min(C: np.ndarray, grid: np.ndarray, tt: np.ndarray, rng, n_boot: int = 400) -> Dict[str, Any]:
    """Minimum of the summed per-pair cost (capped at 4x the 90th percentile of the per-pair minima), parabolic
    refinement, block bootstrap over 10 s time blocks (pairs within a turn are correlated)."""
    cap = np.percentile(C.min(1), 90) * 4 + 1e-12
    Cc = np.minimum(C, cap)
    tot = Cc.sum(0)
    j = int(np.argmin(tot))
    est = parab(grid, tot, j, sign=-1.0)
    blk = np.floor((tt - tt.min()) / 10.0).astype(int)
    ub = np.unique(blk)
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(ub, len(ub))
        w = np.zeros(len(tt))
        for p in pick:
            w += (blk == p)
        tb = (Cc * w[:, None]).sum(0)
        bs.append(parab(grid, tb, int(np.argmin(tb)), sign=-1.0))
    bs = np.array(bs)
    return dict(value=est, boot_std=float(bs.std()), boot_p16_p84=np.percentile(bs, [16, 84]).tolist(),
                n_pairs=int(len(tt)), n_blocks=int(len(ub)), at_grid_edge=bool(j in (0, len(grid) - 1)),
                resid_deg_median_at_best=float(np.degrees(np.median(np.sqrt(C[:, j])))),
                cost_curve=tot.tolist())


def slam_delta_from_visrot(cfg: A.RunConfig, seq: str, out: Path, a_phys: float, slope: float,
                           grid: np.ndarray = ROT_GRID) -> Dict[str, Any]:
    """delta (SLAM time attribution) from the camera rotation increments: camera device time of image j under the
    physical clock tau_j = (t_img_j - a_phys) / (1 + slope), SLAM rotation over [tau_j - delta, tau_j+gap - delta].
    DT_slam(t) = DT_phys(t) + delta (same slope)."""
    from scipy.spatial.transform import Rotation as Rot
    meta, ks, rv, _ = load_visrot(out, seq)
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    gap = int(meta['gap'])
    R_lc = Cam(cfg.roots.vivid_calib).T_lidar_rgb[:3, :3]
    tau_a = (S.img_ts[ks] - a_phys) / (1.0 + slope)
    tau_b = (S.img_ts[ks + gap] - a_phys) / (1.0 + slope)
    n = len(ks)
    cost = np.full((n, len(grid)), np.nan)
    cost_y = np.full((n, len(grid)), np.nan)
    for jd, dl in enumerate(grid):
        for i in range(n):
            P0 = S.slam(tau_a[i] - dl)
            P1 = S.slam(tau_b[i] - dl)
            if P0 is None or P1 is None:
                continue
            Rs = (P0[:3, :3] @ R_lc).T @ (P1[:3, :3] @ R_lc)
            Rc = Rot.from_rotvec(rv[i]).as_matrix()
            dr = Rot.from_matrix(Rc.T @ Rs).as_rotvec()
            cost[i, jd] = float(dr @ dr)
            cost_y[i, jd] = float((Rot.from_matrix(Rs).as_rotvec()[1] - rv[i, 1]) ** 2)
    good = np.isfinite(cost).all(1)
    rng = np.random.default_rng(3)
    tt = tau_a[good]
    full = _robust_min(cost[good], grid, tt, rng)
    yaw = _robust_min(cost_y[good], grid, tt, rng)
    segs = []
    edges = np.linspace(S.pcd_ts[0], S.pcd_ts[-1], 7)
    capy = np.percentile(cost_y[good].min(1), 90) * 4 + 1e-12
    for s in range(6):
        m = (tt >= edges[s]) & (tt <= edges[s + 1])
        if m.sum() < 20:
            segs.append(None)
            continue
        tc = np.minimum(cost_y[good][m], capy).sum(0)
        segs.append(dict(t_mid=float(tt[m].mean()), n=int(m.sum()), delta_ms=1e3 * parab(grid, tc, int(np.argmin(tc)),
                                                                                          sign=-1.0)))
    return dict(seq=seq, method='camera-vs-SLAM rotation (port of probe visual_rot.py, physical clock, common slope)',
                gap_frames=gap, n_candidates=meta['n_candidates'], a_phys=a_phys, slope_ppm=1e6 * slope,
                yaw_only={k: (1e3 * v if k in ('value', 'boot_std') else v) for k, v in yaw.items()
                          if k != 'cost_curve'},
                full={k: (1e3 * v if k in ('value', 'boot_std') else v) for k, v in full.items() if k != 'cost_curve'},
                yaw_segments_ms=segs, units='ms (value = delta, the SLAM pose sits delta after the true time)',
                cost_curves=dict(grid_ms=(1e3 * grid).tolist(), yaw=yaw['cost_curve'], full=full['cost_curve']))


def slam_delta_from_lidarrot(cfg: A.RunConfig, seq: str, out: Path, grid: np.ndarray = S_GRID) -> Dict[str, Any]:
    """delta_L from LiDAR-only ICP increments: SLAM increment over [t_k + s, t_k+gap + s]; minimum at s = -delta."""
    from scipy.spatial.transform import Rotation as Rot
    meta, z = load_blocks(out, 'lidarrot', seq)
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    gap = int(meta['gap'])
    ks, Ts = z['k'], z['T']
    n = len(ks)
    cost = np.full((n, len(grid)), np.nan)
    cost_y = np.full((n, len(grid)), np.nan)
    for i in range(n):
        Ri = Ts[i][:3, :3]
        yi = Rot.from_matrix(Ri).as_rotvec()[2]
        for j, s in enumerate(grid):
            P0 = S.slam(S.pcd_ts[ks[i]] + s)
            P1 = S.slam(S.pcd_ts[ks[i] + gap] + s)
            if P0 is None or P1 is None:
                continue
            Rs = P0[:3, :3].T @ P1[:3, :3]
            dr = Rot.from_matrix(Ri.T @ Rs).as_rotvec()
            cost[i, j] = float(dr @ dr)
            cost_y[i, j] = float((Rot.from_matrix(Rs).as_rotvec()[2] - yi) ** 2)
    good = np.isfinite(cost).all(1)
    tt = S.pcd_ts[ks][good]
    rng = np.random.default_rng(5)
    res = dict(seq=seq, method='LiDAR-only ICP rotation increments vs SLAM (port of probe lidar_rot.py)',
               n_pairs=int(good.sum()), gap_scans=gap, fitness_median=float(np.median(z['fitness'])) if n else None)
    for name, Cm in (('full', cost[good]), ('yaw', cost_y[good])):
        r = _robust_min(Cm, grid, tt, rng)
        res[name] = dict(delta_ms=-1e3 * r['value'], boot_std_ms=1e3 * r['boot_std'], n_pairs=r['n_pairs'],
                         at_grid_edge=r['at_grid_edge'], resid_deg_median_at_best=r['resid_deg_median_at_best'])
    return res


def run_camlidar(cfg: A.RunConfig, seq: str, out: Path, min_yaw: float = 0.06, min_speed: float = 2.0,
                 cam_gap: int = 6, cam_stride: int = 2, voxel: float = 0.25) -> Dict[str, Any]:
    """SLAM-free check of the physical camera offset (probe cam_lidar_rot.py): LiDAR yaw rate from ICP of consecutive
    deskewed scans inside turning runs, camera yaw increments from tracked features; DT minimises the yaw difference
    over [t_img_j - DT, t_img_j+gap - DT]. The SLAM selects turning segments only (no timing from it).
    Writes {out}/camlidar/{seq}.json."""
    import cv2
    import open3d as o3d
    from scipy.spatial.transform import Rotation as Rot
    cv2.setNumThreads(1)
    reg = o3d.pipelines.registration
    t0 = time.time()
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    cam = Cam(cfg.roots.vivid_calib)
    R_lc = cam.T_lidar_rgb[:3, :3]
    ph = cam.cal.pinhole('vivid_pinhole')
    K = ph.K_pin
    mask = np.zeros((ph.H, ph.W), np.uint8)
    mask[20:HOOD_V, 10:ph.W - 10] = 255

    def to_pc(P):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc = pc.voxel_down_sample(voxel)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
        return pc

    turning = np.zeros(len(S.pcd_ts), bool)
    for k in range(len(S.pcd_ts)):
        v = S.velocity(S.pcd_ts[k] + 0.05, 0.1)
        if v is not None and v[0] > min_speed and abs(v[1]) > min_yaw and S.slam(S.pcd_ts[k] + 0.35) is not None \
                and S.slam(S.pcd_ts[k] - 0.05) is not None:
            turning[k] = True
    lid, pcs = [], {}
    for k in range(len(S.pcd_ts) - 1):
        if not (turning[k] and turning[k + 1]):
            continue
        for kk in (k, k + 1):
            if kk not in pcs:
                pcs[kk] = to_pc(deskewed_scan(S, kk))
        T_init = np.linalg.inv(S.slam(S.pcd_ts[k])) @ S.slam(S.pcd_ts[k + 1])
        r = reg.registration_icp(pcs[k + 1], pcs[k], 0.6, T_init, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=60, relative_fitness=1e-7, relative_rmse=1e-7))
        for kk in list(pcs):
            if kk < k:
                del pcs[kk]
        if r.fitness < 0.5:
            continue
        Rl = np.asarray(r.transformation)[:3, :3]
        lid.append((S.pcd_ts[k], S.pcd_ts[k + 1], Rot.from_matrix(R_lc.T @ Rl @ R_lc).as_rotvec()))
    lt0 = np.array([x[0] for x in lid])
    lt1 = np.array([x[1] for x in lid])
    lrv = np.array([x[2] for x in lid])

    def lidar_yaw_between(ta, tb):
        if ta >= tb:
            return np.nan
        i = np.searchsorted(lt1, ta, side='right')
        tot, tcur = 0.0, ta
        while tcur < tb - 1e-9:
            if i >= len(lt0) or lt0[i] > tcur + 1e-6:
                return np.nan
            seg_end = min(lt1[i], tb)
            tot += lrv[i, 1] * (seg_end - tcur) / (lt1[i] - lt0[i])
            tcur = seg_end
            i += 1
        return tot

    camr = []
    for j in range(0, len(S.img_ts) - cam_gap, cam_stride):
        tau = S.img_ts[j] - S.dt_first
        k = int(np.searchsorted(S.pcd_ts, tau))
        if k <= 1 or k >= len(S.pcd_ts) - 2 or not turning[k - 1:k + 2].all():
            continue
        g1 = ph.undistort(cv2.imread(str(S.img[j]), cv2.IMREAD_GRAYSCALE))
        g2 = ph.undistort(cv2.imread(str(S.img[j + cam_gap]), cv2.IMREAD_GRAYSCALE))
        rr = camera_rotation(cv2, g1, g2, K, mask)
        if rr is None:
            continue
        camr.append((S.img_ts[j], S.img_ts[j + cam_gap], Rot.from_matrix(rr[0]).as_rotvec()))
    grid = ROT_GRID
    cost = np.full((len(camr), len(grid)), np.nan)
    for i, (ta, tb, rv) in enumerate(camr):
        for jd, dd in enumerate(grid):
            yl = lidar_yaw_between(ta - S.dt_first - dd, tb - S.dt_first - dd)
            if np.isfinite(yl):
                cost[i, jd] = (yl - rv[1]) ** 2
    good = np.isfinite(cost).sum(1) > 0.9 * len(grid)
    C = cost[good]
    med = np.nanmedian(C, 1)
    C = np.where(np.isfinite(C), C, med[:, None])
    tt = np.array([c[0] for c in camr])[good]
    r = _robust_min(C, grid, tt, np.random.default_rng(11))
    res = dict(seq=seq, method='SLAM-free camera vs LiDAR-ICP yaw (port of probe cam_lidar_rot.py)',
               n_lidar_increments=len(lid), n_cam_pairs=int(good.sum()), dt_first=S.dt_first,
               d_ms=1e3 * r['value'], boot_std_ms=1e3 * r['boot_std'], t_mean_cam_pairs=float(np.mean(tt)),
               t_mean_dev=float(np.mean(tt) - S.dt_first),
               DT=S.dt_first + r['value'], at_grid_edge=r['at_grid_edge'], elapsed_s=time.time() - t0,
               note='DT is the physical camera offset at t_mean_cam_pairs (camera_ts = lidar_ts + DT)')
    _save_json(res, out / 'camlidar' / f'{seq}.json')
    return res


def run_sweep(cfg: A.RunConfig, seq: str, n_scans: int = 12) -> Dict[str, Any]:
    """Field-of-view phase: per-point time of the returns that project into the 640x512 image."""
    S = Seq(seq, cfg.roots.vivid, cfg.vivid.pose_clock)
    cam = Cam(cfg.roots.vivid_calib)
    ts = []
    for k in np.linspace(50, len(S.pcd) - 50, n_scans).astype(int):
        arr, W, H = read_pcd_full(S.pcd[k])
        xyz = np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float64)
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0.1)
        u, v, okc = cam.project(se3_apply(cam.T_cam_lidar, xyz))
        m = ok & okc & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H)
        ts.append(arr['t'].astype(np.float64)[m] * 1e-9)
    t = 1e3 * np.concatenate(ts)
    return dict(seq=seq, n_scans=n_scans, fov_t_ms=dict(min=float(t.min()), p5=float(np.percentile(t, 5)),
                                                        mean=float(t.mean()), median=float(np.median(t)),
                                                        p95=float(np.percentile(t, 95)), max=float(t.max())))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# clocks.json
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def clock_at(c: Mapping[str, float], t) -> Any:
    """DT(t) = dt_at_t_ref + slope (t - t_ref) of one clock entry (seconds)."""
    return float(c['dt_at_t_ref']) + float(c['slope']) * (np.asarray(t, np.float64) - float(c['t_ref']))


def clock_ab(c: Mapping[str, float]) -> Tuple[float, float]:
    """(a, b) with camera_ts = lidar_ts + a + b lidar_ts (the harness CamVariant dt / drift form)."""
    b = float(c['slope'])
    return float(c['dt_at_t_ref']) - b * float(c['t_ref']), b


def _inputs_key(out: Path, kind: str, seq: str, **extra) -> str:
    """Identity of a stage-2 estimate: the stage-1 block files it reads and its parameters."""
    files = sorted((out / kind / seq).glob('block*.npz'))
    return A.stable_hash(dict(files=[(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in files], **extra), 16)


def visrot_delta(cfg: A.RunConfig, seq: str, out: Path, a_phys: float, slope: float = SLOPE) -> Dict[str, Any]:
    """slam_delta_from_visrot, cached in {out}/visrot/{seq}.delta.json (recomputed when its inputs change)."""
    key = _inputs_key(out, 'visrot', seq, a_phys=round(a_phys, 9), slope=slope, pose_clock=cfg.vivid.pose_clock)
    f = out / 'visrot' / f'{seq}.delta.json'
    if f.exists():
        old = json.loads(f.read_text())
        if old.get('inputs_key') == key:
            return old
    vr = slam_delta_from_visrot(cfg, seq, out, a_phys, slope)
    vr['inputs_key'] = key
    _save_json(vr, f)
    return vr


def lidarrot_delta(cfg: A.RunConfig, seq: str, out: Path) -> Dict[str, Any]:
    key = _inputs_key(out, 'lidarrot', seq, pose_clock=cfg.vivid.pose_clock)
    f = out / 'lidarrot' / f'{seq}.delta.json'
    if f.exists():
        old = json.loads(f.read_text())
        if old.get('inputs_key') == key:
            return old
    lr = slam_delta_from_lidarrot(cfg, seq, out)
    lr['inputs_key'] = key
    _save_json(lr, f)
    return lr


def run_delta(cfg: A.RunConfig, seq: str, out: Path, fit_tag: str = '', slope: float = SLOPE) -> Dict[str, Any]:
    """Stage 2 of one session (for parallel runs): the camera-vs-SLAM delta with the fitted physical clock, and the
    LiDAR-only delta when its increments exist."""
    fit = json.loads((out / f'dt_fit{fit_tag}.json').read_text())
    ps = fit['per_seq'][seq]
    dt_at = ps['dt_first'] + 1e-3 * ps['deskew']['dR']['a_fixed_ms']
    a_phys = dt_at - slope * ps['t_mid']
    res = {}
    if (out / 'visrot' / f'{seq}.info.json').exists():
        v = visrot_delta(cfg, seq, out, a_phys, slope)
        res['visrot'] = dict(yaw=v['yaw_only']['value'], yaw_sigma=v['yaw_only']['boot_std'], full=v['full']['value'])
    if (out / 'lidarrot' / f'{seq}.info.json').exists():
        v = lidarrot_delta(cfg, seq, out)
        res['lidarrot'] = dict(yaw=v['yaw']['delta_ms'], full=v['full']['delta_ms'])
    return res


def run_clocks(cfg: A.RunConfig, out: Path, clocks_path: Path, fit_tag: str = '', slope: float = SLOPE,
               visrot: bool = True, lidarrot: bool = True) -> Dict[str, Any]:
    """Assemble clocks.json: per session the rigid and physical camera clocks (common slope, per-session offset at
    t_ref = mid-session), sigma (sample bootstrap) and n; DT_slam from the camera-vs-SLAM rotation (yaw-only,
    preferred) with sigma and method; the LiDAR-only delta and the SLAM-free camera-LiDAR check where measured."""
    fit = json.loads((out / f'dt_fit{fit_tag}.json').read_text())
    res: Dict[str, Any] = dict(
        format='lc2rerun.dt_diag.clocks.v1', created=time.strftime('%Y-%m-%d %H:%M:%S'),
        convention='camera_ts = lidar_ts + DT(t); DT(t) = dt_at_t_ref + slope (t - t_ref); t = LiDAR device clock',
        harness=('dt_source diag: image pairing, camera variants and T_w_rgb use camera_dt.rigid; pose_time diag: '
                 'T_w_rgb = SLAM(clock(t_img - DT_slam)), T_w_dep = SLAM(clock(t_lidar + DT_rigid - DT_slam)) = '
                 'SLAM(clock(t_lidar - e)), e = DT_slam - DT_rigid'),
        rotation_correction_deg=dict(zip(('yaw', 'pitch', 'roll'), fit['r_star'])),
        rotation_correction_note=('camera-frame correction of the rgblidar.yaml rotation used DURING estimation only; '
                                  'rendering and GT keep the dataset extrinsic (author topic)'),
        slope_ppm=1e6 * slope, first_frame_line=fit.get('first_frame_line'), global_content_lines=fit.get('global_line'),
        J=dict(deskew=fit['J']['deskew']['all'], rigid=fit['J']['rigid']['all'],
               gain_pct_deskew=fit['J']['deskew']['gain_pct'], gain_pct_rigid=fit['J']['rigid']['gain_pct']),
        sessions={})
    for s, ps in fit['per_seq'].items():
        row: Dict[str, Any] = dict(t_first=ps['t_first'], t_last=ps['t_last'], t_ref=ps['t_mid'],
                                   dt_first=ps['dt_first'], n_samples=ps['n'], span_s=ps['span_s'], camera_dt={})
        for m, name in (('rigid', 'rigid'), ('deskew', 'physical')):
            q, bt = ps[m]['dR'], ps[m]['boot']
            row['camera_dt'][name] = dict(
                t_ref=ps['t_mid'], dt_at_t_ref=ps['dt_first'] + 1e-3 * q['a_fixed_ms'], slope=slope,
                sigma_ms=bt['a_fixed_ms_std'], n=ps['n'], offset_vs_dt_first_ms=q['a_fixed_ms'],
                free_slope=dict(dt_at_t_ref=ps['dt_first'] + 1e-3 * q['a_ms'], slope_ppm=q['b_ppm'],
                                sigma_ms=bt['a_ms_std'], slope_ppm_p16_p50_p84=bt['b_ppm_p16_p50_p84']),
                constant=dict(dt=ps['dt_first'] + 1e-3 * q['a_const_ms'], sigma_ms=bt['a_const_ms_std'],
                              drift_error_max_ms=1e3 * slope * 0.5 * ps['span_s']),
                at_zero_rotation=dict(offset_vs_dt_first_ms=ps[m]['zero']['a_fixed_ms']),
                turn_groups_ms=ps[m]['turn_groups_fixed_slope'])
        rg, ph = row['camera_dt']['rigid'], row['camera_dt']['physical']
        row['phi_ms'] = 1e3 * (rg['dt_at_t_ref'] - ph['dt_at_t_ref'])
        a_phys, _ = clock_ab(ph)
        if visrot and (out / 'visrot' / f'{s}.info.json').exists():
            vr = visrot_delta(cfg, s, out, a_phys, slope)
            dl, sd = vr['yaw_only']['value'], vr['yaw_only']['boot_std']
            row['dt_slam'] = dict(t_ref=ps['t_mid'], dt_at_t_ref=ph['dt_at_t_ref'] + 1e-3 * dl, slope=slope,
                                  sigma_ms=sd, n=vr['yaw_only']['n_pairs'], method='camera_vs_slam_rotation_yaw',
                                  delta_ms=dl, e_ms=dl - row['phi_ms'],
                                  sigma_e_ms=float(np.hypot(sd, rg['sigma_ms'])),
                                  full=dict(delta_ms=vr['full']['value'], sigma_ms=vr['full']['boot_std'],
                                            n=vr['full']['n_pairs']),
                                  at_grid_edge=bool(vr['yaw_only']['at_grid_edge']),
                                  segments_delta_ms=[None if x is None else round(x['delta_ms'], 1)
                                                     for x in vr['yaw_segments_ms']])
        res['sessions'][s] = row
    _save_json(res, clocks_path)
    log('wrote', clocks_path)
    write_checks(cfg, out, clocks_path, lidarrot=lidarrot)
    return res


def write_checks(cfg: A.RunConfig, out: Path, clocks_path: Path, lidarrot: bool = True) -> Dict[str, Any]:
    """Independent checks next to clocks.json (clocks_checks.json; the harness never reads them): the LiDAR-only
    SLAM delta (ICP rotation increments) and the SLAM-free camera-LiDAR offset, against clocks.json."""
    clocks = json.loads(Path(clocks_path).read_text())
    res: Dict[str, Any] = dict(clocks=str(clocks_path), created=time.strftime('%Y-%m-%d %H:%M:%S'), sessions={})
    for s, row in clocks['sessions'].items():
        r: Dict[str, Any] = {}
        if lidarrot and (out / 'lidarrot' / f'{s}.info.json').exists():
            lr = lidarrot_delta(cfg, s, out)
            r['lidar_only_delta'] = dict(yaw_ms=lr['yaw']['delta_ms'], yaw_sigma_ms=lr['yaw']['boot_std_ms'],
                                         full_ms=lr['full']['delta_ms'], full_sigma_ms=lr['full']['boot_std_ms'],
                                         n=lr['n_pairs'])
            if 'dt_slam' in row:
                r['camera_minus_lidar_delta_ms'] = row['dt_slam']['delta_ms'] - lr['yaw']['delta_ms']
        cl = out / 'camlidar' / f'{s}.json'
        if cl.exists():
            c = json.loads(cl.read_text())
            ph, rg = row['camera_dt']['physical'], row['camera_dt']['rigid']
            t_dev = c['t_mean_cam_pairs'] - c['dt_first']          # camera stamps -> LiDAR device clock
            pred = clock_at(ph, t_dev)
            r['slam_free_check'] = dict(DT=c['DT'], sigma_ms=c['boot_std_ms'], t_dev=t_dev,
                                        physical_clock_at_t=pred, diff_ms=1e3 * (c['DT'] - pred),
                                        rigid_minus_DT_ms=1e3 * (clock_at(rg, t_dev) - c['DT']),
                                        n_cam_pairs=c['n_cam_pairs'], n_lidar_increments=c['n_lidar_increments'])
        res['sessions'][s] = r
    path = Path(clocks_path).with_name('clocks_checks.json')
    _save_json(res, path)
    log('wrote', path)
    return res


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Contract entry point and CLI
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def default_out(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.work) / 'gt_vivid_v3' / 'dt_diag'


def default_clocks(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.work) / 'gt_vivid_v3' / 'clocks.json'


def dt_diag(cfg: A.RunConfig, seq: str) -> Dict[str, Any]:
    """VIVID clocks of one session from sensor content (GT v3; see the module docstring). Runs the per-session
    stage-1 measurements that are missing (edge-alignment curves, camera rotation increments) under
    {work}/gt_vivid_v3/dt_diag, then the joint fit over every session with curves (shared rotation correction,
    per-session offsets, common 84.17 ppm slope) and the camera-vs-SLAM time check, and writes
    {work}/gt_vivid_v3/clocks.json. Returns the session's entry: camera_dt.rigid / camera_dt.physical {t_ref,
    dt_at_t_ref, slope, sigma_ms, n} and dt_slam {..., delta_ms, e_ms, method}. CPU; no GPS, no localisation."""
    if seq not in ALL_SEQS:
        raise A.ConfigError(f'dt-diag: {seq!r} is not a VIVID session of the recording day {ALL_SEQS}')
    out = default_out(cfg)
    if not (out / 'curves' / f'{seq}.info.json').exists():
        run_curves(cfg, seq, out)
    if not (out / 'visrot' / f'{seq}.info.json').exists():
        run_visrot_pairs(cfg, seq, out)
    run_fit(cfg, out)
    res = run_clocks(cfg, out, default_clocks(cfg), lidarrot=False)
    return dict(seq=seq, clocks_file=str(default_clocks(cfg)), **res['sessions'][seq])


def _cfg_from(args) -> A.RunConfig:
    """The run config (only roots and vivid.pose_clock are read here). --pose-clock overrides the clock the SLAM
    trajectory is read with; the protocol uses linear_fit (Q8), which the probe used too (campus: c0 = 0)."""
    import dataclasses
    from lc2rerun import config as CF
    cfg = CF.load_config(args.config) if args.config else A.RunConfig(run_id='dt_diag')
    if args.pose_clock:
        cfg = dataclasses.replace(cfg, vivid=dataclasses.replace(cfg.vivid, pose_clock=args.pose_clock))
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    from lc2rerun.cli import guard_problems
    probs = guard_problems()
    if probs:
        print('harness guard: ' + '; '.join(probs), file=sys.stderr)
        return A.EXIT_CONFIG
    ap = argparse.ArgumentParser(prog='python3 -m lc2rerun.tools.dt_diag')
    ap.add_argument('cmd', choices=['curves', 'fit', 'visrot', 'lidarrot', 'camlidar', 'delta', 'clocks', 'checks',
                                    'sweep', 'all'])
    ap.add_argument('--seq', action='append', help='session (repeatable; default every session of the day)')
    ap.add_argument('--config', nargs='*', default=None, help='config files (default: api defaults; the VIVID '
                    'clock fields used here are pose_clock and the roots)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--clocks', default=None)
    ap.add_argument('--bins', type=int, default=50)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--rot-from', default='all', choices=['all', 'train', 'zero'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--pose-clock', default='linear_fit', choices=['linear_fit', 'const_pose0_minus_range0'])
    a = ap.parse_args(argv)
    cfg = _cfg_from(a)
    out = Path(a.out) if a.out else default_out(cfg)
    seqs = a.seq or list(ALL_SEQS)
    if a.cmd == 'curves':
        for s in seqs:
            log(json.dumps(run_curves(cfg, s, out, bins=a.bins, part=a.part, nparts=a.nparts, limit=a.limit)))
    elif a.cmd == 'visrot':
        for s in seqs:
            log(json.dumps(run_visrot_pairs(cfg, s, out)))
    elif a.cmd == 'lidarrot':
        for s in seqs:
            log(json.dumps(run_lidarrot_pairs(cfg, s, out)))
    elif a.cmd == 'camlidar':
        for s in seqs:
            log(json.dumps({k: v for k, v in run_camlidar(cfg, s, out).items()}))
    elif a.cmd == 'delta':
        for s in seqs:
            log(s, json.dumps(run_delta(cfg, s, out, fit_tag=a.tag)))
    elif a.cmd == 'fit':
        run_fit(cfg, out, a.seq, rot_from=a.rot_from, tag=a.tag)
    elif a.cmd == 'clocks':
        run_clocks(cfg, out, Path(a.clocks) if a.clocks else default_clocks(cfg), fit_tag=a.tag)
    elif a.cmd == 'checks':
        write_checks(cfg, out, Path(a.clocks) if a.clocks else default_clocks(cfg))
    elif a.cmd == 'sweep':
        for s in seqs:
            log(json.dumps(run_sweep(cfg, s)))
    elif a.cmd == 'all':
        for s in seqs:
            print(json.dumps(dt_diag(cfg, s), default=str)[:2000])
    return A.EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
