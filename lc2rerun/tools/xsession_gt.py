"""Cross-session VIVID ground truth (GT v3, 2026-10-17): per query row and per database pass, without GPS.

Port of the 2026-10-17 probe (work/probes/xsession_gt/scripts: xs_common, build_cache, maps, selfcheck, global_sc,
refine_places, consensus, perquery, icp_tools, analyze, regate_strict). GPS is never read: only the stamp column
of range_timelists.txt is parsed, positions come from each session's own SLAM (poses/poses.txt).

Why per pass. No rigid session alignment exists (probe: campus places up to 6.6 m / 2.3 deg off the best rigid
fit, city up to 55 m / 4.2 deg), and every SLAM map disagrees with itself where it revisits a place (campus_day1 up
to 3.4 m / 2.4 deg, city_day1 up to 3.4 m / 6.7 deg). A query row therefore has one GT per database pass within
40 m: T_map_seq(row, pass) maps the query session's SLAM frame into the database SLAM frame locally, valid for the
database rows of that pass (a database row picks its pass by its LiDAR timestamp).

Time model (clocks.json of tools/dt_diag.py, decision of 2026-10-17). SLAM(clock(t)) = X(t + delta): a SLAM pose
labelled with the stamp of scan t is the vehicle at true time t + delta. Every cloud is therefore deskewed to the
time its SLAM pose represents ('slam' convention): a database keyframe cloud to its keyframe time + delta_db and
placed with the exact keyframe pose; a query scan to its stamp + delta_q, so the ICP result T_icp is the database-
frame pose of the frame whose query-SLAM pose is SLAM_q(clock_q(t_stamp)), and
    T_map_seq(row, pass) = T_icp @ inv(SLAM_q(clock_q(t_stamp))).
The adapter composes it with the query session's own GT (vivid.pose_time diag):
    T_w_dep_db = T_map_seq @ T_w_dep_q,  T_w_rgb_db = T_map_seq @ T_w_rgb_q.
The 'stamp' convention (delta = 0: clouds deskewed to the pcd stamp, as the probe) is kept for the regression
against the probe and for the before/after revisit check.

Pipeline (subcommands; every stage writes per-item outputs incrementally and skips what exists)
  cache      per-keyframe deskewed clouds (to the pcd stamp; r in (3, 80) m, voxel 0.2 m, float32 .npy, mmap)
  selfcheck  revisit consistency of one session's SLAM map (later keyframe vs the earlier pass), both conventions
  anchors    place anchors: Scan Context retrieval + local FPFH / mutual-NN / RANSAC (no prior on the frames)
  dense      per-pass refinement of the anchors and a dense per-pass prior profile (every 100 m campus / 150 m
             city), tracked outwards from the best anchor
  rows       per pool row: database keyframes within 40 m of the prior, split into passes (time gap > 10 s);
             per pass: point-to-plane ICP (Tukey, 2.0/1.0/0.5/0.25 m, strict convergence 1e-9 / 60 iterations per
             stage) from the per-pass prior, the basin test from +-(1 m, 2 deg), the quality metrics, the gate
  assemble   per-session GT file xsession_{query}_to_{db}.json + summary, and the combined file the adapter reads
The gate (GATE, written to {out}/gate.json and work/gt_vivid_v3/GT_VIVID_V3.md before any row is registered):
  G1 basin     ICP from the converged pose perturbed by +-(1 m, 2 deg) returns within 5 cm and 0.2 deg
  G2 overlap   fitness (share of query points with a map point within 0.5 m) >= 0.50
  G3 residual  point-to-plane RMSE of the 0.25 m inliers <= 0.10 m
  G4 geometry  predicted 1-sigma translation (sigma^2 H^-1, weakest direction) <= 0.02 m
  G5 prior     ICP correction relative to the per-pass prior (dense profile, same database pass) <= 2 m and 2 deg
  G6 continuity (amendment of 2026-10-18, after the first assembly and before any matching; GATE_G6) the row's
               alignment agrees with that of every adjacent pool row (r-1, r+1, <= 1 s apart) registered to the same
               database pass and passing G1-G5, evaluated at the row's position, within 0.30 m; at least one such
               neighbour. Computed at assembly (it needs the neighbours); the row files keep G1-G5.
  A (row, pass) passes when G1-G6 hold; a row passes when it has at least one pass and EVERY pass passes (strict).
  Why G6: on degenerate road stretches (a bridge, an elevated road) the database SLAM slides (consecutive keyframes
  disagree with scan-to-scan ICP by up to 2.9 m), its pass map is ghosted, and per-row registrations that pass
  G1-G5 jump by 1-8.6 m between rows 0.5 s apart while the query SLAM and scan-to-scan ICP agree to 0.1 m
  (work/gt_vivid_v3/continuity/, work/gt_vivid_v3/scripts/continuity_check.py).

Run from the rerun root (CPU, nice 19, OMP_NUM_THREADS=1 per worker):
  python3 -m lc2rerun.tools.xsession_gt cache --seq campus_day1
  python3 -m lc2rerun.tools.xsession_gt selfcheck --seq campus_day1 --n 20
  python3 -m lc2rerun.tools.xsession_gt anchors --query campus_val1 --db campus_day1
  python3 -m lc2rerun.tools.xsession_gt dense --query campus_val1 --db campus_day1
  python3 -m lc2rerun.tools.xsession_gt rows --query campus_val1 --db campus_day1 --config configs/protocol_20261017.yaml --part 0 --nparts 8
  python3 -m lc2rerun.tools.xsession_gt assemble --config configs/protocol_20261017.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

FORMAT = 'lc2rerun.xsession_gt.v3'
VOXEL_CACHE = 0.2
SCAN_R = (3.0, 80.0)
DESKEW_BINS = 50
R_MAP = 40.0
PASS_GAP_S = 10.0
MIN_PASS_KF = 3
SCHEDULE = (2.0, 1.0, 0.5, 0.25)
WIDE = (6.0, 3.0, 1.5, 0.75, 0.4, 0.25)
STRICT = dict(rel=1e-9, iters=60)
GATE = dict(cons_t_m=0.05, cons_r_deg=0.2, fitness_0p5=0.50, rmse_pl_0p25=0.10, sd_t_max_m=0.02,
            prior_t_m=2.0, prior_r_deg=2.0)
GATE_TEXT = {
    'G1': 'basin: ICP from the converged pose perturbed by +-(1 m, 2 deg) (random directions per row) returns within '
          '5 cm and 0.2 deg (max over the two runs and their mutual difference)',
    'G2': 'overlap: fitness (share of query points with a map point within 0.5 m) >= 0.50',
    'G3': 'residual: point-to-plane RMSE of the 0.25 m inliers <= 0.10 m',
    'G4': 'geometry: predicted 1-sigma translation (sigma^2 H^-1 of the point-to-plane residuals, weakest '
          'direction) <= 0.02 m',
    'G5': 'prior: ICP correction relative to the per-pass prior (dense profile of the same database pass, '
          'interpolated in query arc length) <= 2.0 m and 2.0 deg',
    'G6': 'continuity (amendment 2026-10-18, after the first assembly, before any matching): the alignment '
          'T_map_seq of the row agrees with that of every adjacent pool row (r-1, r+1; LiDAR stamps <= 1.0 s apart) '
          'registered to the same database pass and passing G1-G5, both evaluated at the row\'s query position '
          '(= the row\'s ICP position against the position predicted from the neighbour\'s ICP and the query SLAM '
          'relative motion), within 0.30 m; a (row, pass) without such a neighbour fails',
    'G7': 'database agreement (amendment 2026-10-18, before any matching): ICP of the query scan placed by the GT '
          'against the own scan of each of the 2 database rows of the pass nearest to the query (<= 15 m; LiDAR stamp '
          'in the pass window), placed by the database SLAM, started from the GT, moves the query sensor by <= 0.30 m '
          'and <= 1.0 deg (rows with fitness < 0.5 are not used; a pass with database rows within 15 m but none usable '
          'fails; a pass without any database row within 15 m is not applicable); the row needs at least one pass '
          'with a usable database row (\'v\' in the drop reasons when it has none)',
    'row': 'a row passes when it has at least one database pass within 40 m and every pass passes G1-G7 (strict)',
}
# G6 is kept apart from GATE: GATE (G1-G5) is the gate fixed on 2026-10-17 21:46 before any row was registered
# (gate.json); G6 was added on 2026-10-18 after the first assembly showed registrations that pass G1-G5 but jump by
# metres between adjacent rows (degenerate road stretches with a sliding database SLAM), before any matching.
GATE_G6 = dict(cont_t_m=0.30, cont_dt_s=1.0)
# G7 (same amendment): the GT must agree with the database rows it will be compared with. The pairwise ICP of the
# query scan (placed by the GT) against the k nearest database rows' own scans of the pass (placed by the database
# SLAM) starts from the GT; its correction at the query sensor must stay within corr_t_m / corr_r_deg.
GATE_G7 = dict(k=2, r_m=15.0, fitness=0.5, corr_t_m=0.30, corr_r_deg=1.0, iters=30, rel=1e-6)
ANCHOR_STEP = {'campus': 200.0, 'city': 300.0}
DENSE_STEP = {'campus': 100.0, 'city': 150.0}
HALF = 30.0
SC = dict(n_ring=20, n_sec=60, r_max=80.0, h_off=2.5)
VR = 0.75
REFINE_SCHED = (3.0, 1.5, 0.75, 0.4)
DENSE_FIT_OK = 0.8           # a dense place below this fitness is re-registered from the two nearest anchors too
PASS_PAD_S = 0.25             # a database row belongs to a pass whose keyframe time window, padded by this, holds it


def env_of(seq: str) -> str:
    return 'campus' if seq.startswith('campus') else 'city'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    os.replace(tmp, path)


def se3(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rot_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def dev(Ta: np.ndarray, Tb: np.ndarray) -> Tuple[float, float]:
    D = inv(Ta) @ Tb
    return float(np.linalg.norm(D[:3, 3])), rot_deg(D[:3, :3])


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Sessions, scans, caches
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

PCD_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('p0', 'u1', 4), ('intensity', '<f4'), ('t', '<u4'),
                      ('refl', '<u2'), ('ring', 'u1'), ('p1', 'u1'), ('noise', '<u2'), ('p2', 'u1', 2),
                      ('range', '<u4'), ('p3', 'u1', 12)])


def read_pcd_t(path) -> Tuple[np.ndarray, np.ndarray]:
    """xyz float64 and per-point time offset (s) of the points harness read_pcd keeps (finite, |x|+|y|+|z| > 0.1)."""
    with open(path, 'rb') as f:
        n_points = None
        while True:
            b = f.readline()
            if not b:
                raise OSError(f'{path}: no DATA line (empty or truncated pcd)')
            line = b.decode('ascii').strip()
            if line.startswith('FIELDS'):
                if line.split()[1:] != ['x', 'y', 'z', '_', 'intensity', 't', 'reflectivity', 'ring', '_', 'noise',
                                        '_', 'range', '_']:
                    raise OSError(f'{path}: unexpected fields {line}')
            if line.startswith('POINTS'):
                n_points = int(line.split()[1])
            if line.startswith('DATA'):
                if line.split()[1] != 'binary':
                    raise OSError(f'{path}: not binary')
                break
        raw = f.read(n_points * PCD_DTYPE.itemsize)
        if len(raw) != n_points * PCD_DTYPE.itemsize:
            raise OSError(f'{path}: truncated')
    a = np.frombuffer(raw, dtype=PCD_DTYPE, count=n_points)
    xyz = np.stack([a['x'], a['y'], a['z']], axis=1).astype(np.float64)
    ok = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0.1)
    return xyz[ok], a['t'][ok].astype(np.float64) * 1e-9


class Session:
    """One VIVID session: SLAM keyframes under the harness linear pose clock, pcd stamps, keyframe-to-scan
    association (keyframe stamp mapped to the LiDAR clock, nearest pcd within 20 ms)."""

    def __init__(self, seq: str, data_root):
        from lc2rerun.datasets import vivid as V
        from scipy.spatial.transform import Rotation as Rot
        self.V = V
        self.seq = seq
        d = Path(data_root) / seq
        self.range_ts = np.loadtxt(d / 'range_timelists.txt', usecols=(2,), dtype=np.float64, ndmin=1)
        self.P = V.load_pose_rows(d)
        self.clock_fit = V.fit_pose_clock(self.P[:, 0], self.range_ts)
        f = self.clock_fit
        self.clock = V.PoseClock('linear', f['c0'], f['alpha'], f['beta'], f['r0'])
        pcds = sorted((d / 'pcd').glob('*.pcd'), key=lambda p: float(p.stem))
        self.pcd_ts = np.array([float(p.stem) for p in pcds])
        self.pcd_paths = pcds
        self.kf_T = np.tile(np.eye(4), (len(self.P), 1, 1))
        self.kf_T[:, :3, :3] = Rot.from_quat(self.P[:, 4:8]).as_matrix()
        self.kf_T[:, :3, 3] = self.P[:, 1:4]
        c, a, b, r0 = self.clock.c, self.clock.alpha, self.clock.beta, self.clock.r0
        self.kf_lidar_t = (self.P[:, 0] - c - a + b * r0) / (1.0 + b)
        k = V.nearest_idx(self.pcd_ts, self.kf_lidar_t)
        res = (self.pcd_ts[k] - self.kf_lidar_t) * 1e3
        self.kf_scan = np.where(np.abs(res) < 20.0, k, -1)
        self.kf_scan_res_ms = res

    def pose_at(self, t_lidar: float, max_gap_s: float = 1.0) -> Optional[np.ndarray]:
        return self.V.interp_slam(self.P, self.clock(t_lidar), max_gap_s)

    def poses_free(self, t_lidar) -> np.ndarray:
        """Interpolated SLAM poses with no gap rule (clamped at the ends): relative motion inside ~0.3 s only."""
        from scipy.spatial.transform import Rotation as Rot
        tp = self.clock(np.asarray(t_lidar, dtype=np.float64))
        k = self.P[:, 0]
        j = np.clip(np.searchsorted(k, tp), 1, len(k) - 1)
        a = np.clip((tp - k[j - 1]) / (k[j] - k[j - 1]), 0.0, 1.0)
        q0 = Rot.from_quat(self.P[j - 1, 4:8])
        q1 = Rot.from_quat(self.P[j, 4:8])
        rel = (q0.inv() * q1).as_rotvec()
        R = (q0 * Rot.from_rotvec(rel * a[:, None])).as_matrix()
        t = (1 - a)[:, None] * self.P[j - 1, 1:4] + a[:, None] * self.P[j, 1:4]
        T = np.tile(np.eye(4), (len(tp), 1, 1))
        T[:, :3, :3] = R
        T[:, :3, 3] = t
        return T

    def rel_motion(self, t0: float, t1: float) -> np.ndarray:
        """Pose of the LiDAR frame at t1 in the frame at t0 (SLAM relative motion)."""
        T = self.poses_free(np.array([t0, t1]))
        return inv(T[0]) @ T[1]

    def scan_points(self, pcd_index: int, *, deskew: bool = True, ref_shift: float = 0.0,
                    r_min: float = SCAN_R[0], r_max: float = SCAN_R[1], nbins: int = DESKEW_BINS) -> np.ndarray:
        """Points of one scan in the LiDAR frame at (pcd stamp + ref_shift), deskewed with this session's SLAM
        relative motion in nbins time bins (probe xs_common.Session.scan_points for ref_shift = 0)."""
        xyz, toff = read_pcd_t(self.pcd_paths[pcd_index])
        r = np.linalg.norm(xyz, axis=1)
        m = (r > r_min) & (r < r_max)
        xyz, toff = xyz[m], toff[m]
        if not deskew or len(xyz) == 0:
            return xyz
        t0 = self.pcd_ts[pcd_index]
        edges = np.linspace(0.0, 0.1, nbins + 1)
        b = np.clip(np.digitize(toff, edges) - 1, 0, nbins - 1)
        tc = t0 + 0.5 * (edges[:-1] + edges[1:])
        T = self.poses_free(np.concatenate([[t0 + ref_shift], tc]))
        T0i = inv(T[0])
        out = np.empty_like(xyz)
        for g in range(nbins):
            sel = b == g
            if not sel.any():
                continue
            Tr = T0i @ T[g + 1]
            out[sel] = xyz[sel] @ Tr[:3, :3].T + Tr[:3, 3]
        return out

    def arc_length(self) -> np.ndarray:
        d = np.linalg.norm(np.diff(self.P[:, 1:4], axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(d)])


def o3d_cloud(pts, voxel: Optional[float] = None):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64)))
    if voxel:
        pc = pc.voxel_down_sample(voxel)
    return pc


def cache_dir(out: Path, seq: str) -> Path:
    return out / 'cache' / seq


_S_GLOBAL: Optional[Session] = None


def _cache_init(seq, data_root):
    global _S_GLOBAL
    _S_GLOBAL = Session(seq, data_root)


def _cache_one(k):
    S = _S_GLOBAL
    p = S.scan_points(int(S.kf_scan[k]), deskew=True)
    return k, np.asarray(o3d_cloud(p, VOXEL_CACHE).points, dtype=np.float32)


def build_cache(cfg: A.RunConfig, seq: str, out: Path, procs: int = 1) -> Dict[str, Any]:
    """Per-keyframe clouds deskewed to the pcd stamp (the 'slam' convention re-references them by a rigid
    transform at load time). Written as .npy files (memory-mapped by every worker)."""
    d = cache_dir(out, seq)
    if (d / 'done.json').exists():
        return json.loads((d / 'done.json').read_text())
    t0 = time.time()
    S = Session(seq, cfg.roots.vivid)
    ks = [int(k) for k in np.flatnonzero(S.kf_scan >= 0)]
    res: Dict[int, np.ndarray] = {}
    if procs > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(procs, initializer=_cache_init, initargs=(seq, cfg.roots.vivid)) as pool:
            for n, (k, q) in enumerate(pool.imap_unordered(_cache_one, ks, chunksize=8)):
                res[k] = q
                if n % 500 == 0:
                    log(seq, n, '/', len(ks), f'{time.time() - t0:.0f}s')
    else:
        _cache_init(seq, cfg.roots.vivid)
        for n, k in enumerate(ks):
            res[k] = _cache_one(k)[1]
            if n % 500 == 0:
                log(seq, n, '/', len(ks), f'{time.time() - t0:.0f}s')
    pts = [res[k] for k in ks]
    off = np.concatenate([[0], np.cumsum([len(p) for p in pts])]).astype(np.int64)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'pts.npy', np.concatenate(pts))
    np.save(d / 'off.npy', off)
    np.save(d / 'kf.npy', np.array(ks, np.int64))
    np.save(d / 'T.npy', S.kf_T[ks])
    np.save(d / 'kf_lidar_t.npy', S.kf_lidar_t[ks])
    np.save(d / 'pcd.npy', S.kf_scan[ks].astype(np.int64))
    info = dict(seq=seq, n_kf=len(ks), n_points=int(off[-1]), voxel=VOXEL_CACHE, scan_r=SCAN_R, deskew='pcd stamp',
                deskew_bins=DESKEW_BINS, clock=S.clock.id(), n_unmatched_kf=int((S.kf_scan < 0).sum()),
                kf_scan_res_ms_max=float(np.abs(S.kf_scan_res_ms[S.kf_scan >= 0]).max()), elapsed_s=time.time() - t0)
    save_json(info, d / 'done.json')
    log(seq, 'cache', info)
    return info


class KFMap:
    """Keyframe clouds of one session in its SLAM frame. convention 'stamp': clouds as cached (deskewed to the pcd
    stamp, placed with the keyframe pose, as the probe); 'slam': re-referenced to the keyframe's own time + delta
    (the time its SLAM pose represents, clocks.json) by the session's relative motion."""

    def __init__(self, seq: str, out: Path, S: Session, convention: str = 'slam', delta: float = 0.0):
        d = cache_dir(out, seq)
        if not (d / 'done.json').exists():
            raise FileNotFoundError(f'no keyframe cache for {seq} in {d} (run: xsession_gt cache --seq {seq})')
        self.seq = seq
        self.pts = np.load(d / 'pts.npy', mmap_mode='r')
        self.off = np.load(d / 'off.npy')
        self.kf = np.load(d / 'kf.npy')
        self.T = np.load(d / 'T.npy')
        self.lt = np.load(d / 'kf_lidar_t.npy')
        self.pcd = np.load(d / 'pcd.npy')
        self.pos = self.T[:, :3, 3]
        dd = np.linalg.norm(np.diff(self.pos, axis=0), axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(dd)])
        self.convention, self.delta = convention, float(delta)
        if convention == 'stamp':
            self.R = np.tile(np.eye(4), (len(self.kf), 1, 1))
        elif convention == 'slam':
            # cloud is in the frame at the pcd stamp t_s; its pose T is SLAM at the keyframe stamp, i.e. the vehicle
            # at kf_lidar_t + delta. Re-reference: p' = inv(D) p, D = pose of frame(kf_lidar_t + delta) in frame(t_s)
            ts = S.pcd_ts[self.pcd]
            t_ref = self.lt + self.delta
            T0 = S.poses_free(ts)
            T1 = S.poses_free(t_ref)
            self.R = np.stack([inv(inv(a) @ b) for a, b in zip(T0, T1)])
        else:
            raise ValueError(f'unknown convention {convention!r}')
        self.TR = self.T @ self.R

    def __len__(self):
        return len(self.kf)

    def cloud_local(self, i: int) -> np.ndarray:
        return transform(self.R[i], np.asarray(self.pts[self.off[i]:self.off[i + 1]], dtype=np.float64))

    def cloud_world(self, i: int) -> np.ndarray:
        return transform(self.TR[i], np.asarray(self.pts[self.off[i]:self.off[i + 1]], dtype=np.float64))

    def assemble(self, idx: Iterable[int], voxel: float, chunk: int = 150):
        idx = list(idx)
        parts: List[np.ndarray] = []
        for s in range(0, len(idx), chunk):
            P = np.concatenate([self.cloud_world(i) for i in idx[s:s + chunk]])
            parts.append(np.asarray(o3d_cloud(P, voxel).points))
        P = np.concatenate(parts) if parts else np.zeros((0, 3))
        return o3d_cloud(P, voxel)

    def within(self, centre: np.ndarray, radius: float) -> np.ndarray:
        return np.flatnonzero(np.linalg.norm(self.pos - np.asarray(centre)[None, :3], axis=1) <= radius)

    @staticmethod
    def passes(idx, kf_times, gap_s: float = PASS_GAP_S) -> List[np.ndarray]:
        idx = np.sort(np.asarray(idx))
        if len(idx) == 0:
            return []
        t = kf_times[idx]
        return np.split(idx, np.flatnonzero(np.diff(t) > gap_s) + 1)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# ICP and metrics (probe icp_tools.py)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

class Target:
    def __init__(self, pc, normal_radius: float = 0.8, max_nn: int = 30):
        import open3d as o3d
        from scipy.spatial import cKDTree
        self.pc = pc
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=max_nn))
        self.pts = np.asarray(pc.points)
        self.nrm = np.asarray(pc.normals)
        self.tree = cKDTree(self.pts)

    def __len__(self):
        return len(self.pts)


def icp(src, tgt: Target, T0: np.ndarray, schedule: Sequence[float] = SCHEDULE, iters: int = STRICT['iters'],
        rel: float = STRICT['rel']) -> np.ndarray:
    """Multi-scale point-to-plane ICP, Tukey k = d/2; per stage `iters` iterations or relative fitness/RMSE change
    < rel (the strict 1e-9 / 60 setting runs every stage to convergence along weak directions)."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    T = np.asarray(T0, dtype=np.float64).copy()
    for d in schedule:
        est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d / 2.0))
        T = reg.registration_icp(src, tgt.pc, d, T, est, reg.ICPConvergenceCriteria(rel, rel, iters)).transformation.copy()
    return T


def _vec6_to_T(x: np.ndarray) -> np.ndarray:
    """Open3D TransformVector6dToMatrix4d: R = Rz(x2) Ry(x1) Rx(x0), t = x[3:]."""
    a, b_, c = x[0], x[1], x[2]
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b_), np.sin(b_), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = x[3:]
    return T


def icp_np(src_pts: np.ndarray, tgt: Target, T0: np.ndarray, schedule: Sequence[float] = SCHEDULE,
           iters: int = STRICT['iters'], rel: float = STRICT['rel'], upd_t: float = 1e-6, upd_r: float = 1e-8
           ) -> np.ndarray:
    """The same point-to-plane ICP as icp() (Open3D registration_icp with TransformationEstimationPointToPlane and
    TukeyLoss(k = d / 2): nearest target point within d, residual r = (p - q).n, weight (1 - (r/k)^2)^2, Gauss-Newton
    step x = -(J'WJ)^-1 J'Wr with J = [p x n, n], update R = Rz Ry Rx; stop at |d fitness| < rel and |d rmse| < rel
    or `iters` iterations per stage), on ONE prebuilt KD-tree of the target (Open3D rebuilds it in every call), with
    one more stop: the update is below upd_t (m) and upd_r (rad), i.e. the pose no longer moves (2026-10-17: the
    strict 1e-9 criterion otherwise runs 60 iterations per stage at a fixed point; checked against icp() on the
    probe's strict pairs and on GT v3 rows, scripts/check_icp_np.py)."""
    T = np.asarray(T0, np.float64).copy()
    P = np.asarray(src_pts, np.float64)
    for d in schedule:
        k = d / 2.0

        def corr(T_):
            p = P @ T_[:3, :3].T + T_[:3, 3]
            dist, idx = tgt.tree.query(p, k=1, distance_upper_bound=d)
            m = np.isfinite(dist)
            fit = float(m.mean())
            rmse = float(np.sqrt(np.mean(dist[m] ** 2))) if m.any() else 0.0
            return p, dist, idx, m, fit, rmse

        p, dist, idx, m, fit, rmse = corr(T)
        for _ in range(iters):
            if not m.any():
                break
            sp = p[m]
            q = tgt.pts[idx[m]]
            n = tgt.nrm[idx[m]]
            r = np.einsum('ij,ij->i', sp - q, n)
            e = r / k
            w = np.where(np.abs(e) <= 1.0, (1.0 - e * e) ** 2, 0.0)
            J = np.hstack([np.cross(sp, n), n])
            Jw = J * w[:, None]
            JTJ = Jw.T @ J
            JTr = Jw.T @ r
            try:
                x = -np.linalg.solve(JTJ, JTr)
            except np.linalg.LinAlgError:
                break
            T = _vec6_to_T(x) @ T
            p, dist, idx, m, fit2, rmse2 = corr(T)
            done = abs(fit2 - fit) < rel and abs(rmse2 - rmse) < rel
            fit, rmse = fit2, rmse2
            if done or (np.linalg.norm(x[3:]) < upd_t and np.linalg.norm(x[:3]) < upd_r):
                break
    return T


def metrics(src_pts: np.ndarray, tgt: Target, T: np.ndarray, d: float = 0.25, d2: float = 0.5) -> Dict[str, float]:
    p = transform(T, src_pts)
    dist, idx = tgt.tree.query(p, k=1, distance_upper_bound=d2)
    out: Dict[str, float] = {}
    for name, thr in (('d1', d), ('d2', d2)):
        inl = dist <= thr
        q = tgt.pts[idx[inl]]
        n = tgt.nrm[idx[inl]]
        r_pl = np.sum((p[inl] - q) * n, axis=1)
        out[f'fitness_{thr:g}'] = float(inl.mean())
        out[f'rmse_pl_{thr:g}'] = float(np.sqrt(np.mean(r_pl ** 2))) if inl.any() else float('nan')
        out[f'rmse_pt_{thr:g}'] = float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else float('nan')
    inl = dist <= d
    c = T[:3, 3]
    q = tgt.pts[idx[inl]]
    n = tgt.nrm[idx[inl]]
    J = np.hstack([np.cross(p[inl] - c, n), n])
    H = J.T @ J
    sig = out[f'rmse_pl_{d:g}']
    try:
        C = sig ** 2 * np.linalg.inv(H)
        out['sd_t_max_m'] = float(np.sqrt(np.linalg.eigvalsh(C[3:, 3:]).max()))
        out['sd_r_max_deg'] = float(np.degrees(np.sqrt(np.linalg.eigvalsh(C[:3, :3]).max())))
    except np.linalg.LinAlgError:
        out['sd_t_max_m'] = out['sd_r_max_deg'] = float('inf')
    ev_t = np.linalg.eigvalsh(H[3:, 3:])
    out['n_inl'] = int(inl.sum())
    out['ht_eig_min_frac'] = float(ev_t.min() / max(inl.sum(), 1))
    out['ht_cond'] = float(ev_t.max() / max(ev_t.min(), 1e-12))
    return out


def random_dirs(rng) -> Tuple[np.ndarray, np.ndarray]:
    u = rng.normal(size=3)
    w = rng.normal(size=3)
    return u / np.linalg.norm(u), w / np.linalg.norm(w)


def perturb(T: np.ndarray, t_m: float, r_deg: float, u: np.ndarray, w: np.ndarray, sign: float = 1.0) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    D = np.eye(4)
    D[:3, :3] = Rot.from_rotvec(np.radians(sign * r_deg) * w).as_matrix()
    D[:3, 3] = sign * t_m * u
    return T @ D


def gate(p: Dict[str, Any]) -> Dict[str, bool]:
    g = dict(G1=p['cons_t_max_m'] <= GATE['cons_t_m'] and p['cons_r_max_deg'] <= GATE['cons_r_deg'],
             G2=p['fitness_0.5'] >= GATE['fitness_0p5'],
             G3=p['rmse_pl_0.25'] <= GATE['rmse_pl_0p25'],
             G4=p['sd_t_max_m'] <= GATE['sd_t_max_m'],
             G5=p['corr_vs_prior'][0] <= GATE['prior_t_m'] and p['corr_vs_prior'][1] <= GATE['prior_r_deg'])
    g['all'] = all(g.values())
    return g


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Time model per session (clocks.json)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def load_clocks(path) -> Dict[str, Any]:
    blob = json.loads(Path(path).read_text())
    if blob.get('format') != 'lc2rerun.dt_diag.clocks.v1':
        raise A.ConfigError(f'{path}: not a dt_diag clocks file (format {blob.get("format")!r})')
    return blob


def session_delta(clocks: Dict[str, Any], seq: str) -> float:
    """delta (s): the SLAM pose labelled with stamp t is the vehicle at t + delta (DT_slam - DT_phys)."""
    s = clocks['sessions'].get(seq)
    if not s or 'dt_slam' not in s:
        raise A.ConfigError(f'clocks file has no dt_slam for {seq}')
    return 1e-3 * float(s['dt_slam']['delta_ms'])


def conv_delta(convention: str, clocks: Optional[Dict[str, Any]], seq: str) -> float:
    if convention == 'stamp':
        return 0.0
    if clocks is None:
        raise A.ConfigError("convention 'slam' needs the clocks file")
    return session_delta(clocks, seq)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Revisit self-consistency (probe selfcheck.py), both conventions on the same samples
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def selfcheck_variants(clocks: Optional[Dict], seq: str, extra_ms: Sequence[float] = ()) -> Dict[str, Tuple[str, float]]:
    """{label: (convention, delta_s)}: 'stamp' (delta 0, the probe), 'slam' (dt-diag camera-vs-SLAM delta, the GT v3
    choice), 'slam_lidar' (the LiDAR-only delta, the independent check) and optional fixed deltas 'd<ms>'."""
    v: Dict[str, Tuple[str, float]] = {'stamp': ('stamp', 0.0)}
    if clocks is not None:
        v['slam'] = ('slam', session_delta(clocks, seq))
        chk = clocks.get('_checks') or {}
        lo = (chk.get('sessions') or {}).get(seq, {}).get('lidar_only_delta')
        if lo:
            v['slam_lidar'] = ('slam', 1e-3 * float(lo['yaw_ms']))
    for ms in extra_ms:
        v[f'd{ms:g}'] = ('slam', 1e-3 * float(ms))
    return v


def run_selfcheck(cfg: A.RunConfig, seq: str, out: Path, n_samples: int = 20, clocks: Optional[Dict] = None,
                  variants: Optional[Dict[str, Tuple[str, float]]] = None, radius: float = 15.0, min_dt: float = 60.0,
                  tag: str = '') -> Dict[str, Any]:
    """Where the session revisits a place (a keyframe within `radius` of one >= min_dt s earlier), register the later
    keyframe's cloud against the earlier pass's map (keyframes of that pass within 40 m) from its own SLAM pose;
    the ICP correction is the map's inconsistency between the passes. Same samples for every pose-time variant
    (selfcheck_variants): a SLAM pose-time error d puts each cloud v d along its own track, so opposite-direction
    passes disagree by ~2 v d; the variant with the right delta removes that part."""
    from scipy.spatial import cKDTree
    S = Session(seq, cfg.roots.vivid)
    variants = variants or selfcheck_variants(clocks, seq)
    conventions = list(variants)
    maps = {c: KFMap(seq, out, S, variants[c][0], variants[c][1]) for c in conventions}
    M0 = maps[conventions[0]]
    t = S.P[M0.kf, 0]
    tree = cKDTree(M0.pos)
    rev = np.array([i for i in range(len(M0)) if any(t[i] - t[j] > min_dt for j in tree.query_ball_point(M0.pos[i], radius))])
    path = out / 'selfcheck' / f'{seq}{tag}.json'
    res: Dict[str, Any] = dict(seq=seq, n_kf=len(M0), n_revisit=int(len(rev)), conventions=list(conventions),
                               deltas_ms={c: 1e3 * maps[c].delta for c in conventions}, samples=[],
                               method='later keyframe cloud vs earlier-pass map, ICP from its own SLAM pose '
                                      '(loose 1e-4/30 then strict 1e-9/60), cache clouds re-referenced per variant')
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get('conventions') == list(conventions) and prev.get('deltas_ms') == res['deltas_ms']:
            res = prev
    if len(rev) == 0:
        save_json(res, path)
        return res
    a = M0.arc[rev]
    pick = sorted({int(rev[np.argmin(np.abs(a - x))]) for x in np.linspace(a.min(), a.max(), n_samples)})
    done = {s['kf'] for s in res['samples']}
    for i in pick:
        if i in done:
            continue
        near = [j for j in M0.within(M0.pos[i], 40.0) if t[i] - t[j] > min_dt]
        passes = KFMap.passes(np.array(near), t, PASS_GAP_S)
        jn = min(near, key=lambda j: np.linalg.norm(M0.pos[j] - M0.pos[i]))
        ps = next(p for p in passes if jn in p)
        h = float(np.degrees(np.arccos(np.clip(np.dot(M0.T[i][:3, 0], M0.T[jn][:3, 0]), -1, 1))))
        # along-track unit vectors of the two passes (LiDAR +x is backward on this rig: use the SLAM motion)
        v_late = S.poses_free(np.array([M0.lt[i] - 0.1, M0.lt[i] + 0.1]))
        v_early = S.poses_free(np.array([M0.lt[jn] - 0.1, M0.lt[jn] + 0.1]))
        vl = (v_late[1][:3, 3] - v_late[0][:3, 3]) / 0.2
        ve = (v_early[1][:3, 3] - v_early[0][:3, 3]) / 0.2
        rec = dict(kf=int(i), arc_m=float(M0.arc[i]), t_s=float(t[i] - t[0]), earlier_pass_t_s=float(t[jn] - t[0]),
                   n_pass_kf=int(len(ps)), gap_to_nearest_m=float(np.linalg.norm(M0.pos[jn] - M0.pos[i])),
                   heading_diff_deg=h, v_late=vl.tolist(), v_early=ve.tolist(), by_convention={})
        for c in conventions:
            M = maps[c]
            tgt = Target(M.assemble(ps, 0.2))
            src_pts = np.asarray(o3d_cloud(M.cloud_local(i), 0.25).points)
            T = icp(o3d_cloud(src_pts), tgt, M.T[i], iters=30, rel=1e-4)
            Ts = icp(o3d_cloud(src_pts), tgt, T)                 # strict continuation
            dt_, dr_ = dev(M.T[i], Ts)
            m = metrics(src_pts, tgt, Ts)
            cv = Ts[:3, 3] - M.T[i][:3, 3]
            u = vl / max(np.linalg.norm(vl), 1e-6)
            rec['by_convention'][c] = dict(corr_t_m=dt_, corr_r_deg=dr_, corr_vec_m=cv.tolist(),
                                           corr_along_late_m=float(cv @ u), delta_ms=1e3 * variants[c][1],
                                           fitness_0p25=m['fitness_0.25'], fitness_0p5=m['fitness_0.5'],
                                           rmse_pl_0p25=m['rmse_pl_0.25'], loose_vs_strict=dev(T, Ts))
        res['samples'].append(rec)
        log(f'{seq} kf {i} t={rec["t_s"]:.0f}s vs {rec["earlier_pass_t_s"]:.0f}s hd {h:.0f}: ' + ', '.join(
            f'{c} {v["corr_t_m"]:.3f} m {v["corr_r_deg"]:.2f} deg fit {v["fitness_0p5"]:.3f}'
            for c, v in rec['by_convention'].items()))
        save_json(res, path)
    summ = {}
    for c in conventions:
        ok = [s for s in res['samples'] if s['by_convention'][c]['fitness_0p5'] >= 0.7]
        if not ok:
            continue
        ct = np.array([s['by_convention'][c]['corr_t_m'] for s in ok])
        cr = np.array([s['by_convention'][c]['corr_r_deg'] for s in ok])
        opp = np.array([s['heading_diff_deg'] > 90 for s in ok])
        summ[c] = dict(n=int(len(ok)), t_median_m=float(np.median(ct)), t_max_m=float(ct.max()),
                       r_median_deg=float(np.median(cr)), r_max_deg=float(cr.max()),
                       n_opposite=int(opp.sum()),
                       t_median_opposite_m=float(np.median(ct[opp])) if opp.any() else None,
                       t_median_same_m=float(np.median(ct[~opp])) if (~opp).any() else None,
                       t_max_same_m=float(ct[~opp].max()) if (~opp).any() else None)
    res['summary'] = summ
    save_json(res, path)
    return res


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Place anchors (probe global_sc.py) and the dense per-pass profile (probe refine_places.py)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def scan_context(p: np.ndarray) -> np.ndarray:
    r = np.hypot(p[:, 0], p[:, 1])
    th = np.arctan2(p[:, 1], p[:, 0])
    m = r < SC['r_max']
    ri = np.minimum((r[m] / SC['r_max'] * SC['n_ring']).astype(int), SC['n_ring'] - 1)
    si = np.minimum(((th[m] + np.pi) / (2 * np.pi) * SC['n_sec']).astype(int), SC['n_sec'] - 1)
    sc = np.zeros((SC['n_ring'], SC['n_sec']))
    np.maximum.at(sc, (ri, si), np.maximum(p[m, 2] + SC['h_off'], 0.0))
    return sc


def sc_distance(a: np.ndarray, B: np.ndarray):
    na = np.linalg.norm(a, axis=0)
    best = np.full(len(B), np.inf)
    arg = np.zeros(len(B), dtype=int)
    for s in range(SC['n_sec']):
        Bs = np.roll(B, s, axis=2)
        nb = np.linalg.norm(Bs, axis=1)
        den = na[None, :] * nb
        num = np.einsum('rs,nrs->ns', a, Bs)
        valid = den > 0
        cos = np.where(valid, num / np.where(valid, den, 1.0), 0.0)
        d = 1.0 - cos.sum(1) / np.maximum(valid.sum(1), 1)
        upd = d < best
        best[upd] = d[upd]
        arg[upd] = s
    return best, arg


def brute_nn(X, Y, chunk=2048):
    yy = (Y.astype(np.float64) ** 2).sum(1)
    out = np.empty(len(X), dtype=np.int64)
    Yt = Y.T.astype(np.float32)
    for s in range(0, len(X), chunk):
        d = yy[None, :] - 2.0 * (X[s:s + chunk].astype(np.float32) @ Yt)
        out[s:s + chunk] = np.argmin(d, axis=1)
    return out


def mutual_matches(sf, tf, n_src=2500, n_tgt=15000, seed=0):
    A_ = np.asarray(sf.data).T
    B_ = np.asarray(tf.data).T
    rng = np.random.default_rng(seed)
    ia = rng.choice(len(A_), size=min(n_src, len(A_)), replace=False)
    ib = rng.choice(len(B_), size=min(n_tgt, len(B_)), replace=False)
    s2t = brute_nn(A_[ia], B_[ib])
    t2s = brute_nn(B_[ib], A_[ia])
    keep = t2s[s2t] == np.arange(len(ia))
    return np.stack([ia[keep], ib[s2t[keep]]], 1).astype(np.int32)


def fpfh(pc, voxel):
    import open3d as o3d
    reg = o3d.pipelines.registration
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0 * voxel, max_nn=30))
    return reg.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=5.0 * voxel, max_nn=100))


def pair_dir(out: Path, q: str, db: str, convention: str) -> Path:
    return out / f'{q}_to_{db}' / convention


def run_anchors(cfg: A.RunConfig, q_seq: str, db_seq: str, out: Path, clocks: Optional[Dict], convention: str = 'slam',
                step: Optional[float] = None) -> Dict[str, Any]:
    """GPS-free place alignment: Scan Context of the query place's centre keyframe against every database keyframe
    (ring-key 40-NN, column-shift cosine distance, best 3 candidates >= 15 m apart), then per candidate FPFH (0.75 m)
    + mutual NN (2500 x 15000 random points) + RANSAC between the query submap (keyframes within +-30 m of arc) and
    the database submap (the candidate's pass within 60 m), a short point-to-plane ICP; the first candidate with
    fitness (1.0 m) >= 0.6 ends the search. No prior on the relative frame. One file per place."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    reg = o3d.pipelines.registration
    step = step or ANCHOR_STEP[env_of(q_seq)]
    DBs, Qs = Session(db_seq, cfg.roots.vivid), Session(q_seq, cfg.roots.vivid)
    DB = KFMap(db_seq, out, DBs, convention, conv_delta(convention, clocks, db_seq))
    Q = KFMap(q_seq, out, Qs, convention, conv_delta(convention, clocks, q_seq))
    db_t = DBs.P[DB.kf, 0]
    pdir = pair_dir(out, q_seq, db_seq, convention) / 'anchors'
    pdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    SC_db = np.stack([scan_context(DB.cloud_local(i)) for i in range(len(DB))])
    tree = cKDTree(SC_db.mean(2))
    log(f'{db_seq}: Scan Context of {len(DB)} keyframes {time.time() - t0:.0f}s')
    centres = np.arange(step / 2, Q.arc[-1], step)
    for ci, sc_ in enumerate(centres):
        f = pdir / f'place{ci:03d}.json'
        if f.exists():
            continue
        tp = time.time()
        sel = np.flatnonzero(np.abs(Q.arc - sc_) <= HALF)
        kc = sel[np.argmin(np.abs(Q.arc[sel] - sc_))]
        scq = scan_context(Q.cloud_local(kc))
        _, nn = tree.query(scq.mean(1), k=40)
        d, sh = sc_distance(scq, SC_db[nn])
        cands = []
        for o in np.argsort(d):
            j = int(nn[o])
            if all(np.linalg.norm(DB.pos[j] - DB.pos[c[0]]) >= 15.0 for c in cands):
                cands.append((j, float(d[o]), int(sh[o])))
            if len(cands) == 3:
                break
        src = Q.assemble(sel, VR)
        src_f = fpfh(src, VR)
        trials = []
        for j, dist, shift in cands:
            near = DB.within(DB.pos[j], 60.0)
            ps = next(p for p in KFMap.passes(near, db_t, PASS_GAP_S) if j in p)
            tgt = DB.assemble(ps, VR)
            tgt_f = fpfh(tgt, VR)
            corres = mutual_matches(src_f, tgt_f)
            r = reg.registration_ransac_based_on_correspondence(
                src, tgt, o3d.utility.Vector2iVector(corres), 1.5 * VR, reg.TransformationEstimationPointToPoint(False),
                3, [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(1.5 * VR)],
                reg.RANSACConvergenceCriteria(200_000, 0.999))
            T = r.transformation
            for dd in (2.0, 1.0):
                T = reg.registration_icp(src, tgt, dd, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=dd)),
                                         reg.ICPConvergenceCriteria(1e-7, 1e-7, 30)).transformation
            ev = reg.evaluate_registration(src, tgt, 1.0, T)
            trials.append(dict(db_kf=j, sc_dist=dist, sc_shift=shift, n_pass_kf=int(len(ps)), n_mutual=int(len(corres)),
                               ransac_fitness=float(r.fitness), T_icp=np.asarray(T).tolist(),
                               icp_fitness_1p0=float(ev.fitness), icp_rmse_1p0=float(ev.inlier_rmse)))
            if ev.fitness >= 0.6:
                break
        best = max(trials, key=lambda t_: t_['icp_fitness_1p0']) if trials else None
        rec = dict(i=ci, arc_m=float(sc_), kf_centre=int(kc), n_kf=int(len(sel)), centre_q=Q.pos[kc].tolist(),
                   trials=trials, t_place_s=time.time() - tp)
        if best is not None:
            rec.update(T_ransac=best['T_icp'], ransac_fitness=best['ransac_fitness'], sc_dist=best['sc_dist'],
                       coarse_fitness_1p0=best['icp_fitness_1p0'], db_kf=best['db_kf'])
        save_json(rec, f)
        log(f'{q_seq}->{db_seq} place {ci} arc {sc_:.0f}: ' + ', '.join(
            f'kf{t_["db_kf"]} sc {t_["sc_dist"]:.2f} R {t_["ransac_fitness"]:.2f} icp {t_["icp_fitness_1p0"]:.2f}'
            for t_ in trials) + f' | {rec["t_place_s"]:.0f}s')
    places = [json.loads((pdir / f'place{ci:03d}.json').read_text()) for ci in range(len(centres))]
    res = dict(db=db_seq, q=q_seq, convention=convention, step_m=step, half_m=HALF, voxel=VR, places=places)
    save_json(res, pair_dir(out, q_seq, db_seq, convention) / 'anchors.json')
    return res


SUCCESS = dict(ransac_fitness=0.50, icp_fitness=0.50, ransac_to_icp_m=5.0)


def anchor_success(p: Dict) -> bool:
    return ('T' in p and p['ransac_fitness'] >= SUCCESS['ransac_fitness'] and
            p['icp_fitness_0p4'] >= SUCCESS['icp_fitness'] and p['ransac_to_icp_m'] <= SUCCESS['ransac_to_icp_m'])


def _refine(Q: KFMap, DB: KFMap, db_t, sel, c_q, T0, radius=60.0, voxel=0.4):
    import open3d as o3d
    reg = o3d.pipelines.registration
    src = Q.assemble(sel, voxel)
    c_db = transform(T0, c_q[None])[0]
    near = DB.within(c_db, radius)
    res = []
    for ps in KFMap.passes(near, db_t, PASS_GAP_S):
        if len(ps) < 5:
            continue
        tgt = Target(DB.assemble(ps, voxel), normal_radius=3.0 * voxel)
        T = T0.copy()
        for d in REFINE_SCHED:
            est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d))
            T = reg.registration_icp(src, tgt.pc, d, T, est, reg.ICPConvergenceCriteria(1e-7, 1e-7, 40)).transformation
        ev = reg.evaluate_registration(src, tgt.pc, REFINE_SCHED[-1], T)
        step = [float(np.linalg.norm(transform(T, c_q[None])[0] - c_db)), rot_deg(T0[:3, :3].T @ T[:3, :3])]
        res.append(dict(T=np.asarray(T).tolist(), fitness_0p4=float(ev.fitness), rmse_0p4=float(ev.inlier_rmse),
                        n_kf=int(len(ps)), db_kf_range=[int(ps.min()), int(ps.max())], step_from_init=step))
    if not res:
        return None
    best = max(res, key=lambda r: (round(r['fitness_0p4'], 3), r['n_kf']))
    return dict(best=best, per_pass=res, n_passes=len(res))


def run_dense(cfg: A.RunConfig, q_seq: str, db_seq: str, out: Path, clocks: Optional[Dict], convention: str = 'slam',
              dense_m: Optional[float] = None) -> Dict[str, Any]:
    """Per-pass refinement of every anchor (against each time-contiguous database pass within 60 m, query submap and
    pass map at 0.4 m, Tukey point-to-plane 3.0 -> 0.4 m), then the dense per-pass profile every dense_m metres of
    query arc, each place initialised from the nearest refined place (tracking outwards from the best anchor) and
    refined against every pass within 60 m. One file per anchor / dense place."""
    dense_m = dense_m or DENSE_STEP[env_of(q_seq)]
    DBs, Qs = Session(db_seq, cfg.roots.vivid), Session(q_seq, cfg.roots.vivid)
    DB = KFMap(db_seq, out, DBs, convention, conv_delta(convention, clocks, db_seq))
    Q = KFMap(q_seq, out, Qs, convention, conv_delta(convention, clocks, q_seq))
    db_t = DBs.P[DB.kf, 0]
    pd = pair_dir(out, q_seq, db_seq, convention)
    G = json.loads((pd / 'anchors.json').read_text())
    (pd / 'refined').mkdir(parents=True, exist_ok=True)
    anchors = []
    for p in G['places']:
        f = pd / 'refined' / f'anchor{p["i"]:03d}.json'
        if f.exists():
            anchors.append(json.loads(f.read_text()))
            continue
        a = dict(i=p['i'], arc_m=p['arc_m'], centre_q=p['centre_q'], ransac_fitness=p.get('ransac_fitness', 0.0),
                 sc_dist=p.get('sc_dist'), coarse_fitness_1p0=p.get('coarse_fitness_1p0'))
        if 'T_ransac' in p:
            sel = np.flatnonzero(np.abs(Q.arc - p['arc_m']) <= HALF)
            r = _refine(Q, DB, db_t, sel, np.array(p['centre_q']), np.array(p['T_ransac']))
            if r is not None:
                a.update(T=r['best']['T'], icp_fitness_0p4=r['best']['fitness_0p4'], icp_rmse_0p4=r['best']['rmse_0p4'],
                         ransac_to_icp=r['best']['step_from_init'], ransac_to_icp_m=r['best']['step_from_init'][0],
                         n_passes=r['n_passes'], per_pass=r['per_pass'])
        save_json(a, f)
        anchors.append(a)
        log(f'anchor {p["i"]} arc {p["arc_m"]:.0f}: fit {a.get("icp_fitness_0p4", float("nan")):.3f} '
            f'step {a.get("ransac_to_icp_m", float("nan")):.2f} m passes {a.get("n_passes", 0)}')
    ok = [a for a in anchors if anchor_success(a)]
    if not ok:
        raise RuntimeError(f'{q_seq}->{db_seq}: no successful anchor')
    start = max(ok, key=lambda a: a['icp_fitness_0p4'])
    centres = np.arange(dense_m / 2, Q.arc[-1], dense_m)
    (pd / 'dense').mkdir(parents=True, exist_ok=True)
    done: Dict[int, Optional[Dict]] = {}
    for ci in range(len(centres)):
        f = pd / 'dense' / f'place{ci:03d}.json'
        if f.exists():
            r_ = json.loads(f.read_text()) or None
            # a place is kept when it is a clear registration; weaker ones are redone with the anchor fallback
            # (2026-10-17: pure tracking cascaded through a stretch of city where the alignment jumps)
            if r_ is not None and r_.get('attempts'):
                done[ci] = None if r_.get('empty') else r_            # processed under the current rule
            elif r_ is not None and r_.get('fitness_0p4', 0) >= DENSE_FIT_OK:
                done[ci] = r_
    anchor_s = np.array([a['arc_m'] for a in ok])
    for ci in np.argsort(np.abs(centres - start['arc_m'])):
        ci = int(ci)
        if ci in done:
            continue
        sc_ = centres[ci]
        sel = np.flatnonzero(np.abs(Q.arc - sc_) <= HALF)
        kc = sel[np.argmin(np.abs(Q.arc[sel] - sc_))]
        inits = []
        cand = [(abs(centres[k] - sc_), k) for k in done if done[k] is not None and done[k]['fitness_0p4'] >= 0.5]
        if cand:
            inits.append((f'dense:{min(cand)[1]}', np.array(done[min(cand)[1]]['T'])))
        else:
            inits.append((f'anchor:{start["i"]}', np.array(start['T'])))
        for j in np.argsort(np.abs(anchor_s - sc_))[:2]:          # fallbacks: the two nearest successful anchors
            inits.append((f'anchor:{ok[int(j)]["i"]}', np.array(ok[int(j)]['T'])))
        best, attempts = None, []
        for name, T0 in inits:
            if any(name == a_['init_from'] for a_ in attempts):
                continue
            r = _refine(Q, DB, db_t, sel, Q.pos[kc], T0)
            attempts.append(dict(init_from=name, fitness_0p4=None if r is None else r['best']['fitness_0p4']))
            if r is not None and (best is None or r['best']['fitness_0p4'] > best[1]['best']['fitness_0p4']):
                best = (name, r)
            if best is not None and best[1]['best']['fitness_0p4'] >= DENSE_FIT_OK:
                break
        rec = None
        if best is not None:
            init_from, r = best
            rec = dict(i=ci, arc_m=float(sc_), centre_q=Q.pos[kc].tolist(), init_from=init_from, T=r['best']['T'],
                       fitness_0p4=r['best']['fitness_0p4'], rmse_0p4=r['best']['rmse_0p4'],
                       step_from_init=r['best']['step_from_init'], n_passes=r['n_passes'], per_pass=r['per_pass'],
                       attempts=attempts)
        save_json(rec or dict(i=ci, arc_m=float(sc_), attempts=attempts, empty=True), pd / 'dense' / f'place{ci:03d}.json')
        done[ci] = rec
        if rec:
            log(f'dense {ci} arc {sc_:.0f} ({init_from}): fit {rec["fitness_0p4"]:.3f} step {rec["step_from_init"][0]:.2f} m '
                f'{rec["step_from_init"][1]:.2f} deg passes {rec["n_passes"]} attempts {len(attempts)}')
    res = dict(db=db_seq, q=q_seq, convention=convention, dense_m=dense_m, anchors=anchors,
               dense=[done[k] for k in sorted(done) if done[k] and 'T' in done[k]],
               dense_rule=f'tracking init, then the two nearest successful anchors while fitness < {DENSE_FIT_OK}')
    save_json(res, pd / 'places.json')
    return res


class Profile:
    """Alignment (query SLAM frame -> database SLAM frame) along query keyframe arc length.
    local(s): slerp/lerp between the two neighbouring dense places (best pass each, fitness >= 0.5), clamped at the
    ends (the probe's LocalAlign). prior(s, pass_kf_range): the SAME database pass's dense alignments (a dense
    place's per-pass entry whose database keyframe range overlaps the pass), interpolated between the nearest such
    places on either side within 200 m of arc, or the nearest one; None when no place within 200 m has that pass."""

    def __init__(self, places: Dict[str, Any]):
        dense = sorted([p for p in places['dense'] if p.get('fitness_0p4', 0) >= 0.5], key=lambda p: p['arc_m'])
        self.kind = 'dense'
        if not dense:
            dense = sorted([dict(p, fitness_0p4=p['icp_fitness_0p4']) for p in places['anchors'] if anchor_success(p)],
                           key=lambda p: p['arc_m'])
            self.kind = 'anchors'
        self.dense = dense
        self.s = np.array([p['arc_m'] for p in dense])
        self.A = [np.array(p['T']) for p in dense]

    @staticmethod
    def _interp(A0, A1, a):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        R = Slerp([0, 1], Rot.from_matrix([A0[:3, :3], A1[:3, :3]]))([a]).as_matrix()[0]
        return se3(R, (1 - a) * A0[:3, 3] + a * A1[:3, 3])

    def local(self, s: float) -> np.ndarray:
        if s <= self.s[0]:
            return self.A[0]
        if s >= self.s[-1]:
            return self.A[-1]
        j = int(np.searchsorted(self.s, s))
        return self._interp(self.A[j - 1], self.A[j], (s - self.s[j - 1]) / (self.s[j] - self.s[j - 1]))

    def prior(self, s: float, lo: int, hi: int, max_arc: float = 200.0):
        pts = []
        for p in self.dense:
            if abs(p['arc_m'] - s) > max_arc:
                continue
            for pp in p.get('per_pass', []):
                a, b = pp['db_kf_range']
                if pp['fitness_0p4'] >= 0.5 and a <= hi and b >= lo:
                    pts.append((p['arc_m'], np.array(pp['T']), p['i']))
                    break
        if not pts:
            return None, None
        left = [x for x in pts if x[0] <= s]
        right = [x for x in pts if x[0] > s]
        if left and right:
            l_, r_ = max(left, key=lambda x: x[0]), min(right, key=lambda x: x[0])
            a = (s - l_[0]) / (r_[0] - l_[0])
            return self._interp(l_[1], r_[1], a), dict(places=[l_[2], r_[2]], w=float(a), kind='interpolated')
        n_ = min(pts, key=lambda x: abs(x[0] - s))
        return n_[1], dict(places=[n_[2]], kind='nearest')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Per-row registration
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def gate_spec() -> Dict[str, Any]:
    return dict(format=FORMAT, gate=GATE, gate_g6=GATE_G6, gate_g7=GATE_G7, text=GATE_TEXT, r_map_m=R_MAP, pass_gap_s=PASS_GAP_S,
                min_pass_kf=MIN_PASS_KF, icp=dict(schedule=SCHEDULE, tukey_k='d/2', strict=STRICT,
                                                  retry_wide=dict(when='fitness_0.5 < 0.5', schedule=WIDE)),
                perturbation=dict(t_m=1.0, r_deg=2.0, dirs='random per row, numpy default_rng([seed, row])'),
                map=dict(voxel=0.2, normal_radius=0.8, max_nn=30), scan=dict(voxel=0.25, r=SCAN_R),
                fixed='2026-10-17, from the probe work/probes/xsession_gt (analyze.py), before any row of GT v3 was '
                      'registered and before any matching',
                amended=dict(G6='2026-10-18, after the first assembly and before any matching: registrations passing '
                                'G1-G5 jumped by 1-8.6 m between adjacent rows on degenerate road stretches where the '
                                'database SLAM slides (scan-to-scan evidence: work/gt_vivid_v3/continuity/). Threshold '
                                '0.30 m: above the largest campus row-to-row difference (0.20 m over ~4,400 pairs) and '
                                'just above the finest success radius (0.25 m)',
                             G7='2026-10-18, same amendment, before any matching: rows passing G1-G6 next to the sliding '
                                'database stretches still disagreed with the nearest database rows\' own scans by up to '
                                '2.5 m (pair_s2s_check.py on the frozen draws: 3 rows per city session above 0.3 m, none '
                                'in campus); thresholds 0.30 m as G6 and 1.0 deg (half the finest success level, 2 deg)'))


def continuity(recs: Dict[int, Dict[str, Any]]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """G6 for every (row, pass_i) whose registration passes G1-G5 (the gate stored in the row file).
    For each adjacent pool row (r - 1, r + 1) with a LiDAR stamp within GATE_G6['cont_dt_s'] and a G1-G5-passing
    registration to the same database pass (overlapping keyframe range): |A_r x_r - A_n x_r|, with A = T_map_seq and
    x_r the row's query-SLAM position: the row's ICP position against the position predicted for it from the
    neighbour's ICP and the query SLAM relative motion. G6 holds when there is at least one such neighbour and the
    largest difference is <= GATE_G6['cont_t_m']. Neighbours are judged on G1-G5 only (no recursion)."""
    out: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for r, rec in recs.items():
        if not rec.get('passes') or rec.get('T_q') is None:
            continue
        x = np.asarray(rec['T_q'], dtype=np.float64)[:3, 3]
        for p in rec['passes']:
            if not p['gate']['all']:
                continue
            A1 = np.asarray(p['T_map_seq'], dtype=np.float64)
            vals: List[float] = []
            nbs: List[int] = []
            for nb in (int(r) - 1, int(r) + 1):
                r2 = recs.get(nb)
                if r2 is None or not r2.get('passes') or abs(r2['t_lidar'] - rec['t_lidar']) > GATE_G6['cont_dt_s']:
                    continue
                p2 = next((y for y in r2['passes'] if y['gate']['all'] and y['kf_range'][0] <= p['kf_range'][1]
                           and y['kf_range'][1] >= p['kf_range'][0]), None)
                if p2 is None:
                    continue
                A2 = np.asarray(p2['T_map_seq'], dtype=np.float64)
                vals.append(float(np.linalg.norm((A1[:3, :3] @ x + A1[:3, 3]) - (A2[:3, :3] @ x + A2[:3, 3]))))
                nbs.append(nb)
            out[(int(r), int(p['pass_i']))] = dict(n_nb=len(vals), nbs=nbs, cont_t_m=max(vals) if vals else None,
                                                   G6=bool(vals) and max(vals) <= GATE_G6['cont_t_m'])
    return out


def pool_rows(cfg: A.RunConfig, q_seq: str) -> List[int]:
    """The invariant query pool of the query session under the run config (adapter frame rows), BEFORE the gate:
    the pool does not depend on the database, so it is taken with a within-session database (the GT being built
    is what the gate intersection reads later)."""
    import dataclasses
    from lc2rerun.datasets import vivid as V
    vc = dataclasses.replace(cfg.vivid, db='within', alignment_file=None, eval_seqs=[q_seq])
    ad = V.make_adapter(dataclasses.replace(cfg, vivid=vc))
    pool, meta = ad.invariant_pool(q_seq)
    if meta.get('pool') != 'invariant':
        raise RuntimeError(f'{q_seq}: unexpected pool {meta.get("pool")}')
    return pool


def _claim(f: Path, stale_s: float = 1800.0) -> bool:
    """Claim a row for this worker (an exclusive lock file next to its output); a lock older than stale_s (a dead
    worker) is taken over. Several workers with any partition can then share one pair without duplicate work."""
    lock = f.with_name(f.name + '.lock')
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime < stale_s:
                return False
            lock.unlink()
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, FileNotFoundError):
            return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def _release(f: Path) -> None:
    try:
        f.with_name(f.name + '.lock').unlink()
    except FileNotFoundError:
        pass


def run_rows(cfg: A.RunConfig, q_seq: str, db_seq: str, out: Path, clocks: Optional[Dict], rows: Sequence[int],
             convention: str = 'slam', part: int = 0, nparts: int = 1, seed: int = 0, adj_every: int = 10,
             limit: int = 0, reverse: bool = False) -> Dict[str, Any]:
    """Strict per-pass ICP of every pool row (harness frame row r = timelist entry r * subsample) of the query
    session against the database passes within 40 m. One JSON per row under {pair}/rows/ (resumable)."""
    t_start = time.time()
    sub = int(cfg.vivid.subsample)
    DBs, Qs = Session(db_seq, cfg.roots.vivid), Session(q_seq, cfg.roots.vivid)
    d_db, d_q = conv_delta(convention, clocks, db_seq), conv_delta(convention, clocks, q_seq)
    DB = KFMap(db_seq, out, DBs, convention, d_db)
    QK = KFMap(q_seq, out, Qs, convention, d_q)
    db_t = DBs.P[DB.kf, 0]
    q_kf_lt = QK.lt
    pd = pair_dir(out, q_seq, db_seq, convention)
    prof = Profile(json.loads((pd / 'places.json').read_text()))
    rdir = pd / 'rows'
    rdir.mkdir(parents=True, exist_ok=True)
    n_done = 0
    order = list(enumerate(rows))
    if reverse:
        order = order[::-1]
    for qi, row in order:
        if qi % nparts != part:
            continue
        f = rdir / f'row{int(row):05d}.json'
        if f.exists():
            continue
        if limit and n_done >= limit:
            break
        if not _claim(f):
            continue
        try:
            n_done += _one_row(cfg, f, row, sub, Qs, DB, QK, db_t, q_kf_lt, prof, d_q, seed, adj_every, q_seq)
        finally:
            _release(f)
    return dict(q=q_seq, db=db_seq, part=part, nparts=nparts, done=n_done, elapsed_s=time.time() - t_start)


def run_pairs(cfg: A.RunConfig, q_seq: str, db_seq: str, out: Path, clocks: Optional[Dict], rows: Sequence[int],
              convention: str = 'slam', part: int = 0, nparts: int = 1, reverse: bool = False) -> Dict[str, Any]:
    """G7 input (amendment 2026-10-18): for every registered pool row whose passes all pass G1-G5, and every pass,
    the GATE_G7['k'] database rows of that pass (harness rows of the database with depth GT; LiDAR stamp inside the
    pass window padded PASS_PAD_S) nearest to the row's GT position (<= GATE_G7['r_m']): ICP of the query scan placed
    by the GT (T_map_seq @ SLAM_q(stamp), deskewed to stamp + delta_q) against the database row's own scan (deskewed
    to stamp + delta_db, placed with SLAM_db(stamp)), started from the GT placement. One JSON per row under
    {pair}/pairs/ (resumable, lock-claimed)."""
    from lc2rerun.datasets import vivid as V
    t_start = time.time()
    Qs, Ds = Session(q_seq, cfg.roots.vivid), Session(db_seq, cfg.roots.vivid)
    d_q, d_db = conv_delta(convention, clocks, q_seq), conv_delta(convention, clocks, db_seq)
    ad = V.make_adapter(cfg)
    gm = ad.gt_table(db_seq)
    tl_m = np.asarray(gm.meta['t_lidar'], dtype=np.float64)
    db_rows = np.array([r for r in ad.eligible_rows(db_seq) if gm.has_dep[r]])
    k_db = V.nearest_idx(Ds.pcd_ts, tl_m[db_rows])
    keep = np.abs(Ds.pcd_ts[k_db] - tl_m[db_rows]) < 0.05
    db_rows, k_db = db_rows[keep], k_db[keep]
    T_db_l = [Ds.pose_at(float(Ds.pcd_ts[k])) for k in k_db]
    keep = np.array([t is not None for t in T_db_l])
    db_rows, k_db = db_rows[keep], k_db[keep]
    T_db = np.stack([t for t, k in zip(T_db_l, keep) if k])
    t_db = tl_m[db_rows]
    pd = pair_dir(out, q_seq, db_seq, convention)
    pdir = pd / 'pairs'
    pdir.mkdir(parents=True, exist_ok=True)
    cache: Dict[int, Target] = {}
    n_done = 0
    order = list(enumerate(rows))
    if reverse:
        order = order[::-1]
    for qi, row in order:
        if qi % nparts != part:
            continue
        f = pdir / f'row{int(row):05d}.json'
        fr = pd / 'rows' / f'row{int(row):05d}.json'
        if f.exists() or not fr.exists():
            continue
        if not _claim(f):
            continue
        try:
            rec = json.loads(fr.read_text())
            res: Dict[str, Any] = dict(row=int(row), passes=[])
            if rec.get('passes') and rec.get('row_pass'):
                kq = int(np.flatnonzero([p.name == rec['pcd'] for p in Qs.pcd_paths])[0])
                src_local = np.asarray(o3d_cloud(Qs.scan_points(kq, deskew=True, ref_shift=d_q), 0.25).points)
                T_q = np.asarray(rec['T_q'])
                for p in rec['passes']:
                    Tw = np.asarray(p['T_map_seq']) @ T_q
                    t0, t1 = p['db_lidar_t']
                    sel = np.flatnonzero((t_db >= t0 - PASS_PAD_S) & (t_db <= t1 + PASS_PAD_S))
                    d = np.linalg.norm(T_db[sel, :3, 3] - Tw[:3, 3], axis=1) if len(sel) else np.zeros(0)
                    o = sel[np.argsort(d)[:GATE_G7['k']]] if len(sel) else sel
                    src = o3d_cloud(transform(Tw, src_local))
                    src_pts = np.asarray(src.points)
                    checks = []
                    for j in o:
                        dist = float(np.linalg.norm(T_db[j, :3, 3] - Tw[:3, 3]))
                        if dist > GATE_G7['r_m']:
                            continue
                        if int(j) not in cache:
                            if len(cache) > 300:
                                cache.clear()
                            pts = Ds.scan_points(int(k_db[j]), deskew=True, ref_shift=d_db)
                            cache[int(j)] = Target(o3d_cloud(transform(T_db[j], pts), 0.2))
                        tgt = cache[int(j)]
                        T = icp(src, tgt, np.eye(4), iters=GATE_G7['iters'], rel=GATE_G7['rel'])
                        mt = metrics(src_pts, tgt, T)
                        checks.append(dict(db_row=int(db_rows[j]), dist_m=dist,
                                           corr_t_m=float(np.linalg.norm(T[:3, :3] @ Tw[:3, 3] + T[:3, 3] - Tw[:3, 3])),
                                           corr_r_deg=rot_deg(T[:3, :3]), fitness_0p5=mt['fitness_0.5'],
                                           sd_t_max_m=mt['sd_t_max_m']))
                    res['passes'].append(dict(pass_i=int(p['pass_i']), kf_range=p['kf_range'], checks=checks))
            save_json(res, f)
            n_done += 1
        finally:
            _release(f)
    return dict(q=q_seq, db=db_seq, part=part, nparts=nparts, done=n_done, elapsed_s=time.time() - t_start)


def pairs_gate(checks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """G7 of one (row, pass) from its pairwise checks (database rows of the pass within GATE_G7['r_m']).
    No database row of the pass within r_m: not applicable (G7 holds; the row-level rule below still asks for one
    verified database row on some pass). Otherwise at least one checked row with fitness >= GATE_G7['fitness'], and
    every such row within GATE_G7['corr_t_m'] (translation at the query sensor) and GATE_G7['corr_r_deg']."""
    if not checks:
        return dict(n_valid=0, n_checks=0, pair_t_m=None, pair_r_deg=None, G7=True, applicable=False)
    ok = [c for c in checks if c['fitness_0p5'] >= GATE_G7['fitness']]
    t = max((c['corr_t_m'] for c in ok), default=None)
    r = max((c['corr_r_deg'] for c in ok), default=None)
    return dict(n_valid=len(ok), n_checks=len(checks), pair_t_m=t, pair_r_deg=r, applicable=True,
                G7=bool(ok) and t <= GATE_G7['corr_t_m'] and r <= GATE_G7['corr_r_deg'])


def _one_row(cfg, f, row, sub, Qs, DB, QK, db_t, q_kf_lt, prof, d_q, seed, adj_every, q_seq) -> int:
    """Register one pool row against every database pass within 40 m; writes f; returns 1."""
    if True:
        tq0 = time.time()
        raw = int(row) * sub
        t_l = float(Qs.range_ts[raw])
        k_pcd = int(Qs.V.nearest_idx(Qs.pcd_ts, t_l)[0])
        rec: Dict[str, Any] = dict(row=int(row), raw_idx=raw, t_lidar=t_l, pcd=Qs.pcd_paths[k_pcd].name,
                                   scan_dt_s=float(Qs.pcd_ts[k_pcd] - t_l), passes=[])
        T_q = Qs.pose_at(float(Qs.pcd_ts[k_pcd]))
        if T_q is None or abs(Qs.pcd_ts[k_pcd] - t_l) > 0.5:
            rec['status'] = 'no query SLAM pose at the scan stamp'
            save_json(rec, f)
            return 1
        src_pts = np.asarray(o3d_cloud(Qs.scan_points(k_pcd, deskew=True, ref_shift=d_q), 0.25).points)
        src = o3d_cloud(src_pts)
        kq = int(np.argmin(np.abs(q_kf_lt - t_l)))
        s_arc = float(QK.arc[kq])
        A_l = prof.local(s_arc)
        init_l = A_l @ T_q
        near = DB.within(init_l[:3, 3], R_MAP)
        passes = [p for p in KFMap.passes(near, db_t, PASS_GAP_S) if len(p) >= MIN_PASS_KF]
        passes.sort(key=lambda p: float(np.min(np.linalg.norm(DB.pos[p] - init_l[None, :3, 3], axis=1))))
        rec.update(arc_m=s_arc, T_q=T_q.tolist(), n_src=int(len(src_pts)))
        rng = np.random.default_rng([seed, int(row)])
        u, w = random_dirs(rng)
        for pi_, ps in enumerate(passes):
            lo, hi = int(ps.min()), int(ps.max())
            Tp, p_info = prof.prior(s_arc, lo, hi)
            init_p = (Tp if Tp is not None else A_l) @ T_q
            pr: Dict[str, Any] = dict(pass_i=pi_, n_kf=int(len(ps)), cache_kf_range=[lo, hi],
                                      kf_range=[int(DB.kf[lo]), int(DB.kf[hi])],
                                      db_lidar_t=[float(DB.lt[lo]), float(DB.lt[hi])],
                                      min_dist_m=float(np.min(np.linalg.norm(DB.pos[ps] - init_l[None, :3, 3], axis=1))),
                                      prior=p_info if p_info is not None else 'local profile (no same-pass place)')
            tm0 = time.time()
            tgt = Target(DB.assemble(ps, 0.2))
            t_map = time.time() - tm0
            ti0 = time.time()
            T_l = icp(src, tgt, init_p)
            m0 = metrics(src_pts, tgt, T_l)
            if m0['fitness_0.5'] < 0.5:
                T_w = icp(src, tgt, init_p, WIDE)
                mw = metrics(src_pts, tgt, T_w)
                pr['retry_wide'] = dict(fitness_0p5_before=m0['fitness_0.5'], fitness_0p5_after=mw['fitness_0.5'])
                if mw['fitness_0.5'] > m0['fitness_0.5']:
                    T_l = T_w
            t_icp = time.time() - ti0
            tp0 = time.time()
            T_pp = icp(src, tgt, perturb(T_l, 1.0, 2.0, u, w, +1))
            T_pm = icp(src, tgt, perturb(T_l, 1.0, 2.0, u, w, -1))
            t_pert = time.time() - tp0
            m = metrics(src_pts, tgt, T_l)
            cons = [dev(T_l, T_pp), dev(T_l, T_pm), dev(T_pp, T_pm)]
            pr.update(n_tgt=len(tgt), T_icp=T_l.tolist(), T_map_seq=(T_l @ inv(T_q)).tolist(), **m,
                      corr_vs_local=dev(init_l, T_l), corr_vs_prior=dev(init_p, T_l),
                      cons_t_max_m=max(c[0] for c in cons), cons_r_max_deg=max(c[1] for c in cons),
                      t_map_s=t_map, t_icp_s=t_icp, t_pert_s=t_pert)
            pr['gate'] = gate(pr)
            # accuracy diagnostics on a subsample (primary pass): adjacent query keyframes registered independently
            if pi_ == 0 and adj_every and int(row) % adj_every == 0:
                ka = kq if kq + 1 < len(QK) else kq - 1
                if QK.kf[ka + 1] == QK.kf[ka] + 1 and abs(q_kf_lt[ka + 1] - q_kf_lt[ka]) < 0.6:
                    Ts = []
                    A_init = T_l @ inv(T_q)
                    for kk in (ka, ka + 1):
                        sp = np.asarray(o3d_cloud(QK.cloud_local(kk), 0.25).points)
                        Ts.append(icp(o3d_cloud(sp), tgt, A_init @ QK.T[kk]))
                    pr['adj'] = dict(kf=[int(QK.kf[ka]), int(QK.kf[ka + 1])],
                                     step_m=float(np.linalg.norm((inv(QK.T[ka]) @ QK.T[ka + 1])[:3, 3])),
                                     dev=dev(inv(QK.T[ka]) @ QK.T[ka + 1], inv(Ts[0]) @ Ts[1]),
                                     kf0_vs_row_alignment=dev(A_init @ QK.T[ka], Ts[0]))
            rec['passes'].append(pr)
        if len(rec['passes']) > 1:
            T_ps = [np.array(p['T_map_seq']) @ T_q for p in rec['passes']]
            rec['interpass'] = [dev(T_ps[0], T_ps[j]) for j in range(1, len(T_ps))]
        rec['status'] = 'ok' if rec['passes'] else 'no database pass within 40 m'
        rec['row_pass'] = bool(rec['passes']) and all(p['gate']['all'] for p in rec['passes'])
        rec['t_row_s'] = time.time() - tq0
        save_json(rec, f)
        log(f'{q_seq} row {row} arc {s_arc:.0f}: ' + '; '.join(
            f'p{p["pass_i"]} fit {p["fitness_0.5"]:.3f} rmse {p["rmse_pl_0.25"]:.3f} cons {p["cons_t_max_m"]:.3f} '
            f'prior {p["corr_vs_prior"][0]:.2f}/{p["corr_vs_prior"][1]:.2f} '
            + ('pass' if p['gate']['all'] else 'FAIL ' + ''.join(k[1] for k in ('G1', 'G2', 'G3', 'G4', 'G5')
                                                               if not p['gate'][k])) for p in rec['passes'])
            + f' | {rec["t_row_s"]:.0f}s')
        return 1


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Assembly
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _q(a, ps=(50, 90, 100)):
    a = np.asarray([x for x in a if x is not None], dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    return {f'p{p}': float(np.percentile(a, p)) for p in ps} | {'n': int(len(a))}


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble_pair(cfg: A.RunConfig, q_seq: str, db_seq: str, out: Path, rows: Sequence[int], convention: str,
                  clocks_path: Optional[Path]) -> Dict[str, Any]:
    pd = pair_dir(out, q_seq, db_seq, convention)
    recs = {}
    missing = []
    for r in rows:
        f = pd / 'rows' / f'row{int(r):05d}.json'
        if f.exists():
            recs[int(r)] = json.loads(f.read_text())
        else:
            missing.append(int(r))
    places = json.loads((pd / 'places.json').read_text())
    S = Session(q_seq, cfg.roots.vivid)
    arc_all = S.arc_length()
    # G6 (continuity) needs the neighbouring rows: computed here from the G1-G5 gate of the row files, which stay as
    # written; the assembled gate is G1-G6 and the assembled row_pass is the strict rule over G1-G6.
    cont = continuity(recs)
    # G7 (database agreement) from the pairwise checks of xsession_gt pairs ({pair}/pairs/row#####.json); a row whose
    # G1-G5 passes have no pairs file yet fails G7 (counted as missing in the summary)
    pchk: Dict[Tuple[int, int], Dict[str, Any]] = {}
    pairs_missing = 0
    for r, rec in recs.items():
        if not (rec.get('passes') and rec.get('row_pass')):
            continue
        f = pd / 'pairs' / f'row{int(r):05d}.json'
        if not f.exists():
            pairs_missing += 1
            continue
        for pp_ in json.loads(f.read_text())['passes']:
            pchk[(int(r), int(pp_['pass_i']))] = dict(pairs_gate(pp_['checks']), checks=pp_['checks'])

    def gate6(r: int, p: Dict[str, Any]) -> Dict[str, Any]:
        c = cont.get((int(r), int(p['pass_i'])))
        k7 = pchk.get((int(r), int(p['pass_i'])))
        g = {k: bool(p['gate'][k]) for k in ('G1', 'G2', 'G3', 'G4', 'G5')}
        g['G6'] = bool(c['G6']) if c is not None else None        # None: not evaluated (fails G1-G5)
        g['G7'] = bool(k7['G7']) if k7 is not None else None      # None: not evaluated (fails G1-G5 or no pairs file)
        g['all'] = bool(p['gate']['all']) and bool(g['G6']) and bool(g['G7'])
        return g

    G6 = {(r, p['pass_i']): gate6(r, p) for r, rec in recs.items() for p in rec['passes']}
    # G7 row-level part: at least one pass of the row has a verified database row (usable pairwise check)
    g7_verified = {r: any((pchk.get((r, p['pass_i'])) or {}).get('n_valid', 0) >= 1 for p in rec['passes'])
                   for r, rec in recs.items()}
    row_pass6 = {r: bool(rec['passes']) and all(G6[(r, p['pass_i'])]['all'] for p in rec['passes'])
                 and g7_verified[r] for r, rec in recs.items()}
    out_rows = {}
    for r, rec in sorted(recs.items()):
        out_rows[str(r)] = dict(
            t_lidar=rec['t_lidar'], status=rec['status'], row_pass=row_pass6[r],
            row_pass_g1_g5=rec.get('row_pass', False), g7_verified=g7_verified[r], arc_m=rec.get('arc_m'),
            passes=[dict(pass_i=p['pass_i'], pass_id=f'{db_seq}:kf{p["kf_range"][0]}-{p["kf_range"][1]}',
                         kf_range=p['kf_range'], db_lidar_t=p['db_lidar_t'], T_map_seq=p['T_map_seq'],
                         gate=G6[(r, p['pass_i'])], fitness_0p5=p['fitness_0.5'], rmse_pl_0p25=p['rmse_pl_0.25'],
                         sd_t_max_m=p['sd_t_max_m'], cons_t_m=p['cons_t_max_m'], cons_r_deg=p['cons_r_max_deg'],
                         corr_vs_prior=p['corr_vs_prior'], min_dist_m=p['min_dist_m'], n_kf=p['n_kf'],
                         cont_t_m=(cont.get((r, p['pass_i'])) or {}).get('cont_t_m'),
                         cont_nbs=(cont.get((r, p['pass_i'])) or {}).get('nbs'),
                         pair_applicable=(pchk.get((r, p['pass_i'])) or {}).get('applicable'),
                         pair_t_m=(pchk.get((r, p['pass_i'])) or {}).get('pair_t_m'),
                         pair_r_deg=(pchk.get((r, p['pass_i'])) or {}).get('pair_r_deg'),
                         pair_db_rows=[c['db_row'] for c in (pchk.get((r, p['pass_i'])) or {}).get('checks', [])])
                    for p in rec['passes']])
    P = [(r, p) for r, rec in recs.items() for p in rec['passes']]
    n = len(recs)
    passed = [r for r in recs if row_pass6[r]]
    failed = [r for r in recs if not row_pass6[r]]
    fails_by = {k: sum(1 for _, p in P if not p['gate'][k]) for k in ('G1', 'G2', 'G3', 'G4', 'G5')}
    fails_by['G6'] = sum(1 for r, p in P if G6[(r, p['pass_i'])]['G6'] is False)
    fails_by['G7'] = sum(1 for r, p in P if G6[(r, p['pass_i'])]['G7'] is False)
    # rows passing G1-G6 (G6 is evaluated only on G1-G5-passing passes, so G6 True implies G1-G5)
    rows_g16 = {r for r, rec in recs.items() if rec['passes'] and all(G6[(r, p['pass_i'])]['G6'] is True
                                                                       for p in rec['passes'])}
    g7_info = dict(evaluated=len(pchk), rows_without_pairs_file=pairs_missing,
                   not_applicable=sum(1 for c in pchk.values() if not c['applicable']),
                   applicable_without_usable_db_row=sum(1 for c in pchk.values() if c['applicable'] and not c['n_valid']),
                   rows_without_verified_db_row=sum(1 for r in rows_g16 if not g7_verified[r]),
                   failed=sum(1 for c in pchk.values() if not c['G7']),
                   rows_pass_g1_g6=len(rows_g16),
                   rows_dropped_by_g7=sum(1 for r in rows_g16 if not row_pass6[r]),
                   pair_t_m=_q([c['pair_t_m'] for c in pchk.values() if c['pair_t_m'] is not None], (50, 90, 95, 99, 100)),
                   pair_r_deg=_q([c['pair_r_deg'] for c in pchk.values() if c['pair_r_deg'] is not None], (50, 90, 95, 99, 100)),
                   pair_t_m_passed=_q([c['pair_t_m'] for c in pchk.values() if c['G7']], (50, 90, 95, 99, 100)))
    g6_vals = [c['cont_t_m'] for c in cont.values() if c['cont_t_m'] is not None]
    g6_info = dict(evaluated=len(cont), no_neighbour=sum(1 for c in cont.values() if not c['n_nb']),
                   one_neighbour=sum(1 for c in cont.values() if c['n_nb'] == 1),
                   failed=sum(1 for c in cont.values() if not c['G6']),
                   rows_pass_g1_g5=sum(1 for rec in recs.values() if rec.get('row_pass')),
                   rows_dropped_by_g6=sum(1 for r, rec in recs.items() if rec.get('row_pass') and
                                          not all(G6[(r, p['pass_i'])]['G6'] is True for p in rec['passes'])),
                   cont_t_m=_q(g6_vals, (50, 90, 95, 99, 100)),
                   cont_t_m_passed=_q([c['cont_t_m'] for c in cont.values() if c['G6']], (50, 90, 95, 99, 100)))
    prim = [G6[(r, p['pass_i'])] for r, rec in recs.items() for p in rec['passes'] if p['pass_i'] == 0]
    # spatial distribution of the dropped rows: query arc length (m) of each failing row, and runs of drops
    arcs = {r: recs[r].get('arc_m') for r in recs}
    fail_arcs = sorted(a for r, a in arcs.items() if r in failed and a is not None)
    clusters = []
    srt = sorted(recs)
    run: List[int] = []
    for r in srt:
        if r in failed:
            run.append(r)
        elif run:
            clusters.append(run)
            run = []
    if run:
        clusters.append(run)
    clusters = [dict(rows=[c[0], c[-1]], n=len(c), arc_m=[arcs.get(c[0]), arcs.get(c[-1])],
                     reasons=sorted({recs[x]['status'] if not recs[x]['passes'] else
                                     (''.join(k[1] for k in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7')
                                              if any(G6[(x, p['pass_i'])][k] is False for p in recs[x]['passes']))
                                      + ('' if g7_verified[x] else 'v')) or 'pass' for x in c})) for c in clusters]
    passed_pairs = [p for r, p in P if G6[(r, p['pass_i'])]['all']]
    adj = [p['adj'] for p in passed_pairs if 'adj' in p]
    summary = dict(
        q=q_seq, db=db_seq, convention=convention, n_rows=n, n_missing=len(missing), n_pairs=len(P),
        rows_pass=len(passed), rows_fail=len(failed), pass_rate_rows=f'{len(passed)}/{n}',
        rows_without_pass=sum(1 for rec in recs.values() if not rec['passes']),
        pass_rate_pairs=f'{len(passed_pairs)}/{len(P)}',
        pass_rate_primary=f'{sum(1 for g in prim if g["all"])}/{n}',
        fail_counts=fails_by, g6=g6_info, g7=g7_info,
        passes_per_row=_q([len(rec['passes']) for rec in recs.values()], (0, 50, 90, 100)),
        drop_clusters=clusters, n_drop_clusters=len(clusters), arc_total_m=float(arc_all[-1]),
        fail_arc_m=fail_arcs,
        metrics_passed=dict(fitness_0p5=_q([p['fitness_0.5'] for p in passed_pairs], (0, 10, 50)),
                            rmse_pl_0p25=_q([p['rmse_pl_0.25'] for p in passed_pairs]),
                            cons_t_m=_q([p['cons_t_max_m'] for p in passed_pairs]),
                            sd_t_max_m=_q([p['sd_t_max_m'] for p in passed_pairs]),
                            corr_vs_prior_m=_q([p['corr_vs_prior'][0] for p in passed_pairs]),
                            corr_vs_prior_deg=_q([p['corr_vs_prior'][1] for p in passed_pairs])),
        accuracy=dict(
            adj_rms_over_sqrt2_m=float(np.sqrt(np.mean([a['dev'][0] ** 2 for a in adj]) / 2)) if adj else None,
            adj_rms_over_sqrt2_deg=float(np.sqrt(np.mean([a['dev'][1] ** 2 for a in adj]) / 2)) if adj else None,
            n_adj=len(adj), adj_dev_m=_q([a['dev'][0] for a in adj]), adj_dev_deg=_q([a['dev'][1] for a in adj]),
            note='adjacent query keyframes registered independently against the same pass map: RMS/sqrt(2) bounds the '
                 'scan-dependent ICP error (inflated by the SLAM relative-pose error between the keyframes)'),
        interpass_m=_q([ip[0] for rec in recs.values() for ip in rec.get('interpass', [])]),
        interpass_deg=_q([ip[1] for rec in recs.values() for ip in rec.get('interpass', [])]),
        runtime_s=_q([rec.get('t_row_s') for rec in recs.values()]))
    blob = dict(format=FORMAT, kind='per_row_per_pass', query=q_seq, map=db_seq, convention=convention,
                clocks=dict(path=str(clocks_path) if clocks_path else None,
                            sha256=file_sha(clocks_path) if clocks_path else None,
                            delta_ms=dict(query=1e3 * conv_delta(convention, load_clocks(clocks_path) if clocks_path else None, q_seq),
                                          map=1e3 * conv_delta(convention, load_clocks(clocks_path) if clocks_path else None, db_seq))),
                gate=gate_spec(), pass_rule=dict(pad_s=PASS_PAD_S, rule='a database row belongs to the pass whose '
                                                 'db_lidar_t window (padded) holds its LiDAR stamp'),
                profile=dict(kind=Profile(places).kind, n_dense=len(places['dense']), n_anchors=len(places['anchors'])),
                rows=out_rows, summary=summary)
    path = out / f'xsession_{q_seq}_to_{db_seq}.json'
    save_json(blob, path)
    log(f'{q_seq}->{db_seq}: rows {summary["pass_rate_rows"]} pass, pairs {summary["pass_rate_pairs"]}, '
        f'fails {fails_by}, clusters {len(clusters)}; wrote {path}')
    return blob


def write_combined(out: Path, pairs: Sequence[Tuple[str, str]], combined: Path) -> Dict[str, Any]:
    """The single file vivid.alignment_file points to (shipped by the bundle as one file)."""
    sessions = {}
    for q, db in pairs:
        b = json.loads((out / f'xsession_{q}_to_{db}.json').read_text())
        sessions[q] = {k: v for k, v in b.items() if k != 'summary'}
        sessions[q]['summary'] = {k: v for k, v in b['summary'].items() if k not in ('fail_arc_m',)}
    blob = dict(format=FORMAT, kind='per_row_per_pass', created=time.strftime('%Y-%m-%d %H:%M:%S'),
                gate=gate_spec(), sessions=sessions)
    save_json(blob, combined)
    return blob


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def default_out(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.work) / 'gt_vivid_v3' / 'xsession'


def main(argv: Optional[Sequence[str]] = None) -> int:
    from lc2rerun.cli import guard_problems
    probs = guard_problems()
    if probs:
        print('harness guard: ' + '; '.join(probs), file=sys.stderr)
        return A.EXIT_CONFIG
    ap = argparse.ArgumentParser(prog='python3 -m lc2rerun.tools.xsession_gt')
    ap.add_argument('cmd', choices=['cache', 'selfcheck', 'anchors', 'dense', 'rows', 'pairs', 'assemble', 'gate'])
    ap.add_argument('--seq')
    ap.add_argument('--query')
    ap.add_argument('--db')
    ap.add_argument('--config', nargs='*', default=None)
    ap.add_argument('--clocks', default=None, help='clocks.json (default {work}/gt_vivid_v3/clocks.json)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--convention', default='slam', choices=['slam', 'stamp'])
    ap.add_argument('--procs', type=int, default=1)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--rows', default=None, help='json list of rows (default: the invariant pool of --query)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--combined', default=None)
    ap.add_argument('--deltas', default=None, help='selfcheck: extra fixed SLAM pose-time deltas (ms), comma list')
    ap.add_argument('--reverse', action='store_true', help='rows: walk the rows backwards (extra worker on a pair)')
    a = ap.parse_args(argv)
    from lc2rerun import config as CF
    # unchecked: the protocol config names the GT file this tool builds (it validates once the file exists)
    cfg = CF.load_config_unchecked(a.config) if a.config else A.RunConfig(run_id='xsession_gt')
    out = Path(a.out) if a.out else default_out(cfg)
    clocks_path = Path(a.clocks) if a.clocks else Path(cfg.roots.work) / 'gt_vivid_v3' / 'clocks.json'
    clocks = load_clocks(clocks_path) if clocks_path.exists() else None
    if clocks is not None and clocks_path.with_name('clocks_checks.json').exists():
        clocks['_checks'] = json.loads(clocks_path.with_name('clocks_checks.json').read_text())
    if a.cmd == 'cache':
        log(json.dumps(build_cache(cfg, a.seq, out, a.procs)))
    elif a.cmd == 'selfcheck':
        extra = [float(x) for x in a.deltas.split(',')] if a.deltas else []
        r = run_selfcheck(cfg, a.seq, out, a.n, clocks, selfcheck_variants(clocks, a.seq, extra), tag=a.tag)
        log(json.dumps(r.get('summary')))
    elif a.cmd == 'anchors':
        run_anchors(cfg, a.query, a.db, out, clocks, a.convention)
    elif a.cmd == 'dense':
        run_dense(cfg, a.query, a.db, out, clocks, a.convention)
    elif a.cmd == 'gate':
        save_json(gate_spec(), out / 'gate.json')
        log('wrote', out / 'gate.json')
    elif a.cmd == 'rows':
        if not (out / 'gate.json').exists():
            raise SystemExit('write the gate first (xsession_gt gate): it is fixed before any row is registered')
        rows = json.loads(Path(a.rows).read_text()) if a.rows else pool_rows(cfg, a.query)
        log(json.dumps(run_rows(cfg, a.query, a.db, out, clocks, rows, a.convention, a.part, a.nparts,
                                limit=a.limit, reverse=a.reverse)))
    elif a.cmd == 'pairs':
        rows = json.loads(Path(a.rows).read_text()) if a.rows else pool_rows(cfg, a.query)
        log(json.dumps(run_pairs(cfg, a.query, a.db, out, clocks, rows, a.convention, a.part, a.nparts,
                                 reverse=a.reverse)))
    elif a.cmd == 'assemble':
        pairs = [(a.query, a.db)] if a.query else None
        if pairs is None:
            raise SystemExit('assemble needs --query and --db (or use the run script)')
        rows = json.loads(Path(a.rows).read_text()) if a.rows else pool_rows(cfg, a.query)
        assemble_pair(cfg, a.query, a.db, out, rows, a.convention, clocks_path if clocks is not None else None)
    return A.EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
