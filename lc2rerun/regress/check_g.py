"""Gate G: GT tables against sources the harness did not build (spec 15.2; CPU, minutes, no matches).

  G-K1  KITTI: the rectified pose poses @ T_cam_pose @ inv(R_rect) equals data_poses/{seq}/cam0_to_world.txt within
        2e-3 m and 1e-3 deg on every row of every sequence. cam0_to_world.txt prints 6 decimals, so its rotation is
        orthonormalised (SVD) before the angle is taken (otherwise arccos rounding alone gives ~0.01-0.03 deg).
  G-K2  sensitivity: the unrectified pose differs from cam0_to_world by ~0.45 deg (median in [0.3, 0.6] deg).
  G-B1  Boreas: camera_poses(t_cam) vs lidar_poses(t_scan) @ inv(T_camera_lidar) on rows with |dt| <= 5 ms:
        median <= 0.05 m and <= 0.05 deg on the map drive and every query drive; the inverted calibration is far off.
  G-B2  Boreas: P_camera and T_camera_lidar identical on every drive used (adapter.validate()).
  G-V1  VIVID: with gt_time lidar and the constant clock, T_w_dep equals the pilot gtpose_{seq}.npy @ T_lidar_rgb bit
        for bit and the GT rows equal the pilot frame_idx (campus_val1, city_day2).
  G-V2  VIVID: c per sequence (|c| > 1e6 s only in city), a dt for every sequence used, the drift bound of the
        constant clock model (reported).
  G-N   row and query counts equal the documented counts (spec 8).
Every check is skipped (not failed) when its dataset is not in cfg.datasets; a check whose data is missing fails.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

from lc2rerun import api as A
from lc2rerun import geometry as G

KITTI_ROWS = {'0000': 2107, '0003': 202, '0007': 576, '0009': 2650, '0010': 606}
KITTI_QUERIES = {'0000': 422, '0003': 41, '0007': 116, '0009': 530, '0010': 122}
VIVID_ROWS = {'campus_val1': 877, 'campus_day2': 927, 'city_day1': 1830, 'city_day2': 2438, 'campus_day1': 892}
VIVID_GT_LIDAR = {'campus_val1': 865, 'campus_day2': 914, 'city_day2': 1728, 'campus_day1': 870, 'city_day1': 1518}
BOREAS_ROWS = {'map': 9984, 'winter': 566, 'spring': 429, 'summer': 448, 'fall': 397}
BOREAS_GT_ROWS = {'winter': 547, 'spring': 413, 'summer': 431, 'fall': 383}


def _orth(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, np.float64))
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def _check(cid: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    try:
        r = fn()
    except Exception as e:  # noqa: BLE001 - a failing check is reported, never raised
        import traceback
        return dict(id=cid, status='fail', error=repr(e), trace=traceback.format_exc(limit=4))
    r.setdefault('status', 'pass' if r.get('ok') else 'fail')
    r['id'] = cid
    return r


def kitti_checks(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import get_adapter
    ad = get_adapter('kitti360', cfg)
    out = []

    def k1(seq: str) -> Dict[str, Any]:
        gt = ad.gt_table(seq)
        T_rect = gt.legacy.get('T_w_rect', gt.T_w_rgb)
        c2w = ad.load_cam0_to_world(seq)
        fn = ad.frame_numbers(seq)
        dt, dr_raw, dr = [], [], []
        for i, f in enumerate(fn):
            if f not in c2w or not gt.has_rgb[i]:
                continue
            Tc = c2w[f]
            dt.append(float(np.linalg.norm(T_rect[i][:3, 3] - Tc[:3, 3])))
            dr_raw.append(G.rot_err_deg(T_rect[i][:3, :3], Tc[:3, :3]))
            dr.append(G.rot_err_deg(T_rect[i][:3, :3], _orth(Tc[:3, :3])))
        ok = bool(dt) and max(dt) <= 2e-3 and max(dr) <= 1e-3
        return dict(ok=ok, seq=seq, n=len(dt), max_m=max(dt) if dt else None, max_deg=max(dr) if dr else None,
                    max_deg_unorthonormalised=max(dr_raw) if dr_raw else None,
                    criterion='max |dt| <= 2e-3 m and max angle <= 1e-3 deg (cam0_to_world orthonormalised)')

    def k2(seq: str) -> Dict[str, Any]:
        gt = ad.gt_table(seq)
        U = gt.legacy.get('T_w_unrect')
        if U is None:
            return dict(status='skip', reason='no T_w_unrect legacy array')
        c2w = ad.load_cam0_to_world(seq)
        fn = ad.frame_numbers(seq)
        d = [G.rot_err_deg(U[i][:3, :3], _orth(c2w[f][:3, :3])) for i, f in enumerate(fn) if f in c2w and gt.has_rgb[i]]
        med = float(np.median(d))
        return dict(ok=0.3 < med < 0.6, seq=seq, n=len(d), median_deg=med,
                    criterion='unrectified vs cam0_to_world median in (0.3, 0.6) deg (R_rect sensitivity)')

    for seq in cfg.kitti360.seqs:
        out.append(_check(f'G-K1/{seq}', lambda s=seq: k1(s)))
    out.append(_check(f'G-K2/{cfg.kitti360.seqs[0]}', lambda: k2(cfg.kitti360.seqs[0])))

    def kn() -> Dict[str, Any]:
        rows = {s: len(ad.frame_table(s)) for s in cfg.kitti360.seqs}
        qs = {s: len(ad.queries(s).idx) for s in cfg.kitti360.seqs}
        bad = {s: (rows[s], KITTI_ROWS.get(s), qs[s], KITTI_QUERIES.get(s)) for s in cfg.kitti360.seqs
               if (s in KITTI_ROWS and rows[s] != KITTI_ROWS[s]) or (s in KITTI_QUERIES and qs[s] != KITTI_QUERIES[s]
                                                                     and cfg.kitti360.queries.rule == 'eval_block')}
        return dict(ok=not bad, rows=rows, queries=qs, mismatch=bad)

    out.append(_check('G-N/kitti360', kn))
    return out


def boreas_checks(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import get_adapter
    ad = get_adapter('boreas', cfg)
    out = []
    drives = [cfg.boreas.map] + list(cfg.boreas.queries.values())

    def b1(seq: str) -> Dict[str, Any]:
        r = ad.gt_consistency(seq, 5000)
        ok = r.get('n', 0) > 0 and r['median_m'] <= 0.05 and r['median_deg'] <= 0.05
        return dict(ok=ok, **r, criterion='median <= 0.05 m and <= 0.05 deg on rows with |dt| <= 5 ms')

    for d in drives:
        out.append(_check(f'G-B1/{d}', lambda s=d: b1(s)))

    def b1_inv() -> Dict[str, Any]:
        r = ad.gt_consistency(cfg.boreas.map, 5000, invert_calib=True)
        return dict(ok=r.get('n', 0) > 0 and r['median_m'] > 0.5 and r['median_deg'] > 90, **r,
                    criterion='sensitivity: the inverted calibration gives > 0.5 m and > 90 deg')

    out.append(_check('G-B1/inverted', b1_inv))

    def b2() -> Dict[str, Any]:
        probs = ad.validate()
        cal = [p for p in probs if 'calib' in p.lower() or 'P_camera' in p or 'T_camera_lidar' in p]
        return dict(ok=not cal, problems=probs, calibration_problems=cal)

    out.append(_check('G-B2', b2))

    def bn() -> Dict[str, Any]:
        rows = {'map': len(ad.frame_table(cfg.boreas.map))}
        gtr = {}
        for season, d in cfg.boreas.queries.items():
            ft = ad.frame_table(d)
            rows[season] = len(ft)
            gtr[season] = len(ft.gt_rows())
        bad = {k: (v, BOREAS_ROWS[k]) for k, v in rows.items() if k in BOREAS_ROWS and v != BOREAS_ROWS[k]}
        bad.update({f'{k}_gt': (v, BOREAS_GT_ROWS[k]) for k, v in gtr.items() if k in BOREAS_GT_ROWS and v != BOREAS_GT_ROWS[k]})
        db = len(ad.db(list(cfg.boreas.queries.values())[0], 'c2l').refs)
        return dict(ok=not bad, rows=rows, gt_rows=gtr, db_rows=db, mismatch=bad)

    out.append(_check('G-N/boreas', bn))
    return out


def vivid_checks(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import get_adapter
    from lc2rerun.datasets import vivid as V
    pilot = Path(cfg.roots.pilot)
    out = []
    # G-V1 under the pilot GT rules (gt_time lidar, constant clock), whatever the run's own switches are
    pc = dataclasses.replace(cfg, protocol='new', run_id=cfg.run_id + '_gv1',
                             vivid=dataclasses.replace(cfg.vivid, gt_time='lidar', pose_clock='const_pose0_minus_range0',
                                                       frame_pose='interp', dt_source='eval', pose_time='stamp',
                                                       db='within', alignment_file=None))
    pa = V.make_adapter(pc)

    def v1(seq: str) -> Dict[str, Any]:
        tab = json.load(open(pilot / f'frames_{seq}.json'))
        gt, ft = pa.gt_table(seq), pa.frame_table(seq)
        ref = np.load(pilot / f'gtpose_{seq}.npy') @ pa.calibration.T_lidar_rgb
        fi = tab['frame_idx']
        same_rows = ft.gt_rows() == fi
        exact = bool(np.array_equal(gt.T_w_dep[fi], ref))
        return dict(ok=same_rows and exact, seq=seq, rows_equal=same_rows, T_w_dep_bit_exact=exact, n=len(fi),
                    criterion='T_w_dep == pilot gtpose @ T_lidar_rgb bit for bit; GT rows == pilot frame_idx')

    for seq in ('campus_val1', 'city_day2'):
        out.append(_check(f'G-V1/{seq}', lambda s=seq: v1(s)))
    ad = get_adapter('vivid', cfg)

    def v2() -> Dict[str, Any]:
        seqs = list(dict.fromkeys(list(cfg.vivid.eval_seqs) + list(cfg.vivid.train_seq.values())))
        info, bad = {}, []
        for s in seqs:
            ci = ad.clock_info(s)
            di = ad.dt_info(s)
            c = float(ci.get('c', ci.get('c0', 0.0)))
            city = s.startswith('city')
            if cfg.vivid.pose_clock == 'const_pose0_minus_range0' and (abs(c) > 1e6) != city:
                bad.append(f'{s}: c = {c} ({"city expects |c| > 1e6" if city else "campus expects 0"})')
            drift = ci.get('drift') or {}
            info[s] = dict(c=c, kind=ci.get('kind'), dt=di['value'], dt_source=di['source'],
                           drift_ppm=drift.get('drift_ppm', ci.get('drift_ppm')),
                           const_model_max_err_ms=drift.get('const_err_max_ms', ci.get('const_err_max_ms')))
        return dict(ok=not bad, sequences=info, problems=bad)

    out.append(_check('G-V2', v2))

    def vn() -> Dict[str, Any]:
        seqs = list(dict.fromkeys(list(cfg.vivid.eval_seqs) + list(cfg.vivid.train_seq.values())))
        rows = {s: len(ad.frame_table(s)) for s in seqs}
        # pilot-rules counts only for the documented sequences (the pilot adapter's eval DT does not exist for
        # city_val1 / city_val2, which the pilot never used)
        lidar_gt = {s: int(pa.gt_table(s).has_dep.sum()) for s in seqs if s in VIVID_GT_LIDAR}
        summ = {s: ad.summary(s) for s in seqs}
        bad = {s: (rows[s], VIVID_ROWS[s]) for s in seqs if s in VIVID_ROWS and rows[s] != VIVID_ROWS[s]}
        bad.update({f'{s}_gt_lidar': (lidar_gt[s], VIVID_GT_LIDAR[s]) for s in seqs
                    if s in VIVID_GT_LIDAR and lidar_gt[s] != VIVID_GT_LIDAR[s]})
        return dict(ok=not bad, rows=rows, gt_rows_gt_time_lidar=lidar_gt,
                    gt_rows_this_config={s: summ[s]['eligible'] for s in seqs},
                    queries={s: summ[s].get('queries') for s in seqs}, mismatch=bad)

    out.append(_check('G-N/vivid', vn))
    return out


def run(cfg: A.RunConfig) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    for ds, fn in (('kitti360', kitti_checks), ('boreas', boreas_checks), ('vivid', vivid_checks)):
        if ds not in cfg.datasets:
            checks.append(dict(id=f'G/{ds}', status='skip', reason='dataset not in cfg.datasets'))
            continue
        try:
            checks += fn(cfg)
        except Exception as e:  # noqa: BLE001
            checks.append(dict(id=f'G/{ds}', status='fail', error=repr(e)))
    status = 'fail' if any(c['status'] == 'fail' for c in checks) else 'pass'
    return dict(status=status, checks=checks)


__all__ = ['run']
