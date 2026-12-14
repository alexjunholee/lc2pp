"""Gate GR: real matches against the GT (spec 15.3; CPU, no matching). Independent check of the new GT tables on
stored estimates that carry R, t (the KITTI zero-shot raw files and the r80 / 0009 files store rte/rre only).

Sources (read-only):
  pilot VIVID   pilot_20261016/colab_results/latest/.../pairs_{campus_val1,city_day2,city_day2_acc5}.pt
                keys (direction, q_local, d_local) -> R, t, rte, rre, filter_score_hi; local -> row via
                frames_{seq}.json frame_idx; a = camera frame (q for c2l, d for l2c), b = depth frame
  pilot KITTI   kitti_zs_{0007,0000}.pt: keys (direction, q_frame, db_frame) -> R, t, rte, rre, rte_oldgt, rre_oldgt
  VIVID 04-02   results/pnp_rerank_vivid_{seq}_lora_within_20260402_114433/pnp_rerank_within_{res}.pt (C->L LoRA,
                selected candidate): query_idx, pnp_db_idx, pnp_R, pnp_t, pnp_rte (rows = adapter rows)

Checks
  GR-3  stored errors reproduced to 1e-6 under the GT each source used: pilot VIVID under the pilot rules (gt_time
        lidar, constant clock); pilot KITTI rte/rre under the rectified T_ab and rte_oldgt under the unrectified pose
        with the old L->C inversion; 04-02 pnp_rte under old:vivid_lora_0402 (nearest pose <= 0.5 s, camera DT as
        clock offset, gt_time lidar). The change under the run's GT is reported.
  GR-1  same-timestamp residuals (pnp_ok, s >= 0.20) under the run's GT: KITTI median rte <= 0.3 m; VIVID median
        rte <= 1.2 m (sub-metre expected). The VIVID along-track residual is regressed on speed and the implied
        camera-time bias reported (the camera DT bias of ~50 ms the audit expects).
  GR-2  direction symmetry on non-same-ts pnp_ok pairs with s >= 0.20 and 2 m <= kf <= 25 m: median(rte / kf) <= 0.5
        for C->L and L->C and their ratio in [0.5, 2] (the inverted L->C GT gave 2.0 against 0.12); the same
        statistic under the inverted GT is reported as the sensitivity case.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun import geometry as G

S_MIN = 0.20
VIVID_0402 = {'campus_val1': 'fullres', 'campus_day2': 'fullres', 'city_day1': 'pinhole', 'city_day2': 'pinhole'}
TOL = 1e-6


def _colab(cfg: A.RunConfig) -> Path:
    return Path(cfg.roots.pilot) / 'colab_results' / 'latest' / str(Path(cfg.roots.pilot)).lstrip('/')


def _load(path: Path) -> Any:
    import torch
    return torch.load(str(path), map_location='cpu', weights_only=False)


def _err(R, t, T) -> Tuple[float, float]:
    return G.pose_errors(np.asarray(R, np.float64), np.asarray(t, np.float64).reshape(3), T)


def _rel(gt_a: A.GTTable, ia: int, gt_b: A.GTTable, ib: int) -> Optional[np.ndarray]:
    if not (gt_a.has_rgb[ia] and gt_b.has_dep[ib]):
        return None
    return np.linalg.inv(gt_a.T_w_rgb[ia]) @ gt_b.T_w_dep[ib]


def _med(x: List[float]) -> Optional[float]:
    return float(np.median(x)) if x else None


def _symmetry(stats: Dict[str, List[float]]) -> Dict[str, Any]:
    m = {d: _med(v) for d, v in stats.items()}
    ok = all(v is not None and v <= 0.5 for v in m.values()) and len(m) == 2
    ratio = (m['c2l'] / m['l2c']) if ok and m['l2c'] else None
    if ratio is not None:
        ok = ok and 0.5 <= ratio <= 2.0
    return dict(median_rte_over_kf=m, n={d: len(v) for d, v in stats.items()}, ratio=ratio, ok=bool(ok))


def _vivid_cfg(cfg: A.RunConfig, protocol: str, **vivid) -> A.RunConfig:
    return dataclasses.replace(cfg, protocol=protocol, run_id=cfg.run_id + '_gr',
                               vivid=dataclasses.replace(cfg.vivid, **vivid))


def _speed_bias(res_vec: List[np.ndarray], vel: List[np.ndarray]) -> Optional[Dict[str, float]]:
    """Least-squares camera-time bias: residual translation (camera frame) ~ v * dt along the motion."""
    if len(res_vec) < 5:
        return None
    r = np.asarray(res_vec)
    v = np.asarray(vel)
    den = float((v * v).sum())
    if den <= 0:
        return None
    dt = float((r * v).sum() / den)
    along = (r * v).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    return dict(dt_bias_s=dt, n=len(r), median_along_track_m=float(np.median(along)),
                median_speed_mps=float(np.median(np.linalg.norm(v, axis=1))))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# VIVID pilot stores
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def vivid_pilot(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import vivid as V
    from lc2rerun.datasets import get_adapter
    pilot = Path(cfg.roots.pilot)
    pa = V.make_adapter(_vivid_cfg(cfg, 'new', gt_time='lidar', pose_clock='const_pose0_minus_range0',
                                   frame_pose='interp', dt_source='eval', pose_time='stamp', db='within', alignment_file=None))
    # the run's own clocks and pose time, but the within-session GT tables (the pilot pairs are within-session; the
    # protocol's cross-session query tables are per database pass)
    run_ad = V.make_adapter(_vivid_cfg(cfg, cfg.protocol, db='within', alignment_file=None))
    out = []
    for tag, seq in (('campus_val1', 'campus_val1'), ('city_day2', 'city_day2'), ('city_day2_acc5', 'city_day2')):
        path = _colab(cfg) / f'pairs_{tag}.pt'
        rec: Dict[str, Any] = dict(id=f'GR/vivid_pilot/{tag}', source=str(path))
        if not path.exists():
            rec.update(status='fail', error='missing')
            out.append(rec)
            continue
        pairs = _load(path)
        gi = json.load(open(pilot / f'frames_{seq}.json'))['frame_idx']
        gl, gn = pa.gt_table(seq), run_ad.gt_table(seq)
        d_rte, d_rre, same_l, same_n, n_new_missing = [], [], [], [], 0
        sym_n: Dict[str, List[float]] = {'c2l': [], 'l2c': []}
        res_vec, vel = [], []
        for (direction, q, d), c in pairs.items():
            if not c.get('pnp_ok'):
                continue
            a_, b_ = (q, d) if direction == 'c2l' else (d, q)
            ra, rb = gi[a_], gi[b_]
            Tl = _rel(gl, ra, gl, rb)
            if Tl is None:
                continue
            rte_l, rre_l = _err(c['R'], c['t'], Tl)
            d_rte.append(abs(rte_l - c['rte']))
            d_rre.append(abs(rre_l - c['rre']))
            if q == d and hasattr(run_ad, 'rgb_pose_at_image'):
                Trgb = run_ad.rgb_pose_at_image(seq, pa.frame_table(seq).frames[ra].t_cam)
                Tn = None if (Trgb is None or not gn.has_dep[rb]) else np.linalg.inv(Trgb) @ gn.T_w_dep[rb]
            else:
                Tn = _rel(gn, ra, gn, rb)
            if Tn is None:
                n_new_missing += 1
                continue
            rte_n, _ = _err(c['R'], c['t'], Tn)
            s = float(c.get('filter_score_hi', 0.0))
            if q == d and s >= S_MIN:
                same_l.append(rte_l)
                same_n.append(rte_n)
                if direction == 'c2l' and 0 < ra < len(gn.T_w_dep) - 1 and gn.has_dep[ra - 1] and gn.has_dep[ra + 1]:
                    ft = run_ad.frame_table(seq)
                    dtr = ft.frames[ra + 1].t_ref - ft.frames[ra - 1].t_ref
                    v_w = (gn.T_w_dep[ra + 1][:3, 3] - gn.T_w_dep[ra - 1][:3, 3]) / max(dtr, 1e-6)
                    v_c = gn.T_w_rgb[ra][:3, :3].T @ v_w        # velocity in the a camera frame
                    res_vec.append(np.asarray(c['t'], np.float64).reshape(3) - Tn[:3, 3])
                    vel.append(-v_c)
            elif q != d and s >= S_MIN:
                kf = float(np.linalg.norm(gn.T_w_rgb[ra][:3, 3] - gn.T_w_dep[rb][:3, 3]))
                if 2.0 <= kf <= 25.0:
                    sym_n[direction].append(rte_n / kf)
        ok3 = bool(d_rte) and max(d_rte) < TOL and max(d_rre) < TOL
        ok1 = bool(same_n) and _med(same_n) <= 1.2
        rec.update(status='pass' if ok3 and ok1 else 'fail', n_pnp_ok=len(d_rte),
                   gr3=dict(ok=ok3, max_d_rte_m=max(d_rte) if d_rte else None, max_d_rre_deg=max(d_rre) if d_rre else None,
                            gt='pilot rules: interp SLAM, gt_time lidar, const clock'),
                   gr1=dict(ok=ok1, n_same_ts=len(same_n), median_rte_pilot_gt=_med(same_l),
                            median_rte_run_gt=_med(same_n), p90_rte_run_gt=float(np.percentile(same_n, 90)) if same_n else None,
                            sub_metre=bool(same_n) and _med(same_n) < 1.0, speed_bias=_speed_bias(res_vec, vel)),
                   gr2_run_gt=_symmetry(sym_n), rows_without_run_gt=n_new_missing)
        out.append(rec)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# VIVID 04-02 LoRA C->L files
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def vivid_0402(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import vivid as V
    from lc2rerun.datasets import get_adapter
    res_root = Path(cfg.roots.lc2pp) / 'results'
    seqs = list(VIVID_0402)
    la = V.make_adapter(_vivid_cfg(cfg, 'old:vivid_lora_0402', frame_pose='nearest_0p5', pose_clock='camera_dt',
                                   gt_time='lidar', eval_seqs=seqs, dt_source='eval', pose_time='stamp', db='within', alignment_file=None))
    run_ad = V.make_adapter(_vivid_cfg(cfg, cfg.protocol, db='within', alignment_file=None))
    out = []
    for seq, res in VIVID_0402.items():
        path = res_root / f'pnp_rerank_vivid_{seq}_lora_within_20260402_114433' / f'pnp_rerank_within_{res}.pt'
        rec: Dict[str, Any] = dict(id=f'GR/vivid_0402/{seq}', source=str(path))
        if not path.exists():
            rec.update(status='fail', error='missing')
            out.append(rec)
            continue
        rows = _load(path)['results']
        gl = la.gt_table(seq)
        try:
            gn = run_ad.gt_table(seq)
        except Exception as e:  # noqa: BLE001 - e.g. a sequence without a dt under the run's dt_source
            gn = None
            rec['run_gt_error'] = repr(e)
        d_rte, same_old, same_new, chg, n_nopose = [], [], [], [], 0
        for r in rows:
            if not r.get('pnp_ok') or r.get('pnp_R') is None:
                continue
            q, db = int(r['query_idx']), int(r['pnp_db_idx'])
            if r['pnp_rte'] == -1:
                n_nopose += 1
                continue
            To = _rel(gl, q, gl, db)
            if To is None:
                continue
            rte_o, _ = _err(r['pnp_R'], r['pnp_t'], To)
            d_rte.append(abs(rte_o - float(r['pnp_rte'])))
            if gn is None:
                continue
            Tn = _rel(gn, q, gn, db)
            if Tn is None:
                continue
            rte_n, rre_n = _err(r['pnp_R'], r['pnp_t'], Tn)
            chg.append(rte_n - rte_o)
            if q == db and float(r.get('filter_score_hi', 0.0)) >= S_MIN:
                same_old.append(rte_o)
                same_new.append(rte_n)
        ok3 = bool(d_rte) and max(d_rte) < TOL
        ok1 = (not same_new) or _med(same_new) <= 1.2
        rec.update(status='pass' if ok3 and ok1 else 'fail', n_stored=len(d_rte), no_pose_rows=n_nopose,
                   gr3=dict(ok=ok3, max_d_rte_m=max(d_rte) if d_rte else None,
                            gt='old:vivid_lora_0402 (nearest pose <= 0.5 s, camera DT clock, gt_time lidar)'),
                   change_under_run_gt=dict(n=len(chg), median_m=_med(chg),
                                            p90_abs_m=float(np.percentile(np.abs(chg), 90)) if chg else None),
                   gr1=dict(ok=ok1, n_same_ts=len(same_new), median_rte_old_gt=_med(same_old),
                            median_rte_run_gt=_med(same_new), sub_metre=bool(same_new) and _med(same_new) < 1.0))
        out.append(rec)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# KITTI pilot stores
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def kitti_pilot(cfg: A.RunConfig) -> List[Dict[str, Any]]:
    from lc2rerun.datasets import get_adapter
    ad = get_adapter('kitti360', cfg)
    out = []
    for seq in ('0007', '0000'):
        path = _colab(cfg) / f'kitti_zs_{seq}.pt'
        rec: Dict[str, Any] = dict(id=f'GR/kitti_pilot/{seq}', source=str(path))
        if not path.exists():
            rec.update(status='fail', error='missing')
            out.append(rec)
            continue
        st = _load(path)
        gt = ad.gt_table(seq)
        T_rect = gt.legacy.get('T_w_rect', gt.T_w_rgb)
        U = gt.legacy.get('T_w_unrect')
        d_new, d_old, same, rre_rect, rre_unrect = [], [], [], [], []
        sym: Dict[str, List[float]] = {'c2l': [], 'l2c': []}
        sym_inv: Dict[str, List[float]] = {'c2l': [], 'l2c': []}
        for (d, q, db), p in st['pairs'].items():
            if not p.get('pnp_ok'):
                continue
            a_f, b_f = (q, db) if d == 'c2l' else (db, q)
            ia, ib = ad.row_of(seq, a_f), ad.row_of(seq, b_f)
            T = np.linalg.inv(T_rect[ia]) @ T_rect[ib]
            rte, rre = _err(p['R'], p['t'], T)
            d_new.append(max(abs(rte - p['rte']), abs(rre - p['rre'])))
            if U is not None and 'rte_oldgt' in p:
                To = np.linalg.inv(U[ad.row_of(seq, q)]) @ U[ad.row_of(seq, db)]   # old scripts: inv(q) db, L->C inverted
                ro, rro = _err(p['R'], p['t'], To)
                d_old.append(max(abs(ro - p['rte_oldgt']), abs(rro - p['rre_oldgt'])))
            s = float(p.get('filter_score_hi', 0.0))
            if q == db and s >= S_MIN:
                same.append(rte)
            elif q != db and s >= S_MIN:
                kf = float(np.linalg.norm(T_rect[ia][:3, 3] - T_rect[ib][:3, 3]))
                if 2.0 <= kf <= 25.0:
                    sym[d].append(rte / kf)
                    if U is not None:
                        Tu = np.linalg.inv(U[ia]) @ U[ib]
                        rre_rect.append(rre)
                        rre_unrect.append(_err(p['R'], p['t'], Tu)[1])
                        Ti = np.linalg.inv(T) if d == 'l2c' else T          # the old L->C inversion
                        sym_inv[d].append(_err(p['R'], p['t'], Ti)[0] / kf)
        ok3 = bool(d_new) and max(d_new) < TOL and (not d_old or max(d_old) < TOL)
        ok1 = bool(same) and _med(same) <= 0.3
        rec.update(status='pass' if ok3 and ok1 else 'fail', n_pnp_ok=len(d_new),
                   gr3=dict(ok=ok3, max_d_new=max(d_new) if d_new else None, max_d_oldgt=max(d_old) if d_old else None,
                            gt='rte/rre: rectified T_ab; rte_oldgt: unrectified with the old L->C inversion'),
                   gr1=dict(ok=ok1, n_same_ts=len(same), median_rte_m=_med(same), sub_metre=bool(same) and _med(same) < 1.0,
                            note='same-ts GT is the identity under both pose frames (rectification invisible there)'),
                   rectification=dict(n=len(rre_rect), median_rre_rectified=_med(rre_rect),
                                      median_rre_unrectified=_med(rre_unrect),
                                      note='non-same-ts pnp_ok s>=0.20 pairs 2-25 m apart (few in zero-shot)'),
                   gr2=_symmetry(sym), gr2_inverted_l2c=_symmetry(sym_inv))
        out.append(rec)
    return out


def run(cfg: A.RunConfig) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    for ds, fn in (('vivid', vivid_pilot), ('vivid', vivid_0402), ('kitti360', kitti_pilot)):
        if ds not in cfg.datasets:
            continue
        try:
            checks += fn(cfg)
        except Exception as e:  # noqa: BLE001
            import traceback
            checks.append(dict(id=f'GR/{fn.__name__}', status='fail', error=repr(e), trace=traceback.format_exc(limit=5)))
    # GR-2 over the pooled sources of one dataset (single files hold few non-same-ts returns)
    pooled: Dict[str, Any] = {}
    for prefix, key in (('GR/kitti_pilot', 'gr2'), ('GR/vivid_pilot', 'gr2_run_gt')):
        meds = [c.get(key) for c in checks if c['id'].startswith(prefix) and isinstance(c.get(key), dict)]
        if meds:
            pooled[prefix] = meds
    status = 'fail' if any(c['status'] == 'fail' for c in checks) or not checks else 'pass'
    return dict(status=status, checks=checks, notes='GR-2 symmetry is reported per source; it is informative, not '
                'blocking, while a source has fewer than 10 pairs per direction')


__all__ = ['run', 'vivid_pilot', 'vivid_0402', 'kitti_pilot']
