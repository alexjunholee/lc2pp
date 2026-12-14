"""Readers for old result artifacts and named per-cell legacy rules (gate R0; contract api.legacy_api).

Everything here is read-only on ~/ws_xloc/lc2pp/results, ~/ws_xloc/experiments/boreas_results, the KITTI-360 pose
files and the VIVID timelists. A reader turns one artifact into per-query rows with normalised field names; a rule
turns rows into the printed value(s) of one manuscript cell exactly as the producing script computed it
(docs/PROVENANCE.md). The manifest (regress/manifest_old.yaml) binds both to an expected printed value; replay.py
runs it and prints PASS/FAIL per cell.

Normalised row fields (absent when the artifact does not store them):
  query        query id (KITTI frame number, VIVID query_idx / row index, Boreas query position)
  db           selected database id
  retr_kf      rank-1 keyframe distance (KITTI IMU / VIVID GPS 2D / Boreas sensor, as stored)
  sel_kf       keyframe distance of the selected candidate
  pnp_ok, inliers, rho (= pnp_ratio), s (= filter_score_hi), r_hi (= hi_conf_ratio)
  rte, rre     pose errors as stored, None when the script stored None / -1 (no SLAM pose) / 999 (PnP failed)
  missing_gt   True when the script stored RTE = -1 (PnP succeeded but no pose)
  glob_ok, glob_rte, glob_rre   rank-1 PnP pose (pipeline_* files)
  cands        per-candidate dicts (kitti_raw, pilot) with the same fields plus kf, rank
"""
from __future__ import annotations

import json
import math
import re
import time as _time
import traceback as _traceback
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A

GLOB_RRE_DEG = {5.0: 20.0, 25.0: 45.0}
KINDS = ('kitti_raw', 'pnp_rerank', 'pipeline', 'rerank_minima', 'kitti_features', 'vivid_rerank', 'vivid_zs',
         'vivid_l2c', 'boreas', 'boreas_retr', 'cmrnext_pairs', 'pilot', 'json')
MANIFEST_STATUSES = ('reproducible', 'reproducible_legacy_rule', 'not_reproducible', 'not_in_scope')

# eval DT_OFFSETS (camera_ts = lidar_ts + dt); the old scripts also used them as the LiDAR-to-pose clock offset
# for city (eval_pnp_rerank_vivid_val1.py:229-232, eval_zeroshot_vivid_all.py:186) - legacy only
LEGACY_VIVID_DT = dict(A.VividCfg().dt_offset)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Loading
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=16)
def _load_cached(path: str, mtime: float) -> Any:
    p = Path(path)
    if p.suffix == '.json':
        return json.loads(p.read_text())
    import torch
    return torch.load(str(p), map_location='cpu', weights_only=False)


def load_any(path: Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    return _load_cached(str(p), p.stat().st_mtime)


def _num(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _results(d: Any) -> List[Mapping[str, Any]]:
    if isinstance(d, Mapping):
        for k in ('results', 'data', 'rerank_results'):
            if k in d:
                return list(d[k])
        raise KeyError(f'no results list in keys {list(d)[:10]}')
    return list(d)


def _err_fields(r: Mapping[str, Any], rte_key: str = 'pnp_rte', rre_key: str = 'pnp_rre') -> Dict[str, Any]:
    """RTE conventions: None (no pose / failure), -1 (VIVID: pose but no SLAM GT), 999 (VIVID LoRA / Boreas: no
    pose). Returns rte/rre as floats or None plus missing_gt."""
    ok = bool(r.get('pnp_ok', False))
    rte, rre = _num(r.get(rte_key)), _num(r.get(rre_key))
    missing = bool(ok and rte is not None and rte < 0)
    if missing or not ok:
        rte = rre = None
    return dict(rte=rte, rre=rre, missing_gt=missing, rte_raw=_num(r.get(rte_key)))


def _cand(c: Mapping[str, Any], rank: int) -> Dict[str, Any]:
    out = dict(rank=rank, db=int(c['db_frame']) if 'db_frame' in c else int(c.get('di', -1)),
               kf=_num(c.get('gt_dist')), pnp_ok=bool(c.get('pnp_ok', False)),
               inliers=int(c.get('pnp_inliers', c.get('inliers', 0)) or 0),
               rho=float(c.get('pnp_ratio', c.get('ratio', 0.0)) or 0.0),
               s=float(c.get('filter_score_hi', 0.0) or 0.0), r_hi=float(c.get('hi_conf_ratio', 0.0) or 0.0),
               mconf_mean=float(c.get('mconf_mean', 0.0) or 0.0), mconf_p90=float(c.get('mconf_p90', 0.0) or 0.0))
    out.update(_err_fields(c))
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Readers
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def read_artifact(kind: str, path: Path) -> List[Dict[str, Any]]:
    """Per-query rows from an old result file. kinds: 'kitti_raw' (zeroshot_pipeline/*_raw.pt, per candidate),
    'pnp_rerank' (r80 / 0009 04-02 / zs_confhi, selected only), 'pipeline' (pipeline_*, glob/fmat/pnp fields),
    'vivid_rerank' (March and 04-02 files, pnp_R/pnp_t in 04-02), 'vivid_zs' (zeroshot_vivid c2l/l2c_results),
    'vivid_l2c' (vivid_l2c_*), 'boreas' (meansub/lora pipeline), 'boreas_retr' (retrieval_debug_results h1/h2),
    'pilot' (pairs_/matches_/kitti_zs_ stores)."""
    if kind not in KINDS:
        raise ValueError(f'unknown artifact kind {kind!r}; expected one of {KINDS}')
    return _READERS[kind](Path(path))


def _read_kitti_raw(path: Path) -> List[Dict[str, Any]]:
    d = load_any(path)
    rows = []
    for q in d['data']:
        cands = [_cand(c, j + 1) for j, c in enumerate(q['candidates'])]
        rows.append(dict(query=int(q['query']), cands=cands, retr_kf=cands[0]['kf'] if cands else None,
                         direction=str(d.get('direction', '')).lower(), K_max=int(d.get('K_max', len(cands)))))
    return rows


def _read_pnp_rerank(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for r in _results(load_any(path)):
        row = dict(query=int(r['query']), db=int(r['pnp_db']), sel_kf=_num(r.get('pnp_gt_dist')),
                   pnp_ok=bool(r['pnp_ok']), inliers=int(r.get('pnp_inliers', 0) or 0),
                   rho=float(r.get('pnp_ratio', 0.0) or 0.0), s=float(r.get('filter_score_hi', 0.0) or 0.0),
                   r_hi=_num(r.get('hi_conf_ratio')))
        row.update(_err_fields(r))
        rows.append(row)
    return rows


def _read_pipeline(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for r in _results(load_any(path)):
        row = dict(query=int(r['query']), db=int(r['pnp_db']), retr_kf=_num(r.get('glob_gt_dist')),
                   sel_kf=_num(r.get('pnp_gt_dist')), pnp_ok=bool(r['pnp_ok']),
                   inliers=int(r.get('pnp_inliers', 0) or 0), rho=float(r.get('pnp_ratio', 0.0) or 0.0),
                   glob_ok=bool(r.get('glob_ok', False)), glob_rte=_num(r.get('glob_rte')),
                   glob_rre=_num(r.get('glob_rre')), glob_db=r.get('glob_db'))
        row.update(_err_fields(r))
        rows.append(row)
    return rows


def _read_rerank_minima(path: Path) -> List[Dict[str, Any]]:
    d = load_any(path)
    return [dict(query=int(r['query_frame']), retr_kf=_num(r['topk_dists_before'][0]),
                 dists_before=[float(x) for x in r['topk_dists_before']], best_inliers=int(r.get('best_inliers', 0)))
            for r in d['rerank_results']]


def _read_kitti_features(path: Path) -> List[Dict[str, Any]]:
    d = load_any(path)
    cam = d.get('cam_feats')
    lid = d.get('lidar_feats', d.get('lid_feats'))
    return [dict(cam=cam.float().numpy() if hasattr(cam, 'float') else np.asarray(cam, np.float32),
                 lid=lid.float().numpy() if hasattr(lid, 'float') else np.asarray(lid, np.float32),
                 frames=list(d['frames']) if 'frames' in d else None, N_train=d.get('N_train'),
                 positions=np.asarray(d['positions'], np.float64) if 'positions' in d else None)]


def _read_vivid_rerank(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for r in _results(load_any(path)):
        row = dict(query=int(r['query_idx']), db=int(r.get('pnp_db_idx', -1)), retr_kf=_num(r.get('global_gt_dist')),
                   sel_kf=_num(r.get('pnp_gt_dist')), pnp_ok=bool(r['pnp_ok']),
                   inliers=int(r.get('pnp_inliers', 0) or 0), rho=float(r.get('pnp_ratio', 0.0) or 0.0),
                   s=_num(r.get('filter_score_hi')), r_hi=_num(r.get('hi_conf_ratio')),
                   R=r.get('pnp_R'), t=r.get('pnp_t'))
        row.update(_err_fields(r))
        rows.append(row)
    return rows


def _read_vivid_zs(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for i, r in enumerate(_results(load_any(path))):
        row = dict(query=int(r.get('query_idx', i)), retr_kf=_num(r.get('glob_gt_dist')),
                   sel_kf=_num(r.get('pnp_gt_dist')), pnp_ok=bool(r['pnp_ok']),
                   inliers=int(r.get('pnp_inliers', 0) or 0), rho=float(r.get('pnp_ratio', 0.0) or 0.0),
                   s=float(r.get('filter_score_hi', r.get('filter_score', 0.0)) or 0.0), r_hi=_num(r.get('hi_conf_ratio')))
        row.update(_err_fields(r))
        rows.append(row)
    return rows


def _read_boreas(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for i, r in enumerate(_results(load_any(path))):
        ok = bool(r['pnp_ok'])
        rows.append(dict(query=i, db=int(r.get('db_idx', -1)), sel_kf=_num(r['gt_dist']) if ok else None,
                         pnp_ok=ok, inliers=int(r.get('n_inl', 0) or 0), rho=float(r.get('rho', 0.0) or 0.0),
                         s=float(r.get('s', 0.0) or 0.0), r_hi=_num(r.get('hi_conf')),
                         rte=_num(r['rte']) if ok else None, rre=_num(r['rre']) if ok else None, missing_gt=False))
    return rows


def _read_boreas_retr(path: Path) -> List[Dict[str, Any]]:
    d = load_any(path)
    rows = []
    for h, per in d.items():
        for pair, m in per.items():
            rows.append(dict(h=h, pair=pair, **{k: float(v) for k, v in m.items()}))
    return rows


def _read_cmrnext_pairs(path: Path) -> List[Dict[str, Any]]:
    return [dict(seq=int(r['seq']), query=int(r['query']), db=int(r['db']), sel_kf=_num(r.get('gt_dist')))
            for r in load_any(path)]


def _read_json(path: Path) -> List[Dict[str, Any]]:
    d = load_any(path)
    return [d] if isinstance(d, Mapping) else list(d)


def _read_pilot(path: Path) -> List[Dict[str, Any]]:
    """pilot pairs_{seq}[_tag].pt (+ the sibling matches_{seq}[_tag].pt for _meta), or kitti_zs_{seq}.pt.
    One row per (direction, setting, query) with its K candidates in rank order (run_pilot.py metrics inputs)."""
    path = Path(path)
    if path.name.startswith('kitti_zs_'):
        S = load_any(path)
        pos, rows = S['pos'], []                 # {frame number: IMU position}
        for (d, q), cands_f in S['queries'].items():
            cands = []
            for j, db in enumerate(cands_f):
                c = S['pairs'].get((d, q, db)) or dict(pnp_ok=False, inliers=0, ratio=0.0, filter_score_hi=0.0)
                kf = float(np.linalg.norm(np.asarray(pos[q], np.float64) - np.asarray(pos[db], np.float64)))
                cands.append(_pilot_cand(c, j + 1, int(db), kf, abs(q - db) > 600))
            rows.append(dict(direction=d, setting='CLS', query=int(q), cands=cands))
        return rows
    mpath = path.with_name(path.name.replace('pairs_', 'matches_', 1))
    P, M = load_any(path), load_any(mpath)
    rows = []
    for meta_key in [k for k in M if isinstance(k, str) and k.startswith('_meta')]:
        meta = M[meta_key]
        pos, ts, qs = np.asarray(meta['pos']), np.asarray(meta['ts']), list(meta['queries'])
        for (d, name), top in meta['tops'].items():
            for qi, q in enumerate(qs):
                cands = []
                for j, db in enumerate(np.asarray(top)[qi]):
                    db = int(db)
                    c = P.get((d, int(q), db))
                    if c is None:
                        cands = None
                        break
                    cands.append(_pilot_cand(c, j + 1, db, float(np.linalg.norm(pos[int(q)] - pos[db])),
                                             bool(abs(ts[int(q)] - ts[db]) > 60)))
                if cands is not None:
                    rows.append(dict(meta=meta_key, direction=d, setting=name, query=int(q), cands=cands))
    return rows


def _pilot_cand(c: Mapping[str, Any], rank: int, db: int, kf: float, revisit: bool) -> Dict[str, Any]:
    ok = bool(c.get('pnp_ok', False))
    return dict(rank=rank, db=db, kf=kf, revisit=revisit, pnp_ok=ok, inliers=int(c.get('inliers', 0) or 0),
                rho=float(c.get('ratio', 0.0) or 0.0), s=float(c.get('filter_score_hi', 0.0) or 0.0),
                r_hi=float(c.get('hi_conf_ratio', 0.0) or 0.0), rte=_num(c.get('rte')) if ok else None,
                rre=_num(c.get('rre')) if ok else None, missing_gt=False, err=c.get('err'))


_READERS = dict(kitti_raw=_read_kitti_raw, pnp_rerank=_read_pnp_rerank, pipeline=_read_pipeline,
                rerank_minima=_read_rerank_minima, kitti_features=_read_kitti_features,
                vivid_rerank=_read_vivid_rerank, vivid_zs=_read_vivid_zs, vivid_l2c=_read_vivid_rerank,
                boreas=_read_boreas, boreas_retr=_read_boreas_retr, cmrnext_pairs=_read_cmrnext_pairs,
                pilot=_read_pilot, json=_read_json)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Legacy frame tables needed by a few rules (ports of the old scripts, read-only)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=8)
def kitti_legacy_frames(kitti_root: str, seq_name: str, subsample: int = 5) -> Tuple[Tuple[int, ...], np.ndarray]:
    """table23_rerun/summarize.py / eval_zeroshot_kitti_all.py: sorted image_00/data_rect frames, every 5th, kept
    when the frame has a pose; positions = IMU poses[f][:3, 3] (legacy keyframe centre)."""
    root = Path(kitti_root)
    poses = {}
    for line in open(root / 'data_poses' / seq_name / 'poses.txt'):
        p = line.split()
        poses[int(p[0])] = np.array(list(map(float, p[1:13]))).reshape(3, 4)
    allf = sorted(int(x.stem) for x in (root / 'data_2d_raw' / seq_name / 'image_00' / 'data_rect').glob('*.png'))
    fr = tuple(f for f in allf[::subsample] if f in poses)
    return fr, np.array([poses[f][:, 3] for f in fr])


@lru_cache(maxsize=8)
def vivid_legacy_frames(vivid_root: str, seq: str, subsample: int = 5) -> Dict[str, np.ndarray]:
    """eval_pnp_rerank_vivid_val1.build_frames (legacy 'nearest_0p5'): every 5th range_timelists entry, GPS
    northing/easting position, pose = nearest SLAM keyframe within 0.5 s; city LiDAR stamps are moved to the pose
    clock with the camera DT_OFFSET (the old ts_offset rule). Returns has_pose [N] and gps2d [N, 2]."""
    sd = Path(vivid_root) / seq
    ent = [l.split() for l in open(sd / 'range_timelists.txt')]
    ent = [(float(p[0]), float(p[1]), float(p[2])) for p in ent if len(p) >= 3]
    pts = sorted(float(l.split()[0]) for l in open(sd / 'poses' / 'poses.txt') if l.strip() and not l.startswith('#'))
    pose_ts = np.array(pts)
    off = LEGACY_VIVID_DT[seq] if (seq in LEGACY_VIVID_DT and abs(pose_ts[0] - ent[0][2]) > 1e6) else 0.0
    has, gps = [], []
    for n_, e_, t in ent[::subsample]:
        ta = t + off
        i = int(np.argmin(np.abs(pose_ts - ta)))
        has.append(abs(pose_ts[i] - ta) < 0.5)
        gps.append((n_, e_))
    return dict(has_pose=np.array(has, bool), gps2d=np.array(gps, np.float64))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Rules
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _pct(num: float, den: float) -> Optional[float]:
    return 100.0 * num / den if den else None


def _lt(x: Optional[float], d: float) -> bool:
    return x is not None and x < d


def _ds(params: Mapping[str, Any]) -> List[float]:
    d = params.get('d', [5, 25])
    return [float(x) for x in (d if isinstance(d, (list, tuple)) else [d])]


def _rte_ok(r: Mapping[str, Any], d: float, missing: str, rre_max: Optional[float] = None) -> Optional[bool]:
    """Legacy rte test of a selected row: pnp_ok and rte < d (and rre < rre_max). missing: what a pose without
    SLAM GT (stored RTE = -1) counts as - 'correct' (VIVID zero-shot summaries), 'drop' (left out), 'wrong'."""
    if not r.get('pnp_ok'):
        return False
    if r.get('missing_gt') or r.get('rte') is None:
        return {'correct': True, 'drop': None, 'wrong': False}[missing]
    return r['rte'] < d and (rre_max is None or (r.get('rre') is not None and r['rre'] < rre_max))


def _accepted(r: Mapping[str, Any], on: str, thr: float, require_ok: bool = True) -> bool:
    v = r.get(on)
    if v is None:
        raise ValueError(f'rows have no {on!r} field (the artifact did not record it)')
    return (bool(r.get('pnp_ok')) or not require_ok) and float(v) >= thr


def _frac(outcomes: Iterable[Optional[bool]]) -> Optional[float]:
    xs = [o for o in outcomes if o is not None]
    return _pct(sum(xs), len(xs))


def rule_retr_kf(rows, p):
    return [_frac(_lt(r.get('retr_kf'), d) for r in rows) for d in _ds(p)]


def rule_retr_glob(rows, p):
    return [_frac(bool(r.get('glob_ok')) and _lt(r.get('glob_rte'), d) and _lt(r.get('glob_rre'), GLOB_RRE_DEG[d])
                  for r in rows) for d in _ds(p)]


def rule_pnp_kf(rows, p):
    return [_frac(_lt(r.get('sel_kf'), d) for r in rows) for d in _ds(p)]


def rule_pnp_rte(rows, p):
    return [_frac(_rte_ok(r, d, p.get('missing', 'wrong'), p.get('rre_max')) for r in rows) for d in _ds(p)]


def rule_verif(rows, p):
    """Precision among returned rows: on 's' | 'rho', thr, crit 'kf' | 'rte'; returns [P(d) ..., n]. n = 0 gives
    None ('--'), or p['empty'] (the legacy 0.0 print)."""
    ret = [r for r in rows if _accepted(r, p.get('score', 's'), float(p['thr']))]
    out = []
    for d in _ds(p):
        if p.get('crit', 'kf') == 'kf':
            v = _frac(_lt(r.get('sel_kf'), d) for r in ret)
        else:
            v = _frac(_rte_ok(r, d, p.get('missing', 'wrong'), p.get('rre_max')) for r in ret)
        out.append(p.get('empty') if v is None else v)
    n = len([r for r in ret if p.get('crit', 'kf') == 'kf' or _rte_ok(r, 1e9, p.get('missing', 'wrong')) is not None])
    return out + [n]


def rule_count(rows, p):
    return [len([r for r in rows if _accepted(r, p.get('score', 's'), float(p['thr']))])]


def rule_table3_kitti(rows, p):
    """table23_rerun/summarize.py: # = s >= s_min over ALL queries (no pnp_ok test), correct = rte < 5 and
    rre < 10 (None = inf), P = correct / #, R = correct / all queries, F1 from unrounded P and R."""
    Q = len(rows)
    out = []
    for th in p.get('smin', [0.0, 0.1, 0.2, 0.3, 0.4]):
        acc = [r for r in rows if r.get('s', 0.0) >= th]
        c = sum(1 for r in acc if _lt(r.get('rte'), 5.0) and _lt(r.get('rre'), 10.0))
        P, R = _pct(c, len(acc)), _pct(c, Q)
        out.append([len(acc), P, R, (2 * P * R / (P + R) if P and R and P + R > 0 else (0.0 if P is not None else None))])
    return out


def rule_table3_vivid(rows, p):
    """Table III VIVID (zs_fixedqi and 04-02 LoRA files): N_v = queries whose own frame has a SLAM pose within
    0.5 s (legacy nearest_0p5); # = own-pose queries with s >= s_min; correct = GPS keyframe distance < 5 m;
    P = correct / #, R_v = correct / N_v. F1 from the UNROUNDED P and R_v reproduces every printed cell (checked
    2026-10-17, e.g. valOne zero-shot 0.10: 20.8 unrounded vs 20.7 from rounded values), contrary to the 'F1 from
    rounded values' note in PROVENANCE; f1_from_rounded=True keeps that variant available. Three LoRA cells
    (valOne and dayTwo at 0.20, cityOne at 0.30) match only from P and R_v rounded to one decimal; their s_min
    values are listed in f1_rounded_smin (the manuscript mixes both computations)."""
    has = vivid_legacy_frames(str(p['vivid_root']), str(p['seq']))['has_pose']
    own = [r for r in rows if bool(has[int(r['query'])])]
    n_v = len(own)
    out = [[n_v]]
    for th in p.get('smin', [0.0, 0.1, 0.2, 0.3, 0.4]):
        acc = [r for r in own if (r.get('s') or 0.0) >= th]
        c = sum(1 for r in acc if _lt(r.get('sel_kf'), 5.0))
        P, R = _pct(c, len(acc)), _pct(c, n_v)
        F = None
        if P is not None and R is not None:
            rounded = p.get('f1_from_rounded') or any(abs(th - float(x)) < 1e-9 for x in p.get('f1_rounded_smin', []))
            Pr, Rr = (round(P, 1), round(R, 1)) if rounded else (P, R)
            F = 2 * Pr * Rr / (Pr + Rr) if Pr + Rr > 0 else 0.0
        out.append([len(acc), P, R, F])
    return out


def rule_kitti_pose_counts(rows, p):
    """summarize.py text numbers: [pose_ok_all, rejected_among_pose_ok, returned, correct among returned,
    mean RTE, mean RRE of returned] at s >= thr, pose ok = rte < 5 and rre < 10."""
    thr = float(p.get('thr', 0.20))
    ok = [_lt(r.get('rte'), 5.0) and _lt(r.get('rre'), 10.0) for r in rows]
    acc = [r.get('s', 0.0) >= thr for r in rows]
    ret = [r for r, a in zip(rows, acc) if a]
    return [sum(ok), sum(o and not a for o, a in zip(ok, acc)), len(ret), sum(o and a for o, a in zip(ok, acc)),
            float(np.mean([r['rte'] if r['rte'] is not None else np.inf for r in ret])) if ret else None,
            float(np.mean([r['rre'] if r['rre'] is not None else np.inf for r in ret])) if ret else None]


def rule_boreas_cell(rows, p):
    """boreas_pipeline_{meansub,lora}.py: +PnP = selected keyframe < 5 m over all queries (nothing selected =
    wrong); +Verif = keyframe precision among s >= 0.20 and its count."""
    thr = float(p.get('thr', 0.20))
    ret = [r for r in rows if r['pnp_ok'] and r['s'] >= thr]
    return [_frac(_lt(r.get('sel_kf'), 5.0) for r in rows), _frac(_lt(r.get('sel_kf'), 5.0) for r in ret), len(ret)]


def rule_boreas_sum(rows, p):
    thr = float(p.get('thr', 0.20))
    ret = [r for r in rows if r['pnp_ok'] and r['s'] >= thr]
    return [len(ret), sum(_lt(r.get('sel_kf'), 5.0) for r in ret)]


def rule_boreas_retr(rows, p):
    h, metric = p['h'], p.get('metric', 'R@1@5m')
    tab = {r['pair']: r[metric] for r in rows if r['h'] == h}
    return [tab[pair] for pair in p['pairs']]


def rule_mean(rows, p):
    """Mean of other values (e.g. the six cross-season pairs); rounded=True averages values rounded to one
    decimal first, as the manuscript did."""
    vals = rule_boreas_retr(rows, p)
    if p.get('rounded'):
        vals = [round(v, 1) for v in vals]
    return [float(np.mean(vals))]


def rule_kitti_feat_retr(rows, p):
    """summarize.py: features of all rows, queries = frames[int(0.8 N):], C->L sim = cam[q] @ lid.T (F.normalize,
    torch matmul), IMU positions: [Acc@1@d ..., top-K recall@d ...]."""
    import torch
    import torch.nn.functional as F
    r = rows[0]
    if r.get('positions') is not None and not p.get('positions_from_poses'):
        pos = r['positions']                       # rerank_minima/rerank_results.pt stores its own IMU positions
    else:
        _, pos = kitti_legacy_frames(str(p['kitti_root']), str(p['seq_name']))
    N = len(pos)
    if len(r['cam']) != N:
        raise ValueError(f'features have {len(r["cam"])} rows, frame list {N}')
    nt = int(N * 0.8)
    q = F.normalize(torch.from_numpy(r['cam']).float(), dim=1)
    d = F.normalize(torch.from_numpy(r['lid']).float(), dim=1)
    if p.get('direction', 'c2l') == 'l2c':
        q, d = d, q
    top = np.argsort(-(q[nt:] @ d.T).numpy(), axis=1)
    K = int(p.get('K', 10))
    dist = np.linalg.norm(pos[nt:, None] - pos[top[:, :K]], axis=2)
    return [100 * float(np.mean(dist[:, 0] < x)) for x in _ds(p)] + \
           [100 * float(np.mean(dist.min(1) < x)) for x in _ds(p)]


def rule_pair_set(rows, p):
    """Table I pair set (cmrnext_map/eval_offset.py:32): accepted C->L pairs with pnp_ok, s >= 0.20 and a
    candidate that is not the query-timestamp scan (pnp_gt_dist >= 1e-6), from artifact 0 (seq 0000) and artifact
    1 (seq 0009); compared with the stored pair list (artifact 2). Returns [n, n_0000, n_0009, equal]."""
    by = {}
    for r in rows:
        by.setdefault(r['_artifact'], []).append(r)
    seqs = p.get('seqs', [0, 9])
    derived = set()
    for a, sq in zip(range(len(seqs)), seqs):
        for r in by.get(a, []):
            if r['pnp_ok'] and r['s'] >= float(p.get('thr', 0.20)) and (r.get('sel_kf') or 0.0) >= 1e-6:
                derived.add((sq, r['query'], r['db']))
    stored = {(r['seq'], r['query'], r['db']) for r in by.get(len(seqs), [])}
    return [len(derived)] + [sum(1 for x in derived if x[0] == sq) for sq in seqs] + [int(derived == stored)]


def rule_metrics_table2(rows, p):
    """Replay a per-candidate artifact (kitti_raw) through evaluate.select_accept + evaluate.metrics with a legacy
    EvalCfg: returns [Retr.(d) ..., +PnP(d) ..., +Verif.(d) ..., n_ret] (p['what'] picks one group)."""
    from lc2rerun.evaluate import metrics as M
    ecfg = eval_cfg_from(p.get('eval', {}))
    qrecs = rows_to_qrecs(rows, ds=p.get('ds', 'kitti360'), seq=str(p.get('seq', 'legacy')),
                          direction=p.get('direction', 'c2l'))
    K = int(p.get('K', len(qrecs[0].cands)))
    cell = M.table2_cell(qrecs, ecfg, K)
    groups = dict(retr=[cell.retr[d] for d in ecfg.kf_m], pnp=[cell.pnp[d] for d in ecfg.kf_m],
                  verif=[(p.get('empty') if cell.verif[d] is None else cell.verif[d]) for d in ecfg.kf_m] + [cell.n_ret])
    what = p.get('what')
    return groups[what] if what else groups['retr'] + groups['pnp'] + groups['verif']


def rule_pilot_summary(rows, p):
    """run_pilot.py metrics for one (direction, setting): [n, retr5, retr25, pnp5_s, pnp5_eta, returned, verif5,
    pose_P] over all pilot queries (pose_ok = rte < 5 only, as the pilot)."""
    rs = [r for r in rows if r['direction'] == p['direction'] and r['setting'] == p['setting']
          and r.get('meta', '_meta') == p.get('meta', '_meta')]
    out = []
    for r in rs:
        cs = r['cands']
        js = max(range(len(cs)), key=lambda j: (cs[j]['s'], cs[j]['inliers']))
        je = max(range(len(cs)), key=lambda j: (cs[j]['inliers'], cs[j]['s']))
        sc = cs[js]['s'] if cs[js]['pnp_ok'] else 0.0
        out.append(dict(retr=cs[0]['kf'], sel_s=cs[js]['kf'], sel_eta=cs[je]['kf'], score=sc,
                        pose_ok=bool(cs[js]['pnp_ok'] and _lt(cs[js]['rte'], 5.0))))
    acc = [x for x in out if x['score'] >= 0.20]
    n = len(out)
    return [n, _pct(sum(x['retr'] < 5 for x in out), n), _pct(sum(x['retr'] < 25 for x in out), n),
            _pct(sum(x['sel_s'] < 5 for x in out), n), _pct(sum(x['sel_eta'] < 5 for x in out), n), len(acc),
            _pct(sum(x['sel_s'] < 5 for x in acc), len(acc)), _pct(sum(x['pose_ok'] for x in acc), len(acc))]


def rule_json_values(rows, p):
    """Values stored in a json artifact at the given key paths (an untraced script's own output)."""
    out = []
    for path in p['keys']:
        v: Any = rows[0]
        for k in path:
            v = v[k]
        out.append(float(v))
    return out


RULES = dict(retr_kf=rule_retr_kf, retr_glob=rule_retr_glob, pnp_kf=rule_pnp_kf, pnp_rte=rule_pnp_rte,
             verif=rule_verif, count=rule_count, table3_kitti=rule_table3_kitti, table3_vivid=rule_table3_vivid,
             kitti_pose_counts=rule_kitti_pose_counts, boreas_cell=rule_boreas_cell, boreas_sum=rule_boreas_sum,
             boreas_retr=rule_boreas_retr, mean=rule_mean, kitti_feat_retr=rule_kitti_feat_retr,
             pair_set=rule_pair_set, metrics_table2=rule_metrics_table2, pilot_summary=rule_pilot_summary,
             json_values=rule_json_values)


def legacy_cell(rule: str, rows: Sequence[Mapping[str, Any]], params: Mapping[str, Any]) -> Any:
    """Value of one R0 cell under a named legacy rule (e.g. 'retr_kf', 'retr_glob', 'pnp_rte_minus1_correct',
    'verif_rho', 'verif_s_kf', 'table3_kitti', 'table3_vivid_own_gt_gps_f1rounded', 'boreas_kf')."""
    if rule not in RULES:
        raise ValueError(f'unknown legacy rule {rule!r}; expected one of {sorted(RULES)}')
    return RULES[rule](rows, dict(params or {}))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Legacy rows -> QueryRecords (replay of per-candidate artifacts through the new evaluator)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def eval_cfg_from(over: Mapping[str, Any]) -> A.EvalCfg:
    """EvalCfg with dotted/nested overrides, e.g. {selection: argmax_s, pnp_criterion: rte_only, pose_ok: [5, null],
    acceptance: {rule: s, s_min: 0.2}}. No validation (legacy values are the point)."""
    import dataclasses
    e = A.EvalCfg()
    kw = {}
    for k, v in dict(over).items():
        if k == 'acceptance':
            kw[k] = dataclasses.replace(A.AcceptCfg(), **dict(v))
        elif k == 'pose_ok':
            kw[k] = (float(v[0]), None if v[1] is None else float(v[1]))
        elif k in ('kf_m', 'table3_smin'):
            kw[k] = [float(x) for x in v]
        else:
            kw[k] = v
    return dataclasses.replace(e, **kw)


def rows_to_qrecs(rows: Sequence[Mapping[str, Any]], ds: str, seq: str, direction: str,
                  run_id: str = 'legacy') -> List[A.QueryRecord]:
    """Per-candidate legacy rows (kitti_raw, pilot) as QueryRecords: kf / rte / rre as stored, records without
    GT, ids are the artifact's own ids (frame numbers or row indices)."""
    out = []
    for r in rows:
        if 'cands' not in r:
            raise ValueError('rows_to_qrecs needs per-candidate rows (kitti_raw or pilot)')
        q = A.FrameRef(ds, seq, int(r['query']))
        cands = []
        for c in r['cands']:
            key = f"legacy|{ds}/{seq}/{r['query']}|{c['db']}|{direction}"
            ok = bool(c['pnp_ok'])
            rec = A.PairRecord(key, 'legacy', ok, int(c['inliers']) if ok else 0, 0, float(c['rho']) if ok else 0.0,
                               0, float(c.get('mconf_mean', 0.0)), float(c.get('mconf_p90', 0.0)),
                               float(c.get('r_hi', 0.0)), float(c['s']) if ok else 0.0, seeded=False,
                               err=c.get('err'))
            cands.append(A.Candidate(rank=int(c['rank']), ref=A.FrameRef(ds, seq, int(c['db'])), key=key, rec=rec,
                                     kf=float(c['kf']) if c.get('kf') is not None else float('inf'),
                                     same_ts=int(c['db']) == int(r['query']), revisit=bool(c.get('revisit', False)),
                                     T_gt=None, rte=c.get('rte'), rre=c.get('rre')))
        out.append(A.QueryRecord(run_id, ds, seq, direction, 'legacy', 'legacy', q, cands,
                                 T_w_q_gt=np.eye(4) if not any(c.get('missing_gt') for c in r['cands']) else None))
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Manifest
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_PLACEHOLDER = re.compile(r'\{(\w+)\}')


def _subst(v: Any, roots: Mapping[str, str]) -> Any:
    if isinstance(v, str):
        return _PLACEHOLDER.sub(lambda m: str(roots.get(m.group(1), m.group(0))), v)
    if isinstance(v, list):
        return [_subst(x, roots) for x in v]
    if isinstance(v, dict):
        return {k: _subst(x, roots) for k, x in v.items()}
    return v


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    """regress/manifest_old.yaml entries: id, location, artifact(s), reader kind, rule, params, expected,
    decimals, status ('reproducible' | 'reproducible_legacy_rule' | 'not_reproducible'), reason."""
    return load_manifest_roots(path, None)


def load_manifest_roots(path: Path, roots: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """load_manifest with {name} placeholders resolved from the manifest's own roots header, overridden by
    `roots` (e.g. RunConfig.roots of a Colab host)."""
    import yaml
    doc = yaml.safe_load(Path(path).read_text())
    rts = dict(doc.get('roots', {}))
    if roots:
        rts.update({k: str(v) for k, v in roots.items()})
    out, seen = [], set()
    for e in doc['entries']:
        e = _subst(dict(e), rts)
        for k in ('id', 'location', 'status'):
            if k not in e:
                raise ValueError(f'manifest entry without {k!r}: {e}')
        if e['id'] in seen:
            raise ValueError(f'duplicate manifest id {e["id"]}')
        seen.add(e['id'])
        if e['status'] not in MANIFEST_STATUSES:
            raise ValueError(f'{e["id"]}: status {e["status"]!r} not in {MANIFEST_STATUSES}')
        if e['status'] in ('reproducible', 'reproducible_legacy_rule'):
            for k in ('reader', 'rule', 'expected'):
                if k not in e:
                    raise ValueError(f'{e["id"]}: reproducible entry needs {k!r}')
            if 'artifact' not in e and 'artifacts' not in e:
                raise ValueError(f'{e["id"]}: reproducible entry needs artifact(s)')
        if e['status'] == 'reproducible_legacy_rule' and not e.get('reason'):
            raise ValueError(f'{e["id"]}: reproducible_legacy_rule needs the caveat in reason')
        if e['status'] in ('not_reproducible', 'not_in_scope') and not e.get('reason'):
            raise ValueError(f'{e["id"]}: {e["status"]} needs a reason')
        e.setdefault('params', {})
        e.setdefault('decimals', 1)
        out.append(e)
    return out


def entry_artifacts(e: Mapping[str, Any]) -> List[str]:
    if 'artifacts' in e:
        return list(e['artifacts'])
    return [e['artifact']] if 'artifact' in e else []


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Replay (gate R0): manifest entry -> rule output -> comparison with the printed value. Kept in this module so
# the R0 gate binding (GATE_DEPS['R0'] hashes evaluate/legacy.py) covers the comparison logic; lc2rerun/replay.py
# is the command-line wrapper.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

MANIFEST = Path(__file__).resolve().parents[1] / 'regress' / 'manifest_old.yaml'
BLOCKING = ('reproducible', 'reproducible_legacy_rule')
# rules that echo stored values instead of recomputing them (no producing code is known): reported as INFO, never
# as a PASS, whatever the entry's status says
ECHO_RULES = ('json_values',)


def load_pins(path: Path, roots: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """{resolved artifact path: sha256} from the manifest's artifact_sha256 block (placeholders as in entries)."""
    import yaml
    doc = yaml.safe_load(Path(path).read_text())
    rts = dict(doc.get('roots', {}))
    if roots:
        rts.update({k: str(v) for k, v in roots.items()})
    return {_subst(str(k), rts): str(v) for k, v in (doc.get('artifact_sha256') or {}).items()}


def roots_from_cfg(roots: A.RootsCfg) -> Dict[str, str]:
    """Manifest root names from a RunConfig's roots (hosts/colab.yaml may relocate them)."""
    return dict(results=f'{roots.lc2pp}/results', boreas_results=f'{roots.experiments}/boreas_results',
                kitti=roots.kitti, vivid=roots.vivid, pilot=roots.pilot)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Comparison
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _flatten(x: Any) -> List[Any]:
    if isinstance(x, (list, tuple)):
        out: List[Any] = []
        for v in x:
            out += _flatten(v)
        return out
    return [x]


def _fmt(v: Any, dec: int) -> str:
    if v is None:
        return '--'
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return 'nan' if not math.isfinite(v) else format(v, f'.{dec}f')
    return str(v)


def compare(computed: Any, expected: Any, decimals: Any = 1) -> Tuple[bool, List[Dict[str, Any]]]:
    """(all equal, per-value details). Nested lists are flattened in order."""
    if expected == 'any':
        return True, [dict(computed=computed, expected='any', ok=True)]
    c, e = _flatten(computed), _flatten(expected)
    if len(c) != len(e):
        return False, [dict(error=f'{len(c)} computed values for {len(e)} expected', computed=computed,
                            expected=expected, ok=False)]
    decs = decimals if isinstance(decimals, (list, tuple)) else [decimals] * len(e)
    if len(decs) != len(e):
        return False, [dict(error=f'{len(decs)} decimals for {len(e)} values', ok=False)]
    det, all_ok = [], True
    for cv, ev, d in zip(c, e, decs):
        if ev == 'any':
            det.append(dict(computed=_fmt(cv, int(d)), expected='any', ok=True))
            continue
        if ev in ('--', None):
            ok = cv is None
        elif cv is None:
            ok = False
        elif isinstance(ev, bool) or (isinstance(ev, int) and not isinstance(ev, bool)):
            ok = float(cv) == float(int(round(float(cv)))) and int(round(float(cv))) == int(ev)
        else:
            ok = format(float(cv), f'.{int(d)}f') == format(float(ev), f'.{int(d)}f')
        all_ok &= ok
        det.append(dict(computed=_fmt(cv, int(d)), expected=_fmt(ev, int(d)), ok=bool(ok)))
    return all_ok, det


def _pick(out: Any, paths: Sequence[Sequence[int]]) -> List[Any]:
    vals = []
    for path in paths:
        v = out
        for i in path:
            v = v[i]
        vals.append(v)
    return vals


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Running one entry
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def compute_entry(e: Mapping[str, Any]) -> Any:
    """Rule output for one manifest entry (raises on a missing artifact or a reader/rule error)."""
    arts = entry_artifacts(e)
    readers = list(e.get('readers') or [e['reader']] * len(arts))
    if len(readers) != len(arts):
        raise ValueError(f'{len(readers)} readers for {len(arts)} artifacts')
    for a in arts:
        if not Path(a).exists():
            raise FileNotFoundError(a)
    params = dict(e.get('params') or {})
    if e.get('per_artifact'):
        out: List[Any] = []
        for a, rd in zip(arts, readers):
            v = legacy_cell(e['rule'], read_artifact(rd, Path(a)), params)
            out += list(v) if isinstance(v, (list, tuple)) else [v]
        res: Any = out
    else:
        rows: List[Dict[str, Any]] = []
        for i, (a, rd) in enumerate(zip(arts, readers)):
            rs = read_artifact(rd, Path(a))
            rows += [dict(r, _artifact=i) for r in rs] if len(arts) > 1 else list(rs)
        res = legacy_cell(e['rule'], rows, params)
    if e.get('pick'):
        res = _pick(res, e['pick'])
    return res


def artifact_ids(paths: Sequence[str], cache: Any = None) -> Dict[str, Dict[str, Any]]:
    """{path: {size, mtime_ns, sha256}} of the existing artifacts (None values for a missing one)."""
    from lc2rerun import store as S
    cache = cache if cache is not None else S._HashCache(None)
    out: Dict[str, Dict[str, Any]] = {}
    for a in paths:
        q = Path(a)
        if q.is_file():
            st = q.stat()
            out[a] = dict(size=int(st.st_size), mtime_ns=int(st.st_mtime_ns), sha256=cache.sha(q))
        else:
            out[a] = dict(size=None, mtime_ns=None, sha256=None)
    return out


def run_entry(e: Mapping[str, Any], pins: Optional[Mapping[str, str]] = None, cache: Any = None) -> Dict[str, Any]:
    """One manifest entry: artifact identities (size, mtime_ns, sha256; checked against the manifest's pinned sha256
    when pins are given), the rule output and the comparison with the printed values."""
    t0 = _time.time()
    rec: Dict[str, Any] = dict(id=e['id'], location=e['location'], status=e['status'], reason=e.get('reason', ''),
                               expected=e.get('expected'))
    runnable = bool(entry_artifacts(e)) and 'rule' in e and 'reader' in e
    if e['status'] == 'not_in_scope' or (e['status'] == 'not_reproducible' and not runnable):
        rec.update(outcome='SKIP')
        return rec
    arts = entry_artifacts(e)
    ids = artifact_ids(arts, cache)
    rec['artifacts'] = ids
    if pins is not None:
        unpinned = [a for a in arts if a not in pins]
        changed = [a for a in arts if a in pins and ids[a]['sha256'] is not None and ids[a]['sha256'] != pins[a]]
        rec['unpinned'] = unpinned
        if changed:
            rec.update(outcome='FAIL' if e['status'] in BLOCKING else 'INFO',
                       error=f'artifact content differs from the pinned sha256: {changed[:2]}')
            rec['seconds'] = round(_time.time() - t0, 3)
            return rec
    try:
        val = compute_entry(e)
        ok, det = compare(val, e.get('expected', 'any'), e.get('decimals', 1))
        rec.update(computed=_jsonable(val), details=det)
        if e.get('rule') in ECHO_RULES:
            rec['outcome'] = 'INFO'                       # stored values echoed, not a replay
            rec['matches_manuscript'] = ok
            rec['echo'] = True
        elif e['status'] in BLOCKING:
            rec['outcome'] = 'PASS' if ok else 'FAIL'
        else:
            rec['outcome'] = 'INFO'
            rec['matches_manuscript'] = ok
    except Exception as ex:  # a missing artifact or a broken reader fails a blocking entry
        rec.update(outcome='FAIL' if e['status'] in BLOCKING else 'INFO', error=f'{type(ex).__name__}: {ex}',
                   trace=_traceback.format_exc(limit=3))
    rec['seconds'] = round(_time.time() - t0, 3)
    return rec


def _jsonable(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, float):
        return v if math.isfinite(v) else repr(v)
    if hasattr(v, 'item'):
        return v.item()
    return v


def run_manifest(manifest: Optional[Path] = None, roots: Optional[Mapping[str, str]] = None,
                 only: Optional[str] = None, verbose: bool = True) -> Dict[str, Any]:
    """Run every (matching) entry; returns {'entries': [...], 'summary': {...}, 'passed': bool}."""
    from lc2rerun import store as S
    path = Path(manifest or MANIFEST)
    entries = load_manifest_roots(path, roots)
    pins = load_pins(path, roots)
    if only:
        rx = re.compile(only)
        entries = [e for e in entries if rx.search(e['id'])]
    results = []
    cache = S._HashCache(None)
    for e in entries:
        r = run_entry(e, pins, cache)
        results.append(r)
        if verbose:
            _print(r)
    summ: Dict[str, int] = {}
    for r in results:
        summ[r['outcome']] = summ.get(r['outcome'], 0) + 1
    blocking = [r['id'] for r in results if r['outcome'] == 'FAIL']
    # identities of every artifact a PASS/INFO entry read: the R0 gate binds to them (GateRecord.external_hashes)
    artifacts: Dict[str, str] = {}
    for r in results:
        for a, i in (r.get('artifacts') or {}).items():
            artifacts[a] = 'missing' if i['sha256'] is None else f"{i['size']}:{i['mtime_ns']}:{i['sha256']}"
    unpinned = sorted({a for r in results if r['outcome'] == 'PASS' for a in r.get('unpinned') or ()})
    out = dict(manifest=str(path), api_version=A.API_VERSION, entries=results, summary=summ,
               blocking_failures=blocking, passed=not blocking, n_entries=len(results), artifacts=artifacts,
               unpinned_artifacts=unpinned, n_pins=len(pins))
    if verbose:
        print(f'\nR0: {len(results)} entries  ' + '  '.join(f'{k} {v}' for k, v in sorted(summ.items())) +
              f"  -> {'PASS' if not blocking else 'FAIL'}" +
              (f'  ({len(unpinned)} PASS artifacts without a pinned sha256)' if unpinned else ''))
        if blocking:
            print('blocking: ' + ', '.join(blocking))
    return out


def _print(r: Mapping[str, Any]) -> None:
    head = f"{r['outcome']:4s}  {r['id']:42s} {r['location'][:38]:38s}"
    if r['outcome'] == 'SKIP':
        print(f"{head}  ({r['status']}: {str(r.get('reason', ''))[:70]})")
        return
    if 'error' in r:
        print(f"{head}  ERROR {r['error'][:110]}")
        return
    det = r.get('details', [])
    vals = ' '.join(f"{d.get('computed')}{'' if d.get('ok') else '!=' + str(d.get('expected'))}" for d in det
                    if 'error' not in d)
    if any('error' in d for d in det):
        vals = det[0]['error']
    tag = '' if r['outcome'] != 'INFO' else (' [matches]' if r.get('matches_manuscript') else ' [differs]')
    print(f'{head}  {vals[:120]}{tag}')



__all__ = ['read_artifact', 'legacy_cell', 'load_manifest', 'load_manifest_roots', 'entry_artifacts',
           'run_manifest', 'run_entry', 'compute_entry', 'compare', 'roots_from_cfg', 'MANIFEST', 'BLOCKING', 'rows_to_qrecs', 'eval_cfg_from',
           'load_pins', 'artifact_ids', 'ECHO_RULES',
           'kitti_legacy_frames', 'vivid_legacy_frames', 'RULES', 'KINDS', 'MANIFEST_STATUSES']
