"""Gate F: plumbing with synthetic (FAKE) matches, per dataset and direction (spec 15.3; CPU).

For every dataset of the config: a few evaluation queries of its first evaluation sequence, each with K = 4
candidates from the real DB list (the same-ts row when the DB holds it, then rows 3-20 m away with a similar
heading, nearest first; Boreas: map-drive rows near the season query). Synthetic Tops for C->L and L->C go through
the REAL chain: match.core.plan_pairs (plan files, shards) -> match.core.run_shard(fake=True) (render.get_depth of
the real scans, FakeMatcher = GT-projected matches with 1 px noise, x16 encoding, spawn PnP pool, chunk store) ->
evaluate.candidates.build_query_records -> evaluate.metrics.table2_cell / table3_rows.

Pass: median rte <= 0.02 m and median rre <= 0.05 deg over the pnp_ok candidates of every (dataset, direction), at
least one pnp_ok pair 3-20 m apart per (dataset, direction), and the legacy L->C inversion moves near pairs by about
2|t| (median ratio in [1.5, 2.5]) so the evaluator would detect it. This is a plumbing test: the fake matches are
built from the same GT tables, so it does not validate them (gates G and GR do).
Runs in its own work root {work}/regress/F/work (plans, store, depth cache), never in the run's store.
"""
from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun import geometry as G

K_SYN = 4
N_QUERIES = 3
BAND_M = (3.0, 20.0)
SETTING = 'F-synth'


def _cfg_for(cfg: A.RunConfig, ds: str, work: Path) -> A.RunConfig:
    roots = dataclasses.replace(cfg.roots, work=str(work), store=None)
    st = A.SettingCfg(SETTING, 'cls', datasets=[ds], directions=['c2l', 'l2c'], match=True)
    c = dataclasses.replace(cfg, run_id=f'{cfg.run_id}_F_{ds}', roots=roots, datasets=[ds],
                            retrieval=dataclasses.replace(cfg.retrieval, settings=[st], K_max=K_SYN, K_eval=[1, K_SYN]),
                            compute=dataclasses.replace(cfg.compute, pnp_workers=2, flush_every=16, shards=1),
                            matching=dataclasses.replace(cfg.matching, pnp_at_match=['cap30']),
                            eval=dataclasses.replace(cfg.eval, pnp_id='cap30'))
    if ds == 'kitti360':
        c = dataclasses.replace(c, kitti360=dataclasses.replace(c.kitti360, seqs=[c.kitti360.seqs[0]]))
    elif ds == 'vivid':
        c = dataclasses.replace(c, vivid=dataclasses.replace(c.vivid, eval_seqs=[c.vivid.eval_seqs[0]]))
    elif ds == 'boreas':
        season = sorted(c.boreas.queries)[0]
        c = dataclasses.replace(c, boreas=dataclasses.replace(c.boreas, queries={season: c.boreas.queries[season]}))
    return c


def _centre(gt: A.GTTable, idx: int) -> Optional[np.ndarray]:
    return gt.T_w_dep[idx][:3, 3] if gt.has_dep[idx] and gt.has_rgb[idx] else None


def _heading_deg(gq: A.GTTable, iq: int, gd: A.GTTable, idb: int) -> float:
    return G.rot_err_deg(gq.T_w_rgb[iq][:3, :3], gd.T_w_dep[idb][:3, :3])


def synthetic_tops(ad: A.DatasetAdapter, seq: str, direction: str) -> Tuple[A.Tops, Dict[str, Any]]:
    ql = getattr(ad, 'queries_for', None)
    qlist = ql(seq, direction) if ql is not None else ad.queries(seq)
    db = ad.db(seq, direction)
    qrefs = qlist.refs()
    pick = np.unique(np.linspace(0, len(qrefs) - 1, min(N_QUERIES, len(qrefs))).round().astype(int))
    gts: Dict[str, A.GTTable] = {}

    def gt(s: str) -> A.GTTable:
        if s not in gts:
            gts[s] = ad.gt_table(s)
        return gts[s]

    db_c = np.array([(_centre(gt(r.seq), r.idx) if _centre(gt(r.seq), r.idx) is not None else [np.nan] * 3)
                     for r in db.refs], np.float64)
    pos = {r: j for j, r in enumerate(db.refs)}
    rows, used_q, band = [], [], 0
    for i in pick:
        q = qrefs[int(i)]
        cq = _centre(gt(q.seq), q.idx)
        if cq is None:
            continue
        dist = np.linalg.norm(db_c - cq, axis=1)
        chosen: List[int] = []
        if q in pos:
            chosen.append(pos[q])
        cand = [j for j in np.argsort(dist) if BAND_M[0] <= dist[j] <= BAND_M[1] and j not in chosen
                and _heading_deg(gt(q.seq), q.idx, gt(db.refs[j].seq), db.refs[j].idx) < 30.0]
        take = cand[: K_SYN - len(chosen)]
        band += len(take)
        chosen += take
        for j in np.argsort(dist):
            if len(chosen) >= K_SYN:
                break
            if j not in chosen and np.isfinite(dist[j]):
                chosen.append(int(j))
        rows.append(chosen[:K_SYN])
        used_q.append(q.idx)
    q2 = A.QueryList(qlist.ds, qlist.seq, A.QueryRule('synthetic_F'), used_q, dict(source=qlist.rule.rule))
    idx = np.asarray(rows, np.int32)
    tops = A.Tops(ad.name, seq, direction, f'synthetic_F_{direction}', q2, db, idx, np.zeros(idx.shape, np.float32),
                  K_SYN, dict(setting=SETTING, labels=[]))
    return tops, dict(queries=len(used_q), band_candidates=band)


def run(cfg: A.RunConfig, datasets: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from lc2rerun import store as S
    from lc2rerun.datasets import get_adapter
    from lc2rerun.evaluate import candidates as C
    from lc2rerun.evaluate import metrics as M
    from lc2rerun.match import core
    base = Path(cfg.roots.work) / 'regress' / 'F' / 'work'
    if base.exists():
        shutil.rmtree(base)                     # the gate's own scratch root (plans and a fake store), rebuilt
    checks: List[Dict[str, Any]] = []
    for ds in (datasets or cfg.datasets):
        c = _cfg_for(cfg, ds, base / ds)
        rec: Dict[str, Any] = dict(id=f'F/{ds}')
        try:
            ad = get_adapter(ds, c)
            seq = ad.sequences('eval')[0]
            tops_by: Dict[str, A.Tops] = {}
            info = {}
            for d in ('c2l', 'l2c'):
                tops_by[d], info[d] = synthetic_tops(ad, seq, d)
            saved = core._load_tops
            core._load_tops = lambda cfg_, ds_, seq_, d_, st_: tops_by[d_]   # noqa: E731 - the plan reads these tops
            try:
                plan_id = core.plan_pairs(c, 1)
            finally:
                core._load_tops = saved
            code = core.run_shard(c, plan_id, 0, 1, fake=True)
            st = S.ChunkStore(S.store_root(c), ds, 'fake')
            per_dir = {}
            ok_all = code == A.EXIT_OK
            for d, tops in tops_by.items():
                qr = C.build_query_records(c, tops, st, 'cap30', ad)
                rte = [x.rte for q in qr for x in q.cands if x.rte is not None]
                rre = [x.rre for q in qr for x in q.cands if x.rre is not None]
                n_pairs = sum(len(q.cands) for q in qr)
                band_ok = [x for q in qr for x in q.cands if x.rte is not None and x.T_gt is not None
                           and BAND_M[0] <= float(np.linalg.norm(x.T_gt[:3, 3])) <= BAND_M[1] + 2]
                inv_ratio = []
                if d == 'l2c':
                    for q in qr:
                        for x in q.cands:
                            if x.rte is None or x.T_gt is None:
                                continue
                            tn = float(np.linalg.norm(x.T_gt[:3, 3]))
                            if tn < BAND_M[0]:
                                continue
                            Ti = G.inv_se3(x.T_gt)
                            inv_ratio.append(float(np.linalg.norm(np.asarray(x.rec.t).reshape(3) - Ti[:3, 3])) / tn)
                cell = M.table2_cell(qr, c.eval, K_SYN)
                t3 = M.table3_rows(qr, c.eval, K_SYN)
                med_t, med_r = (float(np.median(rte)) if rte else None), (float(np.median(rre)) if rre else None)
                ok = (med_t is not None and med_t <= 0.02 and med_r <= 0.05 and len(band_ok) >= 1 and
                      (d != 'l2c' or (inv_ratio and 1.5 <= float(np.median(inv_ratio)) <= 2.5)))
                ok_all = ok_all and bool(ok)
                per_dir[d] = dict(ok=bool(ok), pairs=n_pairs, pnp_ok=len(rte), median_rte_m=med_t, median_rre_deg=med_r,
                                  max_rte_m=max(rte) if rte else None, band_pnp_ok=len(band_ok),
                                  legacy_invert_ratio_median=float(np.median(inv_ratio)) if inv_ratio else None,
                                  table2=dict(n=cell.n, retr=cell.retr, pnp=cell.pnp, n_ret=cell.n_ret),
                                  table3_rows=len(t3), **info[d])
            st.close()
            rec.update(status='pass' if ok_all else 'fail', seq=seq, plan_id=plan_id, run_shard_exit=code,
                       directions=per_dir)
        except Exception as e:  # noqa: BLE001
            import traceback
            rec.update(status='fail', error=repr(e), trace=traceback.format_exc(limit=6))
        checks.append(rec)
    status = 'fail' if any(c['status'] == 'fail' for c in checks) or not checks else 'pass'
    return dict(status=status, checks=checks)


__all__ = ['run', 'synthetic_tops']
