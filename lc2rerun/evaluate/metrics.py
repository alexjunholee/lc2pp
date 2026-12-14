"""Table II / III / V cells, retrieval-only rows, extras and the K sweep (spec section 13; contract api.metrics_api).

Every function takes the QueryRecords of ONE (run_id, ds, direction, setting, pnp_id) family, so Tables II and III
are computed from the same records by construction. Percentages are unrounded (report.py rounds for printing).

Definitions (protocol new; the legacy switches are the EvalCfg values that config.validate allows only under
protocol old:*):
  Retr.@d    over all queries: [kf(rank 1) < d]                   retr_criterion 'keyframe'
             legacy 'glob': rank-1 PnP pose rte < d and rre < 20 deg (d = 5) / 45 deg (d = 25)
  +PnP@d     over all queries: [kf(selected) < d], fallback per eval.fallback ('none' counts as wrong)
             legacy 'rte_only': selected pnp_ok and rte < d (no rotation term)
  +Verif.@d  precision among returned queries (selected pnp_ok and accepted) by verif_correct:
             'keyframe' kf(selected) < d, or 'pose' rte < d and rre < pose_ok[1]; None ('--') when nothing returns
  Table III  per s_min: N_v (selected_pnp_ok | legacy own_gt / all_queries), # returned at s_min (acceptance rule
             with its threshold replaced by s_min), P = correct / #, R_v = correct / N_v, F1 from unrounded P, R_v
             (legacy f1_from_rounded rounds both to one decimal first); correct by table3_correct: 'pose' =
             rte < pose_ok[0] and rre < pose_ok[1] (pose_ok[1] None = legacy rte-only), legacy 'keyframe' =
             kf(selected) < pose_ok[0] (the printed VIVID cells: GPS keyframe < 5 m). With legacy N_v own_gt, # and
             correct count only returned queries whose own frame has GT (rule_table3_vivid: the N_v population).
  rte_missing  a selected pose without GT (rte None): 'error' (protocol new), legacy 'count_correct' (counted as a
             correct pose, as the VIVID zero-shot summaries did with RTE = -1) or 'drop' (left out of that cell's
             denominator).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun.evaluate import select_accept as SA

GLOB_RRE_DEG: Dict[float, float] = {5.0: 20.0, 25.0: 45.0}   # train_and_eval_kitti_seq.py 'glob' (legacy Retr.)
DIRECTION_APPEARANCE: Dict[str, Tuple[str, str]] = {        # (query side, DB side) appearance per direction
    'c2l': ('rgb', 'depth'), 'l2c': ('depth', 'rgb'), 'c2c': ('rgb', 'rgb'), 'l2l': ('depth', 'depth')}


class MissingGT(A.ApiError):
    """A selected pose has no ground truth while eval.rte_missing == 'error' (protocol new)."""
    exit_code = A.EXIT_CONFIG


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Per-query evaluation
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class QEval:
    """One query under one (K, selection, fallback, acceptance)."""
    q: A.QueryRecord
    sel: A.Selection
    c: Optional[A.Candidate]        # selected candidate (None: nothing selected)
    r1: Optional[A.Candidate]       # rank-1 candidate

    @property
    def pnp_ok(self) -> bool:
        return self.c is not None and SA.has_pose(self.c)

    @property
    def returned(self) -> bool:
        return bool(self.sel.accepted) and self.pnp_ok


def _finite(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(float(x))


def kf_ok(c: Optional[A.Candidate], d: float) -> bool:
    return c is not None and _finite(c.kf) and float(c.kf) < d


def _rte_test(c: A.Candidate, ok_fn, policy: str) -> Optional[bool]:
    """Outcome of an rte-based test on a candidate with a pose: True/False, or None = drop from the denominator."""
    if c.rte is None or not _finite(c.rte):
        if policy == 'count_correct':
            return True
        if policy == 'drop':
            return None
        raise MissingGT(f'{c.key}: selected pose has no ground truth (eval.rte_missing = {policy!r})')
    return bool(ok_fn(float(c.rte), None if c.rre is None else float(c.rre)))


def pose_correct(c: Optional[A.Candidate], thr: Sequence[Optional[float]], policy: str = 'error') -> Optional[bool]:
    """rte < thr[0] and (thr[1] is None or rre < thr[1]) for a candidate with a pose; False without one."""
    if c is None or not SA.has_pose(c):
        return False
    t_m, r_deg = float(thr[0]), (None if thr[1] is None else float(thr[1]))
    return _rte_test(c, lambda rte, rre: rte < t_m and (r_deg is None or (rre is not None and rre < r_deg)), policy)


def evaluate_query(q: A.QueryRecord, ecfg: A.EvalCfg, K: int, acc: Optional[A.AcceptCfg] = None,
                   g: Optional[np.ndarray] = None, bounds: Optional[Mapping[str, float]] = None) -> QEval:
    if len(q.cands) < K:
        raise ValueError(f'{q.query.id()} {q.direction}: {len(q.cands)} candidates < K = {K} (K must be <= K_max)')
    sel = SA.decide(q.cands, K, ecfg, g, bounds, acc)
    return QEval(q, sel, SA.selected(q.cands, sel), q.cands[0] if q.cands else None)


def evaluate_all(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, K: int,
                 acc: Optional[A.AcceptCfg] = None) -> List[QEval]:
    _check_family(qrecs)
    return [evaluate_query(q, ecfg, K, acc) for q in qrecs]


def _check_family(qrecs: Sequence[A.QueryRecord]) -> None:
    if not qrecs:
        raise ValueError('no query records')
    fam = {(q.run_id, q.ds, q.direction, q.setting_id, q.pnp_id) for q in qrecs}
    if len(fam) != 1:
        raise ValueError(f'query records mix runs/directions/settings/pnp ids: {sorted(fam)[:4]}')


def _pct(num: int, den: int) -> Optional[float]:
    return 100.0 * num / den if den else None


def _count(outcomes: Iterable[Optional[bool]]) -> Tuple[int, int]:
    """(correct, denominator) with None = dropped."""
    num = den = 0
    for o in outcomes:
        if o is None:
            continue
        den += 1
        num += bool(o)
    return num, den


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Criteria
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def retr_outcome(e: QEval, d: float, ecfg: A.EvalCfg) -> Optional[bool]:
    if ecfg.retr_criterion == 'keyframe':
        return kf_ok(e.r1, d)
    if ecfg.retr_criterion == 'glob':
        if d not in GLOB_RRE_DEG:
            raise ValueError(f"legacy 'glob' Retr. is defined at {sorted(GLOB_RRE_DEG)} m only, not {d}")
        return pose_correct(e.r1, (d, GLOB_RRE_DEG[d]), ecfg.rte_missing)
    raise ValueError(f'unknown retr_criterion {ecfg.retr_criterion!r}')


def pnp_outcome(e: QEval, d: float, ecfg: A.EvalCfg) -> Optional[bool]:
    if ecfg.pnp_criterion == 'keyframe':
        return kf_ok(e.c, d)
    if ecfg.pnp_criterion == 'rte_only':
        return pose_correct(e.c, (d, None), ecfg.rte_missing)
    raise ValueError(f'unknown pnp_criterion {ecfg.pnp_criterion!r}')


def verif_outcome(e: QEval, d: float, ecfg: A.EvalCfg) -> Optional[bool]:
    if ecfg.verif_correct == 'keyframe':
        return kf_ok(e.c, d)
    if ecfg.verif_correct == 'pose':
        return pose_correct(e.c, (d, ecfg.pose_ok[1]), ecfg.rte_missing)
    raise ValueError(f'unknown verif_correct {ecfg.verif_correct!r}')


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Table II / V
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _table2_from_evals(ev: Sequence[QEval], ecfg: A.EvalCfg, K: int, ds_m: Sequence[float]) -> A.Table2Cell:
    n = len(ev)
    ret = [e for e in ev if e.returned]
    retr, pnp, verif, counts = {}, {}, {}, {}
    for d in ds_m:
        d = float(d)
        rn, rd = _count(retr_outcome(e, d, ecfg) for e in ev)
        pn, pd = _count(pnp_outcome(e, d, ecfg) for e in ev)
        vn, vd = _count(verif_outcome(e, d, ecfg) for e in ret)
        retr[d], pnp[d], verif[d] = _pct(rn, rd), _pct(pn, pd), _pct(vn, vd)
        counts[f'{d:g}'] = dict(retr=[rn, rd], pnp=[pn, pd], verif=[vn, vd])
    q0 = ev[0].q
    meta = dict(K=K, selection=ecfg.selection, fallback=ecfg.fallback, acceptance=ecfg.acceptance.rule,
                s_min=ecfg.acceptance.s_min, rho_min=ecfg.acceptance.rho_min, kf_centre=ecfg.kf_centre,
                retr_criterion=ecfg.retr_criterion, pnp_criterion=ecfg.pnp_criterion,
                verif_correct=ecfg.verif_correct, pnp_id=q0.pnp_id, run_id=q0.run_id, ds=q0.ds,
                seqs=sorted({e.q.seq for e in ev}), direction=q0.direction, setting_id=q0.setting_id,
                counts=counts, n_selected_pnp_ok=sum(e.pnp_ok for e in ev),
                n_fallback=sum(bool(e.sel.fallback_used) for e in ev),
                n_unselected=sum(e.sel.index is None for e in ev),
                same_ts_selected=sum(bool(e.c is not None and e.c.same_ts) for e in ev),
                same_ts_returned=sum(bool(e.c.same_ts) for e in ret),
                labels=sorted({lb for e in ev for lb in e.q.labels}))
    return A.Table2Cell(n=n, retr=retr, pnp=pnp, n_ret=len(ret), verif=verif, meta=meta)


def table2_cell(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, K: int) -> A.Table2Cell:
    """metrics.py: Retr.@d over all queries = [kf(rank 1) < d]; +PnP@d over all queries = [kf(selected) < d]
    with the fallback; +Verif.@d = precision among returned (selected pnp_ok and accepted) by verif_correct."""
    return _table2_from_evals(evaluate_all(qrecs, ecfg, K), ecfg, K, ecfg.kf_m)


def table5_cell(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, K: int) -> A.Table5Cell:
    """Table V cell: Retr.@5, +PnP@5 and +Verif. P(n) at the configured acceptance (s >= 0.20)."""
    cell = _table2_from_evals(evaluate_all(qrecs, ecfg, K), ecfg, K, [5.0])
    return A.Table5Cell(n=cell.n, retr5=cell.retr[5.0], pnp5=cell.pnp[5.0], n_ret=cell.n_ret, verif5=cell.verif[5.0])


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Table III
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def f1(P: Optional[float], R: Optional[float], from_rounded: bool = False) -> Optional[float]:
    if P is None or R is None:
        return None
    if from_rounded:
        P, R = round(P, 1), round(R, 1)
    return 2 * P * R / (P + R) if P + R > 0 else 0.0


def table3_outcome(e: QEval, ecfg: A.EvalCfg) -> Optional[bool]:
    """Table III correctness of one query's selected candidate (None = dropped from the denominator)."""
    crit = getattr(ecfg, 'table3_correct', 'pose')
    if crit == 'pose':
        return pose_correct(e.c, ecfg.pose_ok, ecfg.rte_missing)
    if crit == 'keyframe':
        return kf_ok(e.c, float(ecfg.pose_ok[0]))
    raise ValueError(f'unknown table3_correct {crit!r}')


def _in_table3_population(e: QEval, ecfg: A.EvalCfg) -> bool:
    """Legacy N_v own_gt: the Table III population is the queries whose own frame has GT."""
    return ecfg.table3_nv != 'own_gt' or e.q.T_w_q_gt is not None


def n_valid_queries(ev: Sequence[QEval], ecfg: A.EvalCfg) -> int:
    if ecfg.table3_nv == 'selected_pnp_ok':
        return sum(e.pnp_ok for e in ev)
    if ecfg.table3_nv == 'own_gt':
        return sum(e.q.T_w_q_gt is not None for e in ev)
    if ecfg.table3_nv == 'all_queries':
        return len(ev)
    raise ValueError(f'unknown table3_nv {ecfg.table3_nv!r}')


def table3_rows(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, K: int) -> List[A.Table3Row]:
    """metrics.py: N_v = queries whose selected candidate has pnp_ok; # = returned at s >= s_min;
    P = correct / # with correct = rte < pose_ok[0] and rre < pose_ok[1] (eval.table3_correct; legacy keyframe =
    kf(selected) < pose_ok[0]); R_v = correct / N_v; F1 unrounded."""
    _check_family(qrecs)
    sel_ev = evaluate_all(qrecs, ecfg, K)            # selection does not depend on the threshold
    n_v = n_valid_queries(sel_ev, ecfg)
    rows = []
    for s_min in ecfg.table3_smin:
        acc = SA.with_threshold(ecfg.acceptance, s_min)
        ev = [QEval(e.q, _with_accept(e, acc, K), e.c, e.r1) for e in sel_ev]
        ret = [e for e in ev if e.returned and _in_table3_population(e, ecfg)]
        outcomes = [table3_outcome(e, ecfg) for e in ret]
        kept = [e for e, o in zip(ret, outcomes) if o is not None]
        n_ret = len(kept)
        correct = sum(bool(o) for o in outcomes if o is not None)
        P, R = _pct(correct, n_ret), _pct(correct, n_v)
        rtes = [float(e.c.rte) for e in kept if _finite(e.c.rte)]
        rres = [float(e.c.rre) for e in kept if _finite(e.c.rre)]
        rows.append(A.Table3Row(s_min=float(s_min), n_v=n_v, n_ret=n_ret, P=P, R_v=R,
                                F1=f1(P, R, ecfg.f1_from_rounded),
                                mean_rte=float(np.mean(rtes)) if rtes else None,
                                mean_rre=float(np.mean(rres)) if rres else None))
    return rows


def _with_accept(e: QEval, acc: A.AcceptCfg, K: int) -> A.Selection:
    import dataclasses
    ok = SA.accept(e.sel, list(e.q.cands[:K]), acc, None, None)
    return dataclasses.replace(e.sel, accepted=bool(ok))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Retrieval-only rows
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def retrieval_from_dists(dist: np.ndarray, kf_m: Sequence[float], Ks: Sequence[int]) -> A.RetrCell:
    """dist[i, j] = keyframe distance of query i to its rank-j candidate (inf where undefined)."""
    dist = np.asarray(dist, np.float64)
    if dist.ndim != 2 or len(dist) == 0:
        raise ValueError(f'distance matrix must be [Nq, K] with Nq > 0, got {dist.shape}')
    if max(Ks) > dist.shape[1]:
        raise ValueError(f'K = {max(Ks)} exceeds the {dist.shape[1]} stored candidates')
    n = len(dist)
    acc1 = {float(d): 100.0 * float(np.mean(dist[:, 0] < d)) for d in kf_m}
    rec = {(int(k), float(d)): 100.0 * float(np.mean((dist[:, :k] < d).any(1))) for k in Ks for d in kf_m}
    return A.RetrCell(n=n, acc1=acc1, recall_k=rec)


def tops_distances(tops: A.Tops, adapter: A.DatasetAdapter, ecfg: A.EvalCfg, K: Optional[int] = None) -> np.ndarray:
    """Keyframe distances [Nq, K] of a Tops list through geometry.kf_dist (eval.kf_centre). A row without GT is
    an error under rte_missing 'error' (protocol new) and an incorrect (inf) candidate otherwise."""
    from lc2rerun import geometry
    k = tops.K_max if K is None else int(K)
    if tops.direction not in DIRECTION_APPEARANCE:
        raise ValueError(f'unknown direction {tops.direction!r}')
    q_app, d_app = DIRECTION_APPEARANCE[tops.direction]
    gts: Dict[str, A.GTTable] = {}

    def gt(seq: str) -> A.GTTable:
        if seq not in gts:
            gts[seq] = adapter.gt_table(seq)
        return gts[seq]

    out = np.full((len(tops.queries.idx), k), np.inf)
    for i, qref in enumerate(tops.queries.refs()):
        qs = A.SideRef(qref, q_app, 'retrieval')
        for j, dref in enumerate(tops.cands(i, k)):
            try:
                out[i, j] = geometry.kf_dist(qs, A.SideRef(dref, d_app, 'retrieval'), gt(qref.seq), gt(dref.seq),
                                             ecfg.kf_centre)
            except KeyError:
                if ecfg.rte_missing == 'error':
                    raise MissingGT(f'{qref.id()} / {dref.id()}: no GT pose for the keyframe distance')
    return out


def retrieval_cell(tops: A.Tops, adapter: A.DatasetAdapter, ecfg: A.EvalCfg, Ks: Sequence[int]) -> A.RetrCell:
    """metrics.py: retrieval-only rows (baselines, Boreas C row, CLS-vs-VLAD sentence)."""
    Ks = sorted({int(k) for k in Ks})
    if Ks[-1] > tops.K_max:
        raise ValueError(f'K = {Ks[-1]} exceeds K_max = {tops.K_max} of the stored tops')
    return retrieval_from_dists(tops_distances(tops, adapter, ecfg, Ks[-1]), ecfg.kf_m, Ks)


def retrieval_from_qrecs(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, Ks: Sequence[int]) -> A.RetrCell:
    """Acc@1 / top-K recall from the candidates' keyframe distances (matched settings)."""
    Ks = sorted({int(k) for k in Ks})
    dist = np.array([[c.kf if _finite(c.kf) else np.inf for c in q.cands[:Ks[-1]]] for q in qrecs], np.float64)
    return retrieval_from_dists(dist, ecfg.kf_m, Ks)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Extras and K sweep
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def k_sweep(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, Ks: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Retr./+PnP/+Verif. for every prefix K in Ks (K <= K_max; K = 1 equals Retr. under fallback rank1)."""
    out: Dict[int, Dict[str, Any]] = {}
    for k in sorted({int(k) for k in Ks}):
        cell = table2_cell(qrecs, ecfg, k)
        out[k] = dict(n=cell.n, retr=cell.retr, pnp=cell.pnp, n_ret=cell.n_ret, verif=cell.verif,
                      counts=cell.meta['counts'])
    return out


def extras(qrecs: Sequence[A.QueryRecord], ecfg: A.EvalCfg, K: int) -> Dict[str, Any]:
    """metrics.py: top-K recall@d, all-query success at success_levels, coverage, mean RTE/RRE of returned,
    rejected-among-pose-correct, same_ts selected/returned fraction, revisit counts, s-vs-eta disagreement,
    K sweep over prefixes K <= K_max."""
    ev = evaluate_all(qrecs, ecfg, K)
    n = len(ev)
    ret = [e for e in ev if e.returned]
    out: Dict[str, Any] = dict(n=n, n_ret=len(ret), coverage=len(ret) / n, K=K)
    out['topk_recall'] = {f'{d:g}': _pct(sum(any(kf_ok(c, d) for c in e.q.cands[:K]) for e in ev), n)
                          for d in ecfg.kf_m}
    succ = {}
    for t_m, r_deg in ecfg.success_levels:
        num, den = _count(pose_correct(e.c, (t_m, r_deg), ecfg.rte_missing) for e in ev)
        succ[f'{t_m:g}m_{r_deg:g}deg'] = dict(pct=_pct(num, den), correct=num, den=den)
    out['success_all'] = succ
    rt = [float(e.c.rte) for e in ret if _finite(e.c.rte)]
    rr = [float(e.c.rre) for e in ret if _finite(e.c.rre)]
    out['returned_rte'] = dict(mean=float(np.mean(rt)) if rt else None, median=float(np.median(rt)) if rt else None)
    out['returned_rre'] = dict(mean=float(np.mean(rr)) if rr else None, median=float(np.median(rr)) if rr else None)
    pose = [table3_outcome(e, ecfg) if _in_table3_population(e, ecfg) else None for e in ev]
    out['pose_ok_all'] = sum(bool(p) for p in pose if p is not None)
    out['pose_ok_criterion'] = getattr(ecfg, 'table3_correct', 'pose')
    out['rejected_among_pose_ok'] = sum(bool(p) and not e.returned for e, p in zip(ev, pose) if p is not None)
    st_sel = sum(bool(e.c is not None and e.c.same_ts) for e in ev)
    st_ret = sum(bool(e.c.same_ts) for e in ret)
    out['same_ts'] = dict(selected=st_sel, selected_frac=st_sel / n, returned=st_ret,
                          returned_frac=(st_ret / len(ret)) if ret else None)
    out['revisit'] = dict(selected=sum(bool(e.c is not None and e.c.revisit) for e in ev),
                          returned=sum(bool(e.c.revisit) for e in ret))
    alt = 'argmax_eta' if ecfg.selection == 'argmax_s' else 'argmax_s'
    diff = 0
    for e in ev:
        other = SA.select(e.q.cands, K, alt, ecfg.fallback)
        diff += other.index != e.sel.index
    out['selection_disagreement'] = dict(other_rule=alt, n=diff, frac=diff / n)
    out['fallback_used'] = sum(bool(e.sel.fallback_used) for e in ev)
    out['depth_valid_fraction'] = _depth_valid(ev, K)
    out['k_sweep'] = k_sweep(qrecs, ecfg, [k for k in sorted({1, 5, 10, K}) if k <= K])
    return out


def _depth_valid(ev: Sequence[QEval], K: int) -> Dict[str, Optional[float]]:
    sel = [(e.c.rec.n_valid, e.c.rec.n_matches) for e in ev
           if e.c is not None and e.c.rec is not None and e.c.rec.n_matches > 0]
    allc = [(c.rec.n_valid, c.rec.n_matches) for e in ev for c in e.q.cands[:K]
            if c.rec is not None and c.rec.n_matches > 0]

    def mean_ratio(xs):
        return float(np.mean([v / m for v, m in xs])) if xs else None

    def pooled(xs):
        return float(sum(v for v, _ in xs) / sum(m for _, m in xs)) if xs else None

    return dict(selected_mean=mean_ratio(sel), selected_pooled=pooled(sel), all_mean=mean_ratio(allc),
                all_pooled=pooled(allc))


__all__ = ['table2_cell', 'table3_rows', 'table5_cell', 'retrieval_cell', 'extras', 'k_sweep', 'f1',
           'retrieval_from_dists', 'retrieval_from_qrecs', 'tops_distances', 'evaluate_query', 'evaluate_all',
           'pose_correct', 'kf_ok', 'table3_outcome', 'QEval', 'MissingGT', 'GLOB_RRE_DEG', 'DIRECTION_APPEARANCE']
