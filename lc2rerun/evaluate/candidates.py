"""QueryRecords from tops + store + GT (spec sections 7 and 13; contract api.candidates_api).

For every query of a Tops list and every candidate rank (all K_max candidates), the candidate gets:
  key      PairKey.for_direction(direction, query, candidate, match cam variant, depth variant by role,
           store.matcher_id) - the key the plan matched
  rec      store.final_record(key, pnp_id): a non-err record, or the err record of a failed_final key (a candidate
           without a pose); a retry-able or absent key is MISSING (MissingPairs, exit 2)
  kf       geometry.kf_dist between the query side and the candidate side (eval.kf_centre)
  same_ts  candidate row == query row (same sequence)
  revisit  |t_query - t_candidate| > eval.revisit_dt_s within one sequence; False across sequences (Boreas map vs
           season: not applicable, reported as such)
  T_gt     geometry.gt_for (T_ab = inv(T_w_a) T_w_b; the legacy L->C inversion only under old:* with l2c_gt inverted);
           cross-session VIVID GT v3: geometry.gt_for_pass with the candidate's database pass (its LiDAR stamp in a
           pass window of the query row); a candidate outside every pass (> 40 m away in the map frame) uses the
           pass nearest in time, and Candidate.gt_pass says which ('<pass>' or 'outside:<pass>')
  rte/rre  geometry.pose_errors of the stored estimate against T_gt (pnp_ok only)
  T_w_q    geometry.query_world(key, query_is_a, DB-side GT pose, R, t)
  plaus    geometry.plausible(R, t, g, bounds) when the acceptance rule needs it (bounds_file)
QueryRecord.T_w_q_gt is the query's own side pose (c2l: T_w_rgb, the query is a; l2c: T_w_dep, the query is b).
Under protocol new (eval.rte_missing 'error') every query and candidate row must have GT; legacy profiles keep
pose-less rows (kf = inf, T_gt None).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lc2rerun import api as A
from lc2rerun import geometry as G

DIRECTION_APPEARANCE: Dict[str, Tuple[str, str]] = {'c2l': ('rgb', 'depth'), 'l2c': ('depth', 'rgb')}


class MissingGTRow(A.ApiError):
    """Under protocol new a query or candidate row without GT is a protocol error (exit 5)."""
    exit_code = A.EXIT_CONFIG


def full_pnp_id(pnp_id: str) -> str:
    return A.PNP_PRESETS[pnp_id].pnp_id() if pnp_id in A.PNP_PRESETS else pnp_id


def load_bounds(cfg: A.RunConfig, ds: str) -> Optional[Dict[str, float]]:
    """Plausibility bounds of a dataset from eval.acceptance.bounds_file: {tilt_deg, height_m, trans_m} at the top
    level, per dataset ({'kitti360': {...}}), or per environment ({'campus': {...}, 'city': {...}})."""
    p = cfg.eval.acceptance.bounds_file
    if not p:
        return None
    blob = json.loads(Path(p).read_text())
    keys = ('tilt_deg', 'height_m', 'trans_m')
    if all(k in blob for k in keys):
        return {k: float(blob[k]) for k in keys}
    for k in (ds, 'kitti' if ds == 'kitti360' else ds):
        if isinstance(blob.get(k), Mapping) and all(x in blob[k] for x in keys):
            return {x: float(blob[k][x]) for x in keys}
    if isinstance(blob.get('bounds'), Mapping):
        return {k: float(blob['bounds'][k]) for k in keys}
    raise A.ConfigError(f'{p}: no plausibility bounds for {ds} (need {keys})')


def _labels(cfg: A.RunConfig, tops: A.Tops, adapter: A.DatasetAdapter) -> Tuple[str, ...]:
    labels = set(tops.meta.get('labels') or ())
    if tops.direction == 'l2c':
        dv = adapter.depth_variant(tops.queries.seq, 'query')
        if dv.poses == 'gt_upper_bound':
            labels.add('upper_bound')
    return tuple(sorted(labels))


def build_query_records(cfg: A.RunConfig, tops: A.Tops, store: A.MatchStore, pnp_id: str,
                        adapter: A.DatasetAdapter) -> List[A.QueryRecord]:
    """Attach records, keyframe distances, same_ts, revisit, T_gt, rte/rre and T_w_q to every candidate of
    every query. Raises MissingPairs if any needed record is absent (failed_final keys become candidates
    without a pose). Under protocol new every query and candidate row must have GT (rte_missing = 'error')."""
    direction = tops.direction
    if direction not in DIRECTION_APPEARANCE:
        raise A.ConfigError(f'build_query_records: matched directions are c2l/l2c, got {direction!r}')
    q_app, d_app = DIRECTION_APPEARANCE[direction]
    query_is_a = direction == 'c2l'
    strict = cfg.eval.rte_missing == 'error'
    pid = full_pnp_id(pnp_id)
    mid = store.matcher_id
    gts: Dict[str, A.GTTable] = {}
    tabs: Dict[str, A.FrameTable] = {}
    cam_ids: Dict[str, str] = {}
    dep_ids: Dict[Tuple[str, str], str] = {}

    def gt(seq: str) -> A.GTTable:
        if seq not in gts:
            gts[seq] = adapter.gt_table(seq)
        return gts[seq]

    def tab(seq: str) -> A.FrameTable:
        if seq not in tabs:
            tabs[seq] = adapter.frame_table(seq)
        return tabs[seq]

    def cam(ref: A.FrameRef, role: str) -> str:
        if ref.seq not in cam_ids:
            cam_ids[ref.seq] = adapter.cam_variant(ref.seq, 'match').id()
        return cam_ids[ref.seq]

    def dep(ref: A.FrameRef, role: str) -> str:
        if (ref.seq, role) not in dep_ids:
            dep_ids[(ref.seq, role)] = adapter.depth_variant(ref.seq, role).id()
        return dep_ids[(ref.seq, role)]

    acc_rule = cfg.eval.acceptance.rule
    bounds = load_bounds(cfg, tops.ds) if acc_rule in ('plaus', 'both') else None
    g_vec: Dict[str, np.ndarray] = {}
    labels = _labels(cfg, tops, adapter)
    final = getattr(store, 'final_record', None)
    missing: List[str] = []
    no_gt: List[str] = []
    out: List[A.QueryRecord] = []
    for qi, q in enumerate(tops.queries.refs()):
        gq = gt(q.seq)
        q_side = A.SideRef(q, q_app, cam(q, 'query') if q_app == 'rgb' else dep(q, 'query'))
        try:
            T_w_q_gt = G.side_pose(gq, q_side, not query_is_a)
        except KeyError:
            T_w_q_gt = None
            if strict:
                no_gt.append(q.id())
        t_q = tab(q.seq).frames[q.idx].t_ref
        cands: List[A.Candidate] = []
        for j, c in enumerate(tops.cands(qi)):
            key = A.PairKey.for_direction(direction, q, c, cam, dep, mid)
            ks = key.key_str()
            rec = final(ks, pid) if final is not None else store.record(ks, pid)
            if rec is None:
                missing.append(ks)
                continue
            gc = gt(c.seq)
            c_side = key.b if query_is_a else key.a          # c2l: candidate depth on b; l2c: candidate RGB on a
            gt_pass = None
            try:
                kf, gt_pass = G.kf_dist_pass(q_side, c_side, gq, gc, cfg.eval.kf_centre)
            except KeyError:
                if strict:
                    no_gt.append(c.id())
                kf = float('inf')
            gt_a, gt_b = (gq, gc) if query_is_a else (gc, gq)
            try:
                # cross-session GT v3: the candidate's own database pass; a candidate outside every pass of the
                # query row (> 40 m away in the map frame) is measured with the pass nearest in time and labelled
                T_gt, gt_pass = G.gt_for_pass(cfg, key, direction, gt_a, gt_b, allow_outside=True)
            except KeyError:
                T_gt = None
                if strict:
                    no_gt.append(f'{q.id()}~{c.id()}')
            rte = rre = None
            T_w_q = None
            plaus = None
            if rec.pnp_ok and not rec.err and rec.R is not None:
                R, t = np.asarray(rec.R, np.float64), np.asarray(rec.t, np.float64).reshape(3)
                if T_gt is not None:
                    rte, rre = G.pose_errors(R, t, T_gt)
                try:
                    T_w_q = G.query_world(key, query_is_a, G.db_side_pose(key, query_is_a, gc), R, t)
                except KeyError:
                    T_w_q = None
                if bounds is not None:
                    if q.seq not in g_vec:
                        g_vec[q.seq] = np.asarray(adapter.mounting_vertical(q.seq), np.float64)
                    plaus = bool(G.plausible(R, t, g_vec[q.seq], bounds))
            same_seq = c.seq == q.seq
            revisit = bool(same_seq and abs(tab(c.seq).frames[c.idx].t_ref - t_q) > cfg.eval.revisit_dt_s)
            cands.append(A.Candidate(rank=j + 1, ref=c, key=ks, rec=rec, kf=float(kf), same_ts=(c == q),
                                     revisit=revisit, T_gt=T_gt, rte=rte, rre=rre, T_w_q=T_w_q, plaus=plaus,
                                     gt_pass=gt_pass))
        out.append(A.QueryRecord(cfg.run_id, tops.ds, tops.queries.seq, direction, tops.setting_id, pid, q, cands,
                                 T_w_q_gt=T_w_q_gt, labels=labels))
    if missing:
        raise A.MissingPairs(missing, f'{tops.ds}/{tops.seq}/{direction}/{tops.meta.get("setting", tops.setting_id)} '
                                      f'(store {mid}, pnp {pid})')
    if no_gt:
        raise MissingGTRow(f'{len(no_gt)} query/candidate rows without GT under protocol new, e.g. {no_gt[:4]}')
    return out


def chunks_used(qrecs: Sequence[A.QueryRecord]) -> List[str]:
    return sorted({c.rec.chunk for q in qrecs for c in q.cands if c.rec is not None and c.rec.chunk})


__all__ = ['build_query_records', 'load_bounds', 'full_pnp_id', 'chunks_used', 'MissingGTRow']
