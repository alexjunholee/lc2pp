"""Synthetic GT tests of evaluate/candidates.py (CPU, no data): the T_ab convention for both directions, the legacy
L->C inversion, keyframe distance, same-ts / revisit flags, world pose of the query, missing pairs and missing GT.

    cd ~/ws_xloc/lc2pp/rerun_20261017 && CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m pytest -q tests/test_candidates.py
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lc2rerun import api as A  # noqa: E402
from lc2rerun import geometry as G  # noqa: E402
from lc2rerun.evaluate import candidates as C  # noqa: E402
from lc2rerun.evaluate import metrics as M  # noqa: E402

DS, SEQ = 'kitti360', '0003'
CAM = A.CamVariant(DS, 'image_00_rect', (64, 48))
DEP = A.DepthVariant(DS, 's1', 'toy', (64, 48))


def _rot(yaw_deg):
    a = np.radians(yaw_deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


class ToyAdapter:
    """20 rows on a straight road (camera z forward), 1 s apart; row 19 revisits row 0 (t + 100 s)."""
    name = DS

    def __init__(self, missing_gt=()):
        n = 20
        T = np.zeros((n, 4, 4))
        for i in range(n):
            T[i] = G.se3(_rot(3.0 * i), [0.3 * i, 0.0, 2.0 * i])
        T[19] = G.se3(_rot(1.0), [0.1, 0.0, 0.5])          # back near row 0
        has = np.ones(n, bool)
        for i in missing_gt:
            has[i] = False
            T[i] = np.nan
        self.gt = A.GTTable(DS, SEQ, 'toy', 'toy:world', T.copy(), T.copy(), has.copy(), has.copy())
        self.ft = A.FrameTable(DS, SEQ, [A.Frame(i, float(i) + (100.0 if i == 19 else 0.0), None, None, None, None,
                                                 bool(has[i]), bool(has[i])) for i in range(n)], {})

    def frame_table(self, seq):
        return self.ft

    def gt_table(self, seq):
        return self.gt

    def cam_variant(self, seq, purpose):
        return CAM

    def depth_variant(self, seq, role):
        return DEP

    def mounting_vertical(self, seq):
        return np.array([0.0, -1.0, 0.0])


class MemStore:
    matcher_id = 'fake'

    def __init__(self):
        self.recs = {}

    def final_record(self, key, pnp_id):
        return self.recs.get(key)


def _tops(direction, queries, cands):
    ql = A.QueryList(DS, SEQ, A.QueryRule('eval_block'), list(queries))
    db = A.DbList(DS, [A.FrameRef(DS, SEQ, i) for i in range(20)], {})
    idx = np.asarray(cands, np.int32)
    return A.Tops(DS, SEQ, direction, 'toy', ql, db, idx, np.zeros(idx.shape, np.float32), idx.shape[1], {})


def _fill(store, ad, tops, noise_t=0.0, legacy_truth=False):
    """PairRecords whose estimate is the true T_ab (+ noise) of every planned key."""
    q_is_a = tops.direction == 'c2l'
    for qi, q in enumerate(tops.queries.refs()):
        for c in tops.cands(qi):
            k = A.PairKey.for_direction(tops.direction, q, c, lambda r, role: CAM.id(), lambda r, role: DEP.id(), 'fake')
            a, b = (q, c) if q_is_a else (c, q)
            T = np.linalg.inv(ad.gt.T_w_rgb[a.idx]) @ ad.gt.T_w_dep[b.idx]
            t = T[:3, 3] + noise_t
            store.recs[k.key_str()] = A.PairRecord(k.key_str(), 'p', True, 500, 600, 0.8, 1000, 0.9, 1.0, 0.9, 0.8,
                                                   R=T[:3, :3].copy(), t=t)


def cfg(protocol='new', **ev):
    c = A.RunConfig(run_id='t_cand', protocol=protocol)
    return dataclasses.replace(c, eval=dataclasses.replace(c.eval, **ev)) if ev else c


@pytest.mark.parametrize('direction', ['c2l', 'l2c'])
def test_gt_convention_and_errors(direction):
    ad, st = ToyAdapter(), MemStore()
    tops = _tops(direction, [5, 10], [[5, 7, 3], [10, 12, 19]])
    _fill(st, ad, tops)
    qr = C.build_query_records(cfg(), tops, st, 'cap30', ad)
    for q in qr:
        for c in q.cands:
            a, b = (q.query, c.ref) if direction == 'c2l' else (c.ref, q.query)
            ref = np.linalg.inv(ad.gt.T_w_rgb[a.idx]) @ ad.gt.T_w_dep[b.idx]      # T_ab = inv(T_w_a) @ T_w_b
            assert np.allclose(c.T_gt, ref, atol=1e-12)
            assert c.rte < 1e-9 and c.rre < 1e-4          # arccos near 1: ~1e-6 deg of rounding
            kf = np.linalg.norm(ad.gt.T_w_dep[q.query.idx][:3, 3] - ad.gt.T_w_dep[c.ref.idx][:3, 3])
            assert abs(c.kf - kf) < 1e-9
            assert c.same_ts == (c.ref == q.query)
            assert np.allclose(c.T_w_q, q.T_w_q_gt, atol=1e-9)       # exact estimate -> the query's own GT pose
        assert q.cands[0].same_ts and q.pnp_id == A.PNP_PRESETS['cap30'].pnp_id()
    assert qr[1].cands[2].revisit and not qr[1].cands[1].revisit       # row 19 is 100 s later
    cell = M.table2_cell(qr, cfg().eval, 3)
    assert cell.n == 2 and cell.n_ret == 2 and cell.retr[5.0] == 100.0


def test_noise_shows_in_rte():
    ad, st = ToyAdapter(), MemStore()
    tops = _tops('c2l', [8], [[9, 8, 6]])
    _fill(st, ad, tops, noise_t=np.array([0.3, 0.0, 0.4]))
    qr = C.build_query_records(cfg(), tops, st, 'cap30', ad)
    assert all(abs(c.rte - 0.5) < 1e-9 for c in qr[0].cands)


def test_legacy_inversion_only_old_and_l2c():
    ad, st = ToyAdapter(), MemStore()
    for d in ('c2l', 'l2c'):
        tops = _tops(d, [10], [[12, 14, 8]])
        _fill(st, ad, tops)
        old = C.build_query_records(cfg('old:kitti_zs_confhi', l2c_gt='inverted'), tops, st, 'cap30', ad)
        for c in old[0].cands:
            if d == 'c2l':
                assert c.rte < 1e-9                                      # C->L was always correct
            else:
                tn = np.linalg.norm(c.T_gt[:3, 3])
                assert abs(c.rte / tn - 2.0) < 0.15                     # the old bug: about 2|t| on near pairs
        with pytest.raises(A.ConfigError):
            C.build_query_records(cfg('new', l2c_gt='inverted'), tops, st, 'cap30', ad)


def test_missing_pairs_and_missing_gt():
    ad, st = ToyAdapter(), MemStore()
    tops = _tops('c2l', [5], [[5, 6, 7]])
    _fill(st, ad, tops)
    st.recs.pop(next(iter(st.recs)))
    with pytest.raises(A.MissingPairs):
        C.build_query_records(cfg(), tops, st, 'cap30', ad)
    ad2, st2 = ToyAdapter(missing_gt=(6,)), MemStore()
    tops2 = _tops('c2l', [5], [[5, 4, 7]])
    _fill(st2, ad2, tops2)
    tops3 = _tops('c2l', [5], [[5, 6, 7]])
    # candidate 6 has no GT: protocol new refuses, a legacy profile keeps it as an inf-distance candidate
    k6 = A.PairKey.for_direction('c2l', A.FrameRef(DS, SEQ, 5), A.FrameRef(DS, SEQ, 6), lambda r, role: CAM.id(),
                                 lambda r, role: DEP.id(), 'fake').key_str()
    st2.recs[k6] = A.PairRecord(k6, 'p', True, 10, 20, 0.5, 100, 0.9, 1.0, 0.9, 0.5, R=np.eye(3), t=np.zeros(3))
    with pytest.raises(C.MissingGTRow):
        C.build_query_records(cfg(), tops3, st2, 'cap30', ad2)
    qr = C.build_query_records(cfg('old:kitti_zs_confhi', rte_missing='drop'), tops3, st2, 'cap30', ad2)
    c6 = qr[0].cands[1]
    assert c6.T_gt is None and c6.rte is None and not np.isfinite(c6.kf)


def test_failed_final_is_a_candidate_without_pose():
    ad, st = ToyAdapter(), MemStore()
    tops = _tops('c2l', [5], [[5, 6, 7]])
    _fill(st, ad, tops)
    k = next(iter(st.recs))
    st.recs[k] = A.PairRecord.failed(k, 'p', 'RuntimeError()', 3, 0)
    qr = C.build_query_records(cfg(), tops, st, 'cap30', ad)
    assert qr[0].cands[0].rec.err and qr[0].cands[0].rte is None
    sel = M.evaluate_query(qr[0], cfg().eval, 3)
    assert sel.c.rank == 2                                              # the failed rank 1 cannot be selected
