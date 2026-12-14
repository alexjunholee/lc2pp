"""CPU tests of selection/acceptance, Table II/III/V metrics, retrieval (VLAD arithmetic, retrieve, plug-in
plumbing with a fake backbone) and the R0 legacy replay. Run from the rerun root:
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m pytest -q tests/test_metrics.py
LC2RERUN_SLOW=1 also runs the full R0 manifest on the stored artifacts (about 1.5 min) and a 4-frame DINOv3 CPU
check against the legacy KITTI features.
"""
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lc2rerun import api as A  # noqa: E402
from lc2rerun.evaluate import legacy as L  # noqa: E402
from lc2rerun.evaluate import metrics as M  # noqa: E402
from lc2rerun.evaluate import select_accept as S  # noqa: E402
from lc2rerun.retrieval import vlad as V  # noqa: E402

SLOW = os.environ.get('LC2RERUN_SLOW') == '1'
RES = Path(os.environ.get('LC2PP_LEGACY_RESULTS', '/nonexistent/legacy_results'))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# fixtures
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def cand(rank, kf, ok=True, s=0.3, eta=100, rho=0.3, rte=0.2, rre=0.5, same_ts=False, revisit=False, T_w_q=None,
         plaus=None, n_valid=900, n_matches=1000, rec=True):
    key = f'k{rank}'
    r = A.PairRecord(key, 'cap30', ok, eta if ok else 0, n_valid, rho if ok else 0.0, n_matches, 0.9, 1.0, 0.95,
                     s if ok else 0.0, R=np.eye(3), t=np.zeros(3)) if rec else None
    return A.Candidate(rank, A.FrameRef('kitti360', '0000', rank), key, r, float(kf), same_ts, revisit, None,
                       rte if ok else None, rre if ok else None, T_w_q, plaus)


def qrec(cands, i=0, gt=True, run='run'):
    return A.QueryRecord(run, 'kitti360', '0000', 'c2l', 'set', 'cap30', A.FrameRef('kitti360', '0000', 1000 + i),
                         list(cands), T_w_q_gt=np.eye(4) if gt else None)


def T(x=0.0, yaw_deg=0.0):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    M_ = np.eye(4)
    M_[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    M_[0, 3] = x
    return M_


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# selection and acceptance
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def test_select_first_maximum_and_keys():
    cs = [cand(1, 50, s=0.2, eta=300), cand(2, 3, s=0.4, eta=100), cand(3, 2, s=0.4, eta=100), cand(4, 1, s=0.1, eta=900)]
    assert S.select(cs, 4, 'argmax_s', 'rank1').index == 1          # tie (0.4, 100): first in rank order
    assert S.select(cs, 4, 'argmax_eta', 'rank1').index == 3
    assert S.select(cs, 2, 'argmax_s', 'rank1').index == 1          # prefix K
    assert S.select(cs, 1, 'argmax_s', 'rank1').index == 0
    sel = S.select(cs, 4, 'argmax_rho', 'rank1')
    assert sel.index == 0 and sel.rho == pytest.approx(0.3)          # all rho 0.3: first maximum


def test_select_failed_candidates_and_fallback():
    cs = [cand(1, 3, ok=False), cand(2, 1, ok=False), cand(3, 7, rec=False)]   # rec None = failed_final
    sel = S.select(cs, 3, 'argmax_s', 'rank1')
    assert sel.index == 0 and sel.fallback_used and sel.s == 0 and sel.eta == 0
    assert S.select(cs, 3, 'argmax_s', 'none').index is None
    assert S.select(cs, 3, 'argmax_s_strict', 'rank1').index is None
    # a pose with s = 0 beats failures under (s, eta) but not under the strict Boreas rule
    cs2 = [cand(1, 3, ok=False), cand(2, 1, s=0.0, eta=50)]
    assert S.select(cs2, 2, 'argmax_s', 'rank1').index == 1
    assert S.select(cs2, 2, 'argmax_s_strict', 'none').index is None
    cs3 = [cand(1, 3, s=0.3), cand(2, 1, s=0.3), cand(3, 1, s=0.31)]
    assert S.select(cs3, 3, 'argmax_s_strict', 'none').index == 2
    with pytest.raises(ValueError):
        S.select([cand(2, 1), cand(1, 1)], 2, 'argmax_s', 'rank1')


def test_accept_rules():
    acc = A.AcceptCfg()
    cs = [cand(1, 3, s=0.20, T_w_q=T(0)), cand(2, 4, s=0.1, T_w_q=T(1.0, 3)), cand(3, 9, s=0.05, T_w_q=T(20))]
    sel = S.select(cs, 3, 'argmax_s', 'rank1')
    assert S.accept(sel, cs, acc, None) is True                       # s >= s_min inclusive
    assert S.accept(sel, cs, dataclasses.replace(acc, s_min=0.21), None) is False
    assert S.accept(sel, cs, dataclasses.replace(acc, rule='rho', rho_min=0.25), None) is True
    with pytest.raises(ValueError):
        S.accept(sel, cs, dataclasses.replace(acc, rule='rho'), None)
    assert S.accept(sel, cs, dataclasses.replace(acc, rule='consensus'), None) is True
    far = [cs[0], cand(2, 4, s=0.1, T_w_q=T(3.5)), cs[2]]            # 3.5 m away: no consensus
    assert S.accept(S.select(far, 3, 'argmax_s', 'rank1'), far, dataclasses.replace(acc, rule='consensus'), None) is False
    rot = [cs[0], cand(2, 4, s=0.1, T_w_q=T(0.5, 12)), cs[2]]       # 12 deg apart: no consensus
    assert S.accept(S.select(rot, 3, 'argmax_s', 'rank1'), rot, dataclasses.replace(acc, rule='consensus'), None) is False
    pl = [cand(1, 3, s=0.3, plaus=False), cand(2, 4, s=0.1, plaus=True)]
    assert S.accept(S.select(pl, 2, 'argmax_s', 'rank1'), pl, dataclasses.replace(acc, rule='plaus'), None) is False
    # plausibility through geometry.plausible when Candidate.plaus is unset
    g = np.array([0.0, -1.0, 0.0])
    b = dict(tilt_deg=12.0, height_m=5.0, trans_m=40.0)
    pg = [cand(1, 3, s=0.3)]
    assert S.accept(S.select(pg, 1, 'argmax_s', 'rank1'), pg, dataclasses.replace(acc, rule='plaus'), g, b) is True
    # never accepts the rank-1 fallback (no pose)
    fb = [cand(1, 3, ok=False)]
    assert S.accept(S.select(fb, 1, 'argmax_s', 'rank1'), fb, dataclasses.replace(acc, s_min=0.0), None) is False


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Table II / III / V, extras, K sweep
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _toy():
    return [
        qrec([cand(1, 2.0, s=0.35, rte=0.3, rre=0.4, same_ts=True), cand(2, 40, s=0.1)], 0),       # kf ok, returned
        qrec([cand(1, 60, s=0.05), cand(2, 3.0, s=0.25, rte=6.0, rre=1.0)], 1),                   # returned, pose wrong
        qrec([cand(1, 10, ok=False), cand(2, 30, ok=False)], 2),                                   # fallback rank 1
        qrec([cand(1, 100, s=0.15, rte=1.0, rre=2.0), cand(2, 200, s=0.12)], 3),                   # pose ok, rejected
    ]


def test_table2_cell():
    e = A.EvalCfg()
    c = M.table2_cell(_toy(), e, 2)
    assert c.n == 4 and c.n_ret == 2
    assert c.retr[5.0] == 25.0 and c.retr[25.0] == 50.0               # rank-1 kf: 2, 60, 10, 100
    assert c.pnp[5.0] == 50.0 and c.pnp[25.0] == 75.0                 # selected kf: 2, 3, 10 (rank1), 100
    assert c.verif[5.0] == 100.0                                       # returned: kf 2, 3
    pose = M.table2_cell(_toy(), dataclasses.replace(e, verif_correct='pose'), 2)
    assert pose.verif[5.0] == 50.0 and pose.verif[25.0] == 100.0      # rte 0.3 / 6.0 against d
    none = M.table2_cell(_toy(), dataclasses.replace(e, fallback='none'), 2)
    assert none.pnp[25.0] == 50.0                                      # fallback 'none' counts as wrong
    empty = M.table2_cell(_toy(), dataclasses.replace(e, acceptance=A.AcceptCfg(s_min=0.9)), 2)
    assert empty.n_ret == 0 and empty.verif[5.0] is None              # printed '--'
    assert c.meta['same_ts_selected'] == 1 and c.meta['n_fallback'] == 1
    with pytest.raises(ValueError):
        M.table2_cell(_toy() + [qrec([cand(1, 1)], 9, run='other')], e, 1)   # one run per cell
    rte_only = M.table2_cell(_toy(), dataclasses.replace(e, pnp_criterion='rte_only', retr_criterion='glob'), 2)
    assert rte_only.pnp[5.0] == 50.0 and rte_only.pnp[25.0] == 75.0  # selected rte 0.3, 6.0, -, 1.0
    assert rte_only.retr[5.0] == 75.0                                  # glob: rank-1 pose rte < 5 and rre < 20
    t5 = M.table5_cell(_toy(), e, 2)
    assert (t5.n, t5.retr5, t5.pnp5, t5.n_ret, t5.verif5) == (4, 25.0, 50.0, 2, 100.0)


def test_table2_rte_only_counts():
    e = dataclasses.replace(A.EvalCfg(), pnp_criterion='rte_only')
    q = [qrec([cand(1, 9, s=0.3, rte=1.0, rre=50.0)], 0), qrec([cand(1, 9, s=0.3, rte=7.0)], 1)]
    c = M.table2_cell(q, e, 1)
    assert c.pnp[5.0] == 50.0 and c.pnp[25.0] == 100.0                # no rotation term


def test_rte_missing_policies():
    q = [qrec([cand(1, 2, s=0.3, rte=None)], 0), qrec([cand(1, 2, s=0.3, rte=7.0)], 1)]
    q[0].cands[0].rte = None
    e = dataclasses.replace(A.EvalCfg(), verif_correct='pose')
    with pytest.raises(M.MissingGT):
        M.table2_cell(q, e, 1)
    cc = M.table2_cell(q, dataclasses.replace(e, rte_missing='count_correct'), 1)
    assert cc.verif[5.0] == 50.0
    dr = M.table2_cell(q, dataclasses.replace(e, rte_missing='drop'), 1)
    assert dr.verif[5.0] == 0.0 and dr.meta['counts']['5']['verif'] == [0, 1]


def test_table3_rows():
    e = A.EvalCfg()
    rows = M.table3_rows(_toy(), e, 2)
    assert [r.s_min for r in rows] == [0.0, 0.1, 0.2, 0.3, 0.4]
    r0, r1, r2, r3, r4 = rows
    assert r0.n_v == 3 and r0.n_ret == 3                               # selected pnp_ok (q2 fell back)
    assert r0.P == pytest.approx(200 / 3) and r0.R_v == pytest.approx(200 / 3)
    assert r2.n_ret == 2 and r2.P == 50.0 and r2.R_v == pytest.approx(100 / 3)
    assert r2.F1 == pytest.approx(2 * 50 * (100 / 3) / (50 + 100 / 3))
    assert r3.n_ret == 1 and r3.P == 100.0 and r3.mean_rte == pytest.approx(0.3)
    assert r4.n_ret == 0 and r4.P is None and r4.F1 is None
    rr = M.table3_rows(_toy(), dataclasses.replace(e, f1_from_rounded=True), 2)
    assert rr[2].F1 == pytest.approx(2 * 50.0 * 33.3 / 83.3)
    own = M.table3_rows(_toy(), dataclasses.replace(e, table3_nv='all_queries'), 2)
    assert own[0].n_v == 4


def test_k_sweep_and_extras():
    e = A.EvalCfg()
    ks = M.k_sweep(_toy(), e, [1, 2])
    assert ks[1]['pnp'] == ks[1]['retr']                               # K = 1 equals Retr. under rank1
    with pytest.raises(ValueError):
        M.k_sweep(_toy(), e, [3])                                      # K beyond the stored candidates
    x = M.extras(_toy(), e, 2)
    assert x['coverage'] == 0.5 and x['n_ret'] == 2
    assert x['pose_ok_all'] == 2 and x['rejected_among_pose_ok'] == 1  # q0 returned, q3 rejected
    assert x['same_ts']['selected'] == 1 and x['same_ts']['returned'] == 1
    assert x['success_all']['5m_10deg']['correct'] == 2
    assert x['topk_recall']['5'] == 50.0
    assert set(x['k_sweep']) == {1, 2}
    assert x['depth_valid_fraction']['all_pooled'] == pytest.approx(0.9)


def test_retrieval_from_dists():
    d = np.array([[1.0, 30.0], [10.0, 2.0], [np.inf, 50.0]])
    c = M.retrieval_from_dists(d, [5.0, 25.0], [1, 2])
    assert c.acc1[5.0] == pytest.approx(100 / 3) and c.recall_k[(2, 5.0)] == pytest.approx(200 / 3)
    assert c.recall_k[(2, 25.0)] == pytest.approx(200 / 3)


def test_retrieval_cell_with_geometry():
    geometry = pytest.importorskip('lc2rerun.geometry')
    n = 6
    Tw = np.stack([T(10.0 * i) for i in range(n)])
    gt = A.GTTable('kitti360', '0000', 'g', 'kitti360:0000', Tw, Tw, np.ones(n, bool), np.ones(n, bool))

    class Ad:
        def gt_table(self, seq):
            return gt

    ql = A.QueryList('kitti360', '0000', A.QueryRule('eval_block'), [4, 5])
    db = A.DbList('kitti360', [A.FrameRef('kitti360', '0000', i) for i in range(n)], {})
    tops = A.Tops('kitti360', '0000', 'c2l', 'sid', ql, db, np.array([[4, 0], [3, 5]], np.int32),
                  np.zeros((2, 2), np.float32), 2)
    c = M.retrieval_cell(tops, Ad(), A.EvalCfg(), [1, 2])
    assert c.acc1[5.0] == 50.0 and c.recall_k[(2, 5.0)] == 100.0 and c.acc1[25.0] == 100.0
    assert geometry.kf_dist is not None


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# legacy equivalence: the old selection/metric code (copied verbatim) against the new modules
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _old_derive(per_candidate_data, K):        # eval_zeroshot_kitti_all.derive_results_for_k (03-31)
    results = []
    for qdata in per_candidate_data:
        candidates = qdata['candidates'][:K]
        best_ci = max(range(len(candidates)),
                      key=lambda i: (candidates[i].get('filter_score_hi', 0.0), candidates[i]['pnp_inliers']))
        best = candidates[best_ci]
        results.append(dict(pnp_gt_dist=best['gt_dist'], pnp_ok=best['pnp_ok'], pnp_rte=best['pnp_rte'],
                            glob_gt_dist=candidates[0]['gt_dist'], filter_score=best.get('filter_score_hi', 0.0)))
    return results


def _old_metrics(results):                      # eval_zeroshot_kitti_all.compute_metrics (03-31), 5 m part
    N = len(results)
    acc_5m = sum(1 for r in results if r['pnp_ok'] and r['pnp_rte'] is not None and r['pnp_rte'] < 5) / N * 100
    glob_5m = sum(1 for r in results if r['glob_gt_dist'] < 5) / N * 100
    accepted = [r for r in results if r['pnp_ok'] and r.get('filter_score', 0.0) >= 0.20]
    prec = sum(1 for r in accepted if r['pnp_rte'] is not None and r['pnp_rte'] < 5) / len(accepted) * 100 if accepted else 0.0
    return glob_5m, acc_5m, len(accepted), prec


def test_kitti_raw_replay_equals_old_code(tmp_path):
    rng = np.random.default_rng(3)
    data = []
    for q in range(60):
        cands = []
        for j in range(10):
            ok = bool(rng.random() < 0.6)
            s = float(np.round(rng.choice([0.0, 0.1, 0.25, 0.4]), 2)) if ok else 0.0   # coarse values -> ties
            cands.append(dict(db_frame=int(rng.integers(0, 500)), gt_dist=float(rng.uniform(0, 30)), pnp_ok=ok,
                              pnp_inliers=int(rng.choice([10, 20])) if ok else 0, pnp_ratio=s, hi_conf_ratio=1.0,
                              pnp_rte=float(rng.uniform(0, 10)) if ok else None,
                              pnp_rre=float(rng.uniform(0, 5)) if ok else None, filter_score_hi=s))
        data.append(dict(query=1000 + q, q_pos=[0, 0, 0], candidates=cands))
    import torch
    p = tmp_path / 'c2l_raw.pt'
    torch.save({'data': data, 'direction': 'C2L', 'K_max': 10}, p)
    rows = L.read_artifact('kitti_raw', p)
    ev = dict(selection='argmax_s', fallback='rank1', acceptance=dict(rule='s', s_min=0.2), pnp_criterion='rte_only',
              verif_correct='pose', pose_ok=[5, None], rte_missing='drop')
    new = L.legacy_cell('metrics_table2', rows, dict(eval=ev, direction='c2l', seq='0000', empty=0.0))
    g5, a5, n_acc, prec = _old_metrics(_old_derive(data, 10))
    assert new[0] == pytest.approx(g5) and new[2] == pytest.approx(a5)
    assert new[6] == n_acc and new[4] == pytest.approx(prec)


def test_legacy_table3_rule_equals_summarize():
    rng = np.random.default_rng(5)
    rows = [dict(s=float(rng.uniform(0, 0.5)), rte=float(rng.uniform(0, 8)) if rng.random() < 0.9 else None,
                 rre=float(rng.uniform(0, 15))) for _ in range(100)]
    out = L.legacy_cell('table3_kitti', rows, {})
    s = np.array([r['s'] for r in rows])
    t = np.array([r['rte'] if r['rte'] is not None else np.inf for r in rows])
    a = np.array([r['rre'] for r in rows])
    ok = (t < 5) & (a < 10)
    for (n, P, R, F), th in zip(out, (0.0, 0.1, 0.2, 0.3, 0.4)):
        acc = s >= th
        c_ = int((acc & ok).sum())
        assert n == int(acc.sum()) and P == pytest.approx(c_ / max(n, 1) * 100) and R == pytest.approx(c_ / 100 * 100)


def test_legacy_verif_and_rte_rules():
    rows = [dict(pnp_ok=True, s=0.3, rho=0.3, sel_kf=2.0, rte=-1.0, missing_gt=True),
            dict(pnp_ok=True, s=0.25, rho=0.2, sel_kf=30.0, rte=1.0, missing_gt=False),
            dict(pnp_ok=False, s=0.0, rho=0.0, sel_kf=None, rte=None, missing_gt=False)]
    for r in rows:
        if r['missing_gt']:
            r['rte'] = None
    assert L.legacy_cell('pnp_rte', rows, dict(missing='correct')) == [pytest.approx(200 / 3), pytest.approx(200 / 3)]
    assert L.legacy_cell('verif', rows, dict(score='s', thr=0.2, crit='kf')) == [50.0, 50.0, 2]
    assert L.legacy_cell('verif', rows, dict(score='rho', thr=0.25, crit='kf')) == [100.0, 100.0, 1]
    assert L.legacy_cell('verif', rows, dict(score='s', thr=0.2, crit='rte', missing='drop', d=[5])) == [100.0, 1]
    assert L.legacy_cell('verif', rows, dict(score='s', thr=0.9)) == [None, None, 0]
    assert L.legacy_cell('verif', rows, dict(score='s', thr=0.9, empty=0.0)) == [0.0, 0.0, 0]


def test_replay_compare_semantics():
    from lc2rerun import replay as RP
    assert RP.compare([37.68, 47.39], [37.7, 47.4])[0]
    assert not RP.compare([37.64], [37.7])[0]
    assert RP.compare([236, 99.15], [236, 99.2])[0]
    assert not RP.compare([235], [236])[0]
    assert RP.compare([None, 3], ['--', 'any'])[0]
    assert not RP.compare([0.0], ['--'])[0]
    assert RP.compare([[1, 2.04], [3]], [[1, 2.0], [3]])[0]
    assert RP.compare([0.19312, 0.533], [0.193, 0.53], [3, 2])[0]


def test_manifest_loads_and_is_consistent():
    entries = L.load_manifest(Path(__file__).resolve().parents[1] / 'lc2rerun' / 'regress' / 'manifest_old.yaml')
    assert len(entries) > 100
    ids = [e['id'] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        if e['status'] in ('reproducible', 'reproducible_legacy_rule'):
            assert e['reader'] in L.KINDS and e['rule'] in L.RULES, e['id']
            assert all('{' not in a for a in L.entry_artifacts(e)), e['id']   # placeholders resolved
    st = {e['status'] for e in entries}
    assert st <= set(L.MANIFEST_STATUSES) and 'not_reproducible' in st


@pytest.mark.skipif(not (RES / 'pnp_rerank_table23_r80_20261015' / 'pnp_rerank_results.pt').exists(),
                    reason='stored artifacts not on this host')
def test_replay_selected_entries_on_artifacts():
    from lc2rerun import replay as RP
    rep = RP.run_manifest(only=r'^(T3\.kitti\.lora\.0000|T2\.kitti\.zs\.c2l\.0000\.(retr|pnp|verif)|X\.text\.0000\.verif_counts|T5\.zs\.l2c\.pnp_verif)$',
                          verbose=False)
    assert rep['n_entries'] == 6 and rep['passed'], [e for e in rep['entries'] if e['outcome'] != 'PASS']


@pytest.mark.skipif(not SLOW, reason='set LC2RERUN_SLOW=1 for the full R0 replay')
def test_full_r0_replay():
    from lc2rerun import replay as RP
    rep = RP.run_manifest(verbose=False)
    assert rep['passed'], rep['blocking_failures']


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# VLAD arithmetic against the pilot code (copied verbatim from refill_20261016/retrieval_vlad_test.py)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _pilot_build_vlad(tokens, centers):
    a = np.argmin(((tokens[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    v = np.zeros_like(centers, dtype=np.float32)
    for k in range(len(centers)):
        m = a == k
        if m.any():
            v[k] = (tokens[m] - centers[k]).sum(0)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    v = v.reshape(-1)
    return v / max(np.linalg.norm(v), 1e-12)


def test_vlad_matches_pilot_bit_for_bit():
    rng = np.random.default_rng(0)
    tok16 = rng.normal(size=(12, 40, 16)).astype(np.float16)            # fp16-rounded tokens as the pilot stored
    tok = tok16.astype(np.float32)
    cfg = A.VladCfg(n_words=8, max_tokens=300)
    centers = V.fit_vocab(tok16, cfg)
    # pilot vlad_desc vocabulary on the same tokens
    from sklearn.cluster import MiniBatchKMeans
    flat = tok.reshape(-1, tok.shape[-1])
    idx = np.random.default_rng(42).choice(len(flat), min(300, len(flat)), replace=False)
    ref_c = MiniBatchKMeans(n_clusters=8, batch_size=4096, n_init=3, random_state=42).fit(flat[idx]).cluster_centers_.astype(np.float32)
    assert np.array_equal(centers, ref_c)
    stream = V.fit_vocab_streaming(12, 40, ((s, tok16[s:s + 5]) for s in range(0, 12, 5)), cfg)
    assert np.array_equal(stream, centers)
    enc = V.encode(tok16, centers)
    ref = np.stack([_pilot_build_vlad(t, centers) for t in tok])
    assert enc.dtype == np.float32 and np.array_equal(enc, ref)
    q = ref.copy()
    q -= q.mean(0)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)                     # vlad_desc transductive
    assert np.array_equal(V.centre(enc, V.mean_of(enc)), q)
    # legacy Boreas torch path agrees with the numpy path up to float rounding
    lb = V.legacy_boreas_vlad(tok, centers)
    assert np.allclose(lb, enc, atol=1e-5)
    nb = V.encode(tok16, centers, intra_norm=False)
    assert np.allclose(np.linalg.norm(nb, axis=1), 1.0)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# retrieve() and plug-in plumbing (fake backbone, fake adapter, temporary work root)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

def test_retrieve_ordering_and_exclusion():
    rng = np.random.default_rng(1)
    q = V.centre(rng.normal(size=(5, 8)), None)
    d = V.centre(rng.normal(size=(20, 8)), None)
    idx, sim = __import__('lc2rerun.retrieval.plugins', fromlist=['retrieve']).retrieve(q, d, 4)
    ref = np.argsort(-(q @ d.T), axis=1)[:, :4]
    assert np.array_equal(idx, ref) and idx.dtype == np.int32 and sim.dtype == np.float32
    assert np.allclose(sim, np.take_along_axis(q @ d.T, ref, 1))
    from lc2rerun.retrieval import plugins as P
    ex = np.array([ref[0, 0], -1, -1, -1, -1])
    idx2, _ = P.retrieve(q, d, 4, ex)
    assert ref[0, 0] not in idx2[0] and np.array_equal(idx2[1:], ref[1:])
    with pytest.raises(ValueError):
        P.retrieve(q, d, 21)
    refs = [A.FrameRef('vivid', 's', i) for i in range(4)]
    assert list(P.same_ts_exclusion(refs[1:3], refs)) == [1, 2]


class _FakeAdapter:
    name = 'kitti360'

    def __init__(self, n=30, nq=6):
        self.n, self.nq = n, nq

    def sequences(self, role):
        return ['0000']

    def frame_table(self, seq):
        fr = [A.Frame(i, float(i), float(i), float(i), None, None, True, True) for i in range(self.n)]
        return A.FrameTable('kitti360', seq, fr, {})

    def queries(self, seq):
        return A.QueryList('kitti360', seq, A.QueryRule('eval_block'), list(range(self.n - self.nq, self.n)))

    def db(self, seq, direction):
        return A.DbList('kitti360', [A.FrameRef('kitti360', seq, i) for i in range(self.n)], {'rule': 'all'})

    def train_rows(self, seq, purpose):
        if purpose == 'query_mean':
            return [A.FrameRef('kitti360', seq, i) for i in range(0, self.n - self.nq)]
        return []

    def cam_variant(self, seq, purpose):
        return A.CamVariant('kitti360', 'image_00_rect', (64, 32))

    def depth_variant(self, seq, role):
        return A.DepthVariant('kitti360', 's1', 'pin', (64, 32))


def _fake_tokens(ref, modality, T_=200, D=8):
    seed = abs(hash((ref.idx, modality))) % (2 ** 31)
    r = np.random.default_rng(seed)
    return r.normal(size=(T_, D)).astype(np.float16)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    from lc2rerun.retrieval import backbone as B
    from lc2rerun.retrieval import plugins as P
    calls = {'forward': 0}
    monkeypatch.setattr(B, 'load_backbone', lambda model_id, device='cpu', adapter_dir=None: ('proc', 'model'))
    monkeypatch.setattr(P.ImageSource, 'pils', lambda self, frames, modality, role: ((f, modality) for f in frames))

    def fake_forward(processor, model, pils, n, *, batch=16, device='cpu', want_tokens=False, token_dtype='float16',
                     tokens='with_registers'):
        calls['forward'] += 1
        items = list(pils)
        assert len(items) == n
        tok = np.stack([_fake_tokens(f, m) for f, m in items])
        cls = tok.astype(np.float32).mean(1)
        return cls, (tok if want_tokens else None)

    monkeypatch.setattr(B, 'forward', fake_forward)
    ad = _FakeAdapter()
    monkeypatch.setattr(P, '_adapter', lambda ds, cfg: ad)
    cfg = A.RunConfig(run_id='t')
    cfg.roots.work = str(tmp_path / 'work')
    cfg.compute.device = 'cpu'
    return cfg, ad, calls


def test_cls_plugin_run_retrieval_and_cache(fake_env):
    from lc2rerun.retrieval import plugins as P
    cfg, ad, calls = fake_env
    st = A.SettingCfg('ZS-CLS', 'cls', datasets=['kitti360'])
    t = P.run_retrieval(cfg, 'kitti360', '0000', 'c2l', st)
    assert t.idx.shape == (6, 10) and t.K_max == 10
    q = np.stack([_fake_tokens(A.FrameRef('kitti360', '0000', i), 'rgb').astype(np.float32).mean(0) for i in range(24, 30)])
    d = np.stack([_fake_tokens(A.FrameRef('kitti360', '0000', i), 'depth').astype(np.float32).mean(0) for i in range(30)])
    ref, _ = P.retrieve(V.centre(q, None), V.centre(d, None), 10)
    assert np.array_equal(t.idx, ref)
    n = calls['forward']
    t2 = P.run_retrieval(cfg, 'kitti360', '0000', 'c2l', st)          # tops cache hit, no forward
    assert calls['forward'] == n and t2.hash() == t.hash()
    assert P.load_tops(cfg, 'kitti360', '0000', 'c2l', st).hash() == t.hash()
    assert P.load_tops(cfg, 'kitti360', '0000', 'l2c', st) is None
    # descriptor cache provenance: a tampered meta refuses
    metas = list(Path(cfg.roots.work, 'desc').rglob('*.meta.json'))
    assert metas
    m = json.loads(metas[0].read_text())
    m['variant'] = 'other'
    metas[0].write_text(json.dumps(m))
    plug = P.make_plugin(st, cfg, 'kitti360')
    ctx = A.RetrievalContext('kitti360', '0000', 'c2l', ad.queries('0000').refs(), ad.db('0000', 'c2l').refs,
                             P.train_rows(ad, '0000', ad.db('0000', 'c2l').refs), ad, Path(cfg.roots.work), cfg)
    plug.fit(ctx)
    mod = 'rgb' if metas[0].name.startswith('rgb') else 'depth'
    role = 'query' if '_query_' in metas[0].name else 'db'
    rows = ctx.query if role == 'query' else ctx.db
    with pytest.raises(A.ProvenanceError):
        plug.describe(rows, mod, role)


def test_vlad_plugin_means(fake_env):
    from lc2rerun.retrieval import plugins as P
    cfg, ad, calls = fake_env
    vc = A.VladCfg(n_words=4, max_tokens=500)
    st = A.SettingCfg('ZS-VLADtm', 'vlad', datasets=['kitti360'], vlad=vc)
    t = P.run_retrieval(cfg, 'kitti360', '0000', 'c2l', st)
    tok_db = np.stack([_fake_tokens(A.FrameRef('kitti360', '0000', i), 'depth') for i in range(30)])
    centers = V.fit_vocab(tok_db, vc)
    db_raw = V.encode(tok_db, centers)
    q_raw = V.encode(np.stack([_fake_tokens(A.FrameRef('kitti360', '0000', i), 'rgb') for i in range(24, 30)]), centers)
    tq_raw = V.encode(np.stack([_fake_tokens(A.FrameRef('kitti360', '0000', i), 'rgb') for i in range(24)]), centers)
    ref, _ = P.retrieve(V.centre(q_raw, V.mean_of(tq_raw)), V.centre(db_raw, V.mean_of(db_raw)), 10)
    assert np.array_equal(t.idx, ref)
    assert list(Path(cfg.roots.work, 'desc').rglob('vocab_depth_*.npy'))
    bad = A.SettingCfg('X', 'vlad', datasets=['kitti360'], vlad=dataclasses.replace(vc, mean='transductive'))
    with pytest.raises(A.ConfigError):
        P.run_retrieval(cfg, 'kitti360', '0000', 'l2c', bad)
    with pytest.raises(A.ConfigError):
        P.make_plugin(A.SettingCfg('L', 'legacy_cached'), cfg, 'kitti360')
    with pytest.raises(A.ConfigError):
        P.run_retrieval(cfg, 'kitti360', '0000', 'c2c', st)           # direction not in the setting


def test_external_plugin_alignment(fake_env, tmp_path):
    from lc2rerun.retrieval import plugins as P
    cfg, ad, _ = fake_env
    rng = np.random.default_rng(2)
    np.save(tmp_path / 'cam.npy', rng.normal(size=(30, 8)).astype(np.float32))
    np.save(tmp_path / 'lid.npy', rng.normal(size=(30, 8)).astype(np.float32))
    np.save(tmp_path / 'lid29.npy', rng.normal(size=(29, 8)).astype(np.float32))
    ok = A.SettingCfg('LC2', 'external', datasets=['kitti360'], match=False,
                      external=dict(files={'0000': {'rgb': str(tmp_path / 'cam.npy'), 'depth': str(tmp_path / 'lid.npy')}},
                                    align='row_index'))
    t = P.run_retrieval(cfg, 'kitti360', '0000', 'c2l', ok)
    assert t.idx.shape == (6, 10)
    bad = A.SettingCfg('LC2b', 'external', datasets=['kitti360'], match=False,
                       external=dict(files={'0000': {'rgb': str(tmp_path / 'cam.npy'), 'depth': str(tmp_path / 'lid29.npy')}},
                                     align='row_index'))
    with pytest.raises(A.ConfigError):
        P.run_retrieval(cfg, 'kitti360', '0000', 'c2l', bad)          # count mismatch: no N_min truncation


def test_lora_adapter_lookup(tmp_path):
    from lc2rerun.retrieval import plugins as P
    cfg = A.RunConfig(run_id='t')
    cfg.roots.work = str(tmp_path)
    assert P.lora_train_seq(cfg, 'vivid', 'campus_val1') == 'campus_day1'
    assert P.lora_train_seq(cfg, 'vivid', 'city_day2') == 'city_day1'
    assert P.lora_train_seq(cfg, 'boreas', 'boreas-2021-01-26-11-22') == cfg.boreas.map
    with pytest.raises(A.ConfigError):
        P.adapter_dir(cfg, 'kitti360', '0000')                         # not trained
    d = tmp_path / 'adapters' / 'kitti360' / '0000' / 'abc123' / 'last'
    d.mkdir(parents=True)
    (d / 'adapter_config.json').write_text('{}')
    import lc2rerun.retrieval as R
    if not hasattr(R, 'lora_train') and not (Path(R.__file__).parent / 'lora_train.py').exists():
        assert P.adapter_dir(cfg, 'kitti360', '0000') == d
    st = A.SettingCfg('LoRA', 'lora', external={'adapter_dirs': {'0000': str(d)}})
    with pytest.raises(A.ConfigError):
        P.adapter_dir(cfg, 'kitti360', '0000', st)                     # explicit old adapters: legacy only


@pytest.mark.skipif(not SLOW, reason='set LC2RERUN_SLOW=1 for the DINOv3 CPU check')
def test_dinov3_cls_matches_legacy_kitti_features():
    import torch
    from PIL import Image
    from lc2rerun.retrieval import backbone as B
    f = torch.load(str(RES / 'zeroshot_pipeline/0000_confhi_20260331_200433/features.pt'), map_location='cpu', weights_only=False)
    root = str(Path(os.environ.get('KITTI360_ROOT', '/path/to/KITTI-360')) / 'data_2d_raw/2013_05_28_drive_0000_sync/image_00/data_rect') + '/'
    sel = [0, 1700]
    pils = [Image.open(root + f"{f['frames'][i]:010d}.png").convert('RGB').resize((224, 224), Image.BICUBIC) for i in sel]
    proc, model = B.load_backbone('facebook/dinov3-vitb16-pretrain-lvd1689m', 'cpu')
    cls, tok = B.forward(proc, model, pils, 2, want_tokens=True)
    ref = f['cam_feats'][sel].float().numpy()
    cos = (V.centre(cls, None) * V.centre(ref, None)).sum(1)
    assert cos.min() >= 0.9999 and tok.shape == (2, 200, 768) and tok.dtype == np.float16


@pytest.mark.skipif(not SLOW, reason='set LC2RERUN_SLOW=1 for the Boreas legacy retrieval reproduction (~1.5 min)')
def test_legacy_boreas_plugin_reproduces_meansub_candidates():
    """R1 Boreas check on CPU: DINOv2 cache + step-2 codebook + transductive means; every db_idx selected by
    boreas_pipeline_meansub (winter C->L, 200 step-subset queries) lies in the recomputed top-10."""
    import torch
    from lc2rerun.retrieval import plugins as P
    B = Path(os.environ.get('LC2PP_LEGACY_BOREAS_RESULTS', '/nonexistent/boreas_results'))
    q = torch.load(str(B / 'feature_cache' / 'winter_cam.pt'), map_location='cpu', weights_only=False)
    d = torch.load(str(B / 'feature_cache' / 'db_depth.pt'), map_location='cpu', weights_only=False)

    class Ad:
        def frame_table(self, seq):
            st, key = (q['timestamps'], 'ts_cam_us') if seq == 'winter' else (d['timestamps'], 'ts_lidar_us')
            return A.FrameTable('boreas', seq, [A.Frame(i, 0.0, None, None, None, None, True, True, extra={key: int(t)})
                                                for i, t in enumerate(st)], {})

    n = len(q['timestamps'])
    step = n // 200
    qrefs = [A.FrameRef('boreas', 'winter', i) for i in list(range(0, n, step))[:200]]
    drefs = [A.FrameRef('boreas', 'map', i) for i in range(len(d['timestamps']))]
    cfg = A.RunConfig(run_id='t', protocol='old:boreas_meansub')
    st = A.SettingCfg('ZS-legacy', 'legacy_boreas_dinov2', datasets=['boreas'],
                      external=dict(cache_dir=str(B / 'feature_cache'), centers=str(B / 'ablation_step2_c2l_sub25.pt'),
                                    query_cache={'winter': 'winter'}, db_cache={'c2l': 'db_depth'}))
    plug = P.make_plugin(st, cfg, 'boreas')
    ctx = A.RetrievalContext('boreas', 'winter', 'c2l', qrefs, drefs, {}, Ad(), Path('.'), cfg)
    plug.fit(ctx)
    idx, sim = plug.tops(ctx, 10)
    sel = [r['db'] for r in L.read_artifact('boreas', B / 'meansub_pipeline_winter_c2l.pt')]
    ok = [s_ < 0 or s_ in set(idx[i].tolist()) for i, s_ in enumerate(sel)]
    assert len(sel) == 200 and all(ok), sum(not o for o in ok)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Table III VIVID through the NEW evaluator under the legacy profiles (2026-10-17 review: the printed cells use the
# GPS keyframe criterion, eval.table3_correct keyframe)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════

_T3_VIVID = {'valOne': 'campus_val1', 'dayTwo': 'campus_day2', 'cityOne': 'city_day1', 'cityTwo': 'city_day2'}


@pytest.mark.skipif(not (RES / 'pnp_rerank_vivid_campus_day2_zs_fixedqi').exists(), reason='stored artifacts not on this host')
@pytest.mark.parametrize('setting,profile', [('zs', 'vivid_zs_fixedqi'), ('lora', 'vivid_lora_0402')])
def test_vivid_table3_profiles_reproduce_printed_cells(setting, profile):
    """Selected candidate of every stored query (one candidate per query, kf = stored GPS keyframe distance) with the
    query's own GT from the profile's adapter: table3_rows under the profile reproduces all printed #, P, R_v (and
    N_v); F1 too, except the three LoRA cells the manuscript printed from rounded P and R_v (0.1 higher)."""
    from lc2rerun import config as CF
    from lc2rerun.datasets import get_adapter
    cfg = CF.load_config([str(Path(__file__).resolve().parents[1] / 'configs' / 'old' / f'{profile}.yaml')])
    assert cfg.eval.table3_correct == 'keyframe' and cfg.eval.table3_nv == 'own_gt'
    ad = get_adapter('vivid', cfg)
    entries = {e['id']: e for e in L.load_manifest(L.MANIFEST)}
    for tag, seq in _T3_VIVID.items():
        e = entries[f'T3.vivid.{setting}.{tag}']
        rows = L.read_artifact(e['reader'], Path(e['artifact']))
        assert sorted(r['query'] for r in rows) == sorted(ad.queries(seq).idx)      # lora_query_indices
        gt = ad.gt_table(seq)
        legacy_has = L.vivid_legacy_frames(cfg.roots.vivid, seq)['has_pose']
        assert np.array_equal(gt.has_dep, legacy_has)                                # own pose = nearest <= 0.5 s
        qr = []
        for r in rows:
            q = A.FrameRef('vivid', seq, int(r['query']))
            rec = A.PairRecord(f'k{r["query"]}', 'legacy', bool(r['pnp_ok']), int(r['inliers']), 0, float(r['rho']), 0,
                               0.0, 0.0, 0.0, float(r['s'] or 0.0), R=np.eye(3), t=np.zeros(3))
            c = A.Candidate(1, A.FrameRef('vivid', seq, int(r['db'])), rec.key, rec,
                            float(r['sel_kf']) if r['sel_kf'] is not None else float('inf'), False, False, None)
            qr.append(A.QueryRecord('legacy', 'vivid', seq, 'c2l', profile, 'legacy', q, [c],
                                    T_w_q_gt=np.eye(4) if gt.has_dep[q.idx] else None))
        rows3 = M.table3_rows(qr, cfg.eval, 1)
        computed = [[rows3[0].n_v]] + [[r.n_ret, r.P, r.R_v, r.F1] for r in rows3]
        exp = e['expected']
        assert computed[0][0] == exp[0][0], (tag, computed[0], exp[0])
        for i, (c_row, e_row) in enumerate(zip(computed[1:], exp[1:])):
            smin = cfg.eval.table3_smin[i]
            assert c_row[0] == e_row[0], (tag, smin, c_row, e_row)
            assert [round(v, 1) for v in c_row[1:3]] == e_row[1:3], (tag, smin, c_row, e_row)
            rounded = any(abs(smin - float(x)) < 1e-9 for x in e['params'].get('f1_rounded_smin', []))
            if rounded:
                assert abs(round(c_row[3], 1) - e_row[3]) <= 0.1 + 1e-9
                assert round(M.f1(c_row[1], c_row[2], from_rounded=True), 1) == e_row[3]
            else:
                assert round(c_row[3], 1) == e_row[3], (tag, smin, c_row, e_row)
        # through the default criterion (pose, rte < 5 and rre < 10) these records carry no rte: every return is
        # dropped under rte_missing drop, so no printed cell can come out of it
        pose_rows = M.table3_rows(qr, dataclasses.replace(cfg.eval, table3_correct='pose'), 1)
        assert pose_rows[0].n_ret == 0 and computed[1][0] > 0
