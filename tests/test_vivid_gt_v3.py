"""VIVID GT v3 (2026-10-17): dt-diag clocks, SLAM pose time, per-pass cross-session GT, gate, frozen draw, and the
regression against the probes (work/probes/dt_diag, work/probes/xsession_gt). CPU; read-only on the data.

Run from the rerun root:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 python3 -m pytest -q tests/test_vivid_gt_v3.py
The real-data tests skip when the VIVID data, the GT v3 outputs or the probes are absent.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lc2rerun import api as A  # noqa: E402
from lc2rerun import geometry as G  # noqa: E402
from lc2rerun.datasets import vivid as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work'
GT3 = WORK / 'gt_vivid_v3'
CLOCKS = GT3 / 'clocks.json'
XS_FILE = GT3 / 'xsession_gt_v3.json'
PROBE_DT = WORK / 'probes' / 'dt_diag'
PROBE_XS = WORK / 'probes' / 'xsession_gt'
BASE = A.RunConfig(run_id='test_vivid_gt_v3')
HAVE_DATA = (Path(BASE.roots.vivid) / 'campus_val1' / 'range_timelists.txt').exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason='VIVID data not mounted')
needs_clocks = pytest.mark.skipif(not (HAVE_DATA and CLOCKS.exists()), reason='GT v3 clocks.json missing')


def toy_clocks(tmp_path, seqs=('campus_val1',), rigid_ms=20.0, phys_ms=-35.0, delta_ms=30.0, slope=84.172e-6,
               t_ref=14856.0, dt_first=1621837331.945752):
    sess = {}
    for s in seqs:
        rig = dict(t_ref=t_ref, dt_at_t_ref=dt_first + 1e-3 * rigid_ms, slope=slope, sigma_ms=2.0, n=70)
        phy = dict(t_ref=t_ref, dt_at_t_ref=dt_first + 1e-3 * phys_ms, slope=slope, sigma_ms=1.0, n=70)
        ds = dict(t_ref=t_ref, dt_at_t_ref=phy['dt_at_t_ref'] + 1e-3 * delta_ms, slope=slope, sigma_ms=2.0, n=1600,
                  method='camera_vs_slam_rotation_yaw', delta_ms=delta_ms, e_ms=delta_ms - (rigid_ms - phys_ms))
        sess[s] = dict(t_ref=t_ref, dt_first=dt_first, camera_dt=dict(rigid=rig, physical=phy), dt_slam=ds,
                       phi_ms=rigid_ms - phys_ms)
    p = tmp_path / 'clocks.json'
    p.write_text(json.dumps(dict(format=V.DIAG_FORMAT, sessions=sess)))
    return p


def cfg_with(protocol='new', **vivid):
    return dataclasses.replace(BASE, protocol=protocol, vivid=dataclasses.replace(BASE.vivid, **vivid))


# ── clock and pose-time formulas (toy) ───────────────────────────────────────────────────────────────────────

def test_clock_formulas(tmp_path):
    p = toy_clocks(tmp_path)
    blob = json.loads(p.read_text())['sessions']['campus_val1']
    a, b = V.diag_clock_ab(blob['camera_dt']['rigid'])
    for t in (14600.0, 14856.0, 15100.0):
        assert abs((a + b * t) - V.diag_clock_at(blob['camera_dt']['rigid'], t)) < 1e-6   # 1.6e9 s stamps: ULP 0.24 us
    ad = V.make_adapter(cfg_with(dt_source='diag', pose_time='diag', diag_file=str(p)))
    assert ad.cam_clock('campus_val1') == (a, b)
    d = ad.diag_slam('campus_val1')
    assert abs(d['e'] - 1e-3 * blob['dt_slam']['e_ms']) < 1e-6          # e = DT_slam - DT_rigid = delta - phi
    assert abs(d['delta'] - 0.030) < 1e-12
    t_l = np.array([14700.0, 14800.0])
    t_img = t_l + a + b * t_l + np.array([0.004, -0.010])
    td, tr = ad._pose_times('campus_val1', t_l, t_img, a, b)
    assert np.allclose(td, t_l - d['e'], atol=1e-12, rtol=0)
    assert np.allclose(tr, (t_img - d['a_slam']) / (1 + b), atol=1e-9, rtol=0)
    # T_w_dep time = t_lidar + DT_rigid - DT_slam ; T_w_rgb time = t_img - DT_slam (task formulas)
    dts = V.diag_clock_at(blob['dt_slam'], t_l)
    assert np.allclose(td, t_l + V.diag_clock_at(blob['camera_dt']['rigid'], t_l) - dts, atol=1e-6, rtol=0)
    assert np.allclose(tr + V.diag_clock_at(blob['dt_slam'], tr), t_img, atol=1e-6, rtol=0)
    # pose_time stamp is the earlier expression exactly
    ad0 = V.make_adapter(cfg_with(dt_source='diag', diag_file=str(p)))
    td0, tr0 = ad0._pose_times('campus_val1', t_l, t_img, a, b)
    assert td0 is t_l and np.array_equal(tr0, (t_img - a) / (1.0 + b))
    # camera variants carry the rigid clock; the id parses back
    v = A.CamVariant('vivid', 'img', (640, 512), dt=a, undistort='fisheye_b0', drift=b)
    assert abs(v.camera_ts(14700.0) - (14700.0 + V.diag_clock_at(blob['camera_dt']['rigid'], 14700.0))) < 1e-6
    assert abs(v.lidar_ts(v.camera_ts(14700.0)) - 14700.0) < 1e-6


def test_diag_refusals(tmp_path):
    from lc2rerun import config as CF
    with pytest.raises(A.ConfigError):
        V.make_adapter(cfg_with(dt_source='diag')).cam_clock('campus_val1')               # no diag_file
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'campus_val1': 1.0}))
    with pytest.raises(A.ConfigError, match='format'):
        V.make_adapter(cfg_with(dt_source='diag', diag_file=str(bad))).cam_clock('campus_val1')
    p = toy_clocks(tmp_path)
    with pytest.raises(A.ConfigError):
        V.make_adapter(cfg_with(dt_source='diag', diag_file=str(p))).cam_clock('city_day2')   # session missing
    probs = CF.validate(cfg_with(dt_source='diag', pose_time='diag', diag_file=str(p),
                                 eval_seqs=['campus_val1'], train_seq={'campus': 'campus_val1', 'city': 'city_day1'}))
    assert any('no camera dt' in x for x in probs) or any('dt_slam' in x for x in probs)


# ── pass bookkeeping (toy tables) ────────────────────────────────────────────────────────────────────────────

def _toy_tables():
    """Query table q (per-pass, two passes for row 0) and map table m (3 rows, t_lidar 100 / 200 / 300 s)."""
    def T(x):
        M = np.eye(4)
        M[0, 3] = x
        return M
    TrA, TdA = T(1.0), T(1.1)            # row 0 pose under pass A (map rows around t = 100)
    TrB, TdB = T(5.0), T(5.1)            # row 0 pose under pass B (map rows around t = 300)
    pp = dict(map='mapseq', query='qseq', file='toy', sha256='0', pad_s=0.25, rows={
        0: [dict(pass_id='mapseq:kf0-10', t0=90.0, t1=110.0, T_w_rgb=TrA, T_w_dep=TdA, primary=True),
            dict(pass_id='mapseq:kf40-50', t0=290.0, t1=310.0, T_w_rgb=TrB, T_w_dep=TdB, primary=False)]})
    nan = np.full((2, 4, 4), np.nan)
    Trgb, Tdep = nan.copy(), nan.copy()
    Trgb[0], Tdep[0] = TrA, TdA
    q = A.GTTable('vivid', 'qseq', 'g', 'vivid:mapseq#perpass:qseq', Trgb, Tdep, np.array([True, False]),
                  np.array([True, False]), meta=dict(per_pass=pp, t_lidar=np.array([1.0, 2.0])))
    Tm = np.stack([T(0.0), T(10.0), T(20.0)])
    m = A.GTTable('vivid', 'mapseq', 'h', 'vivid:mapseq', Tm, Tm, np.ones(3, bool), np.ones(3, bool),
                  meta=dict(t_lidar=np.array([100.0, 200.0, 300.0])))
    return q, m, (TrA, TdA, TrB, TdB, Tm)


def _key(qi, mi, direction='c2l'):
    qref, mref = A.FrameRef('vivid', 'qseq', qi), A.FrameRef('vivid', 'mapseq', mi)
    return A.PairKey.for_direction(direction, qref, mref, lambda r, role: 'cam', lambda r, role: 'dep', 'm')


def test_pass_bookkeeping():
    q, m, (TrA, TdA, TrB, TdB, Tm) = _toy_tables()
    # c2l: a = query RGB, b = map depth. Map row 0 (t = 100) is inside pass A, row 2 (t = 300) inside pass B.
    assert np.allclose(G.gt_relative(_key(0, 0), q, m), np.linalg.inv(TrA) @ Tm[0])
    assert np.allclose(G.gt_relative(_key(0, 2), q, m), np.linalg.inv(TrB) @ Tm[2])
    # l2c: a = map RGB, b = query depth (pass of the map row again)
    assert np.allclose(G.gt_relative(_key(0, 2, 'l2c'), m, q), np.linalg.inv(Tm[2]) @ TdB)
    # map row 1 (t = 200) lies outside both passes: refused, unless the outside rule is asked for explicitly
    with pytest.raises(ValueError, match='outside every database pass'):
        G.gt_relative(_key(0, 1), q, m)
    T, lab = G.gt_relative_pass(_key(0, 1), q, m, allow_outside=True)
    assert lab == 'outside:mapseq:kf0-10' and np.allclose(T, np.linalg.inv(TrA) @ Tm[1])   # nearest in time: A
    # keyframe distance follows the same pass (outside -> nearest pass, labelled)
    qs = A.SideRef(A.FrameRef('vivid', 'qseq', 0), 'rgb', 'cam')
    ms = A.SideRef(A.FrameRef('vivid', 'mapseq', 2), 'depth', 'dep')
    d, lab = G.kf_dist_pass(qs, ms, q, m)
    assert lab == 'mapseq:kf40-50' and abs(d - abs(20.0 - 5.0)) < 1e-12
    assert abs(G.kf_dist(qs, ms, q, m) - 15.0) < 1e-12
    # a row without per-pass GT has no GT (KeyError), and another map session is refused (no mixing of worlds)
    with pytest.raises(KeyError):
        G.gt_relative(_key(1, 0), q, m)
    other = dataclasses.replace(m, seq='otherseq', world_id='vivid:otherseq')
    k = A.PairKey.for_direction('c2l', A.FrameRef('vivid', 'qseq', 0), A.FrameRef('vivid', 'otherseq', 0),
                                lambda r, role: 'cam', lambda r, role: 'dep', 'm')
    with pytest.raises(ValueError):
        G.gt_relative(k, q, other)
    # ordinary tables are unchanged
    m2 = dataclasses.replace(m, seq='mapseq')
    k2 = A.PairKey.for_direction('c2l', A.FrameRef('vivid', 'mapseq', 0), A.FrameRef('vivid', 'mapseq', 2),
                                 lambda r, role: 'cam', lambda r, role: 'dep', 'm')
    assert np.allclose(G.gt_relative(k2, m2, m2), np.linalg.inv(Tm[0]) @ Tm[2])
    assert G.gt_relative_pass(k2, m2, m2)[1] is None


# ── gate (toy metrics) and the strict row rule ───────────────────────────────────────────────────────────────

def test_gate_rule():
    from lc2rerun.tools import xsession_gt as X
    ok = {'cons_t_max_m': 0.01, 'cons_r_max_deg': 0.05, 'fitness_0.5': 0.9, 'rmse_pl_0.25': 0.06, 'sd_t_max_m': 0.001,
          'corr_vs_prior': [0.3, 0.4]}
    assert X.gate(ok)['all']
    for k, v, g in (('cons_t_max_m', 0.051, 'G1'), ('cons_r_max_deg', 0.21, 'G1'), ('fitness_0.5', 0.49, 'G2'),
                    ('rmse_pl_0.25', 0.101, 'G3'), ('sd_t_max_m', 0.021, 'G4'), ('corr_vs_prior', [2.01, 0.1], 'G5'),
                    ('corr_vs_prior', [0.1, 2.01], 'G5')):
        r = X.gate(dict(ok, **{k: v}))
        assert not r[g] and not r['all'], (k, v)
        assert all(r[x] for x in ('G1', 'G2', 'G3', 'G4', 'G5') if x != g)
    spec = X.gate_spec()
    assert spec['gate'] == X.GATE and spec['r_map_m'] == 40.0 and 'strict' in spec['icp']
    gate_file = GT3 / 'xsession' / 'gate.json'
    if gate_file.exists():                      # the gate written before any row was registered is the one used
        assert json.loads(gate_file.read_text())['gate'] == X.GATE


def test_gate_g6_continuity():
    """G6 (amendment 2026-10-18): a (row, pass) passing G1-G5 must agree with every adjacent row registered to the
    same pass and passing G1-G5 (evaluated at the row's position) within 0.30 m, with at least one such neighbour."""
    from lc2rerun.tools import xsession_gt as X
    assert X.GATE_G6 == dict(cont_t_m=0.30, cont_dt_s=1.0)
    assert 'G6' in X.GATE_TEXT and X.gate_spec()['gate_g6'] == X.GATE_G6 and 'G6' in X.gate_spec()['amended']

    def T(x, y=0.0):
        M = np.eye(4)
        M[0, 3], M[1, 3] = x, y
        return M.tolist()

    def row(r, t, x, shift=0.0, ok=True, kf=(100, 120)):
        p = dict(pass_i=0, kf_range=list(kf), gate=dict(all=ok), T_map_seq=T(10.0 + shift))
        return dict(row=r, t_lidar=t, T_q=T(x), passes=[p])

    recs = {10: row(10, 0.0, 0.0), 11: row(11, 0.5, 5.0), 12: row(12, 1.0, 10.0, shift=1.0), 13: row(13, 1.5, 15.0),
            14: row(14, 2.0, 20.0, shift=0.29), 20: row(20, 5.0, 50.0), 21: row(21, 5.5, 55.0, ok=False),
            30: row(30, 9.0, 90.0), 31: row(31, 10.5, 95.0, shift=5.0),                 # > 1 s apart: not neighbours
            40: row(40, 12.0, 120.0), 41: row(41, 12.5, 125.0, shift=2.0, kf=(300, 320))}   # another pass
    c = X.continuity(recs)
    assert c[(10, 0)]['G6'] and c[(10, 0)]['nbs'] == [11] and abs(c[(10, 0)]['cont_t_m']) < 1e-12
    assert not c[(11, 0)]['G6'] and abs(c[(11, 0)]['cont_t_m'] - 1.0) < 1e-9        # max over both neighbours
    assert not c[(12, 0)]['G6'] and not c[(13, 0)]['G6']
    assert abs(c[(14, 0)]['cont_t_m'] - 0.29) < 1e-9 and c[(14, 0)]['G6']              # only row 13: 0.29 <= 0.30
    assert not c[(20, 0)]['G6'] and c[(20, 0)]['n_nb'] == 0                          # neighbour fails G1-G5
    assert (21, 0) not in c                                                         # not evaluated (fails G1-G5)
    assert not c[(30, 0)]['G6'] and c[(30, 0)]['n_nb'] == 0                          # 1.5 s apart
    assert c[(40, 0)]['n_nb'] == 0 and c[(41, 0)]['n_nb'] == 0                       # passes do not overlap
    # evaluated at the row's own position: a rotated neighbour alignment differs there by (R - I) x + dt
    a = 1e-3
    Rz = np.eye(4)
    Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    recs2 = {1: row(1, 0.0, 100.0), 2: row(2, 0.5, 105.0)}
    recs2[2]['passes'][0]['T_map_seq'] = (Rz @ np.array(T(10.0))).tolist()
    c2 = X.continuity(recs2)
    A2 = Rz @ np.array(T(10.0))
    x1 = np.array([100.0, 0.0, 0.0])
    expect = np.linalg.norm((A2[:3, :3] @ x1 + A2[:3, 3]) - (x1 + [10.0, 0.0, 0.0]))
    assert expect > 0.1 and abs(c2[(1, 0)]['cont_t_m'] - expect) < 1e-9


def test_gate_g7_database_agreement():
    """G7 (amendment 2026-10-18): the pairwise ICP of the query scan placed by the GT against the nearest database
    rows' own scans must move the query sensor by <= 0.30 m and <= 1.0 deg (rows with fitness < 0.5 not used; at
    least one usable database row)."""
    from lc2rerun.tools import xsession_gt as X
    assert X.GATE_G7['k'] == 2 and X.GATE_G7['corr_t_m'] == 0.30 and X.GATE_G7['corr_r_deg'] == 1.0
    assert 'G7' in X.GATE_TEXT and X.gate_spec()['gate_g7'] == X.GATE_G7 and 'G7' in X.gate_spec()['amended']

    def c(t, r=0.1, f=0.8):
        return dict(db_row=1, dist_m=3.0, corr_t_m=t, corr_r_deg=r, fitness_0p5=f, sd_t_max_m=0.001)

    assert X.pairs_gate([c(0.02), c(0.29)])['G7']
    g = X.pairs_gate([c(0.02), c(0.31)])
    assert not g['G7'] and abs(g['pair_t_m'] - 0.31) < 1e-12 and g['n_valid'] == 2
    assert not X.pairs_gate([c(0.02, r=1.01)])['G7']
    assert X.pairs_gate([c(0.02), c(2.0, f=0.49)])['G7']                    # low-overlap row not used
    assert not X.pairs_gate([c(0.02, f=0.3)])['G7']                         # database rows near, none usable
    g0 = X.pairs_gate([])                                                   # no database row within 15 m
    assert g0['G7'] and not g0['applicable'] and g0['n_valid'] == 0


def _toy_xs_file(tmp_path, ad, seq, mapseq, fail_every=10, n_pass=2):
    """A GT v3 file for seq whose pool rows all have an identity-like alignment; every fail_every-th row fails."""
    ft = ad.frame_table(seq)
    pool = ad.invariant_pool(seq)[0]
    rows = {}
    for j, r in enumerate(pool):
        rows[str(r)] = dict(t_lidar=ft.frames[r].t_lidar, status='ok', row_pass=(j % fail_every != 3),
                            passes=[dict(pass_i=k, pass_id=f'{mapseq}:kf{100 * k}-{100 * k + 5}',
                                         db_lidar_t=[1e9 + k, 1e9 + k + 1], T_map_seq=np.eye(4).tolist(),
                                         gate=dict(all=True)) for k in range(n_pass)])
    blob = dict(format=V.XS_FORMAT, kind='per_row_per_pass',
                sessions={seq: dict(map=mapseq, convention='stamp', clocks={}, rows=rows)})
    p = tmp_path / 'xs.json'
    p.write_text(json.dumps(blob))
    return p, pool, rows


@needs_data
def test_per_pass_tables_and_frozen_draw(tmp_path):
    """Adapter bookkeeping with a toy GT v3 file: rows failing the gate lose their GT; the query pool is the invariant
    pool & the gate rows; the draw (RandomState 46, 200) is frozen under a key that includes the gate rows."""
    work = str(tmp_path / 'work')
    roots = dataclasses.replace(BASE.roots, work=work)
    seq = 'campus_val1'
    c_within = dataclasses.replace(cfg_with(eval_seqs=[seq]), roots=roots)
    ad0 = V.make_adapter(c_within)
    p, pool, rows = _toy_xs_file(tmp_path, ad0, seq, 'campus_day1')
    c = dataclasses.replace(cfg_with(eval_seqs=[seq], db='cross:train', alignment_file=str(p)), roots=roots)
    ad = V.make_adapter(c)
    gt = ad.gt_table(seq)
    pp = gt.meta['per_pass']
    gate_rows = [int(r) for r, v in rows.items() if v['row_pass']]
    assert gt.world_id == 'vivid:campus_day1#perpass:campus_val1'
    assert sorted(pp['rows']) == sorted(r for r in gate_rows if ad0.gt_table(seq).has_rgb[r])
    assert all(len(v) == 2 and v[0]['primary'] for v in pp['rows'].values())
    bad = [int(r) for r, v in rows.items() if not v['row_pass']]
    assert not gt.has_rgb[bad].any() and not gt.has_dep[bad].any()
    assert ad.gate_rows(seq) == sorted(gate_rows)
    pool2, meta = ad.invariant_pool(seq)
    assert meta['pool'] == 'invariant&gate' and pool2 == [r for r in pool if r in set(gate_rows)]
    q = ad.queries(seq)
    assert len(q.idx) == 200 and set(q.idx) <= set(gate_rows)
    local = sorted(np.random.RandomState(46).choice(len(pool2), 200, replace=False).tolist())
    assert q.meta['drawn'] == [pool2[i] for i in local]
    path = ad.freeze_queries(seq)
    assert path.exists() and json.loads(path.read_text())['rows'] == q.meta['drawn']
    assert path != V.make_adapter(c_within)._frozen_path(seq, c.vivid.queries)          # gate rows in the key
    # the old single-transform format is refused under protocol new
    old = tmp_path / 'old.json'
    old.write_text(json.dumps({seq: dict(map='campus_day1', T_map_seq=np.eye(4).tolist())}))
    with pytest.raises(A.ConfigError, match='legacy-only'):
        V.make_adapter(dataclasses.replace(cfg_with(eval_seqs=[seq], db='cross:train', alignment_file=str(old)),
                                           roots=roots)).gt_table(seq)
    # the database table carries t_lidar and keeps its own world
    gm = ad.gt_table('campus_day1')
    assert gm.world_id == 'vivid:campus_day1' and len(gm.meta['t_lidar']) == len(ad.frame_table('campus_day1'))


# ── GT tables use the clocks (real data) ─────────────────────────────────────────────────────────────────────

@needs_clocks
def test_gt_tables_use_the_clocks():
    seq = 'campus_val1'
    img = A.VividCameraSource(match={'campus': 'img', 'city': 'img'}, retrieval={'campus': 'img', 'city': 'img'},
                              train={'campus': 'img', 'city': 'img'})
    c = cfg_with(eval_seqs=[seq], dt_source='diag', pose_time='diag', diag_file=str(CLOCKS), pose_clock='linear_fit',
                 camera_source=img)
    ad = V.make_adapter(c)
    ft, gt = ad.frame_table(seq), ad.gt_table(seq)
    blob = json.loads(CLOCKS.read_text())['sessions'][seq]
    a, b = V.diag_clock_ab(blob['camera_dt']['rigid'])
    a_s, _ = V.diag_clock_ab(blob['dt_slam'])
    e = V.diag_clock_at(blob['dt_slam'], blob['t_ref']) - V.diag_clock_at(blob['camera_dt']['rigid'], blob['t_ref'])
    S = ad._seq(seq)
    img_ts, _ = ad._img_index(seq, 'img')
    clk = ad.pose_clock(seq)
    T_lr = ad.calibration.T_lidar_rgb
    for i in (50, 300, 600):
        f = ft.frames[i]
        k = int(V.nearest_idx(img_ts, f.t_lidar + a + b * f.t_lidar)[0])
        assert f.t_cam == img_ts[k]                                       # image pairing: rigid clock
        Td = V.interp_slam(S.P, clk(f.t_lidar - e), 1.0) @ T_lr
        Tr = V.interp_slam(S.P, clk((f.t_cam - a_s) / (1 + b)), 1.0) @ T_lr
        assert np.allclose(gt.T_w_dep[i], Td, atol=1e-9) and np.allclose(gt.T_w_rgb[i], Tr, atol=1e-9)
    v = ad.cam_variant(seq, 'match')
    assert abs(v.dt - a) < 1e-9 and abs(v.drift - b) < 1e-15 and 'drift=84.1720ppm' in v.id()
    # the GT of another run's image (GR-1 re-score): equals the table where the image is the row's own
    for i in (50, 300):
        assert np.allclose(ad.rgb_pose_at_image(seq, ft.frames[i].t_cam), gt.T_w_rgb[i], atol=1e-9)
    assert gt.meta['pose_time'] == 'diag' and 'pose_time' in ft.rule
    # the default config is untouched (GT id as frozen by the earlier frames run)
    assert V.make_adapter(BASE).gt_table(seq).gt_id == 'b66b89640d5863fa'


# ── regression against the probes ────────────────────────────────────────────────────────────────────────────

@needs_data
@pytest.mark.skipif(not (PROBE_DT / 'curves_campus_val1.npz').exists(), reason='dt probe missing')
def test_dt_diag_reproduces_probe_curves(tmp_path):
    from lc2rerun.tools import dt_diag as D
    cfg = cfg_with(pose_clock='const_pose0_minus_range0')      # the probe's campus clock (c = 0)
    D.run_curves(cfg, 'campus_val1', tmp_path, bins=50, limit=1)
    pj = json.loads((PROBE_DT / 'curves_campus_val1.json').read_text())
    pz = np.load(PROBE_DT / 'curves_campus_val1.npz')
    ks = [s['k'] for s in pj['samples'] if 'error' not in s]
    for f in (tmp_path / 'curves' / 'campus_val1').glob('k*.npz'):
        z = np.load(f)
        i = ks.index(json.loads(str(z['meta']))['k'])
        assert np.array_equal(z['rigid'], pz['rigid'][i]) and np.array_equal(z['deskew'], pz['deskew'][i])


@needs_data
@pytest.mark.skipif(not (PROBE_XS / 'regate_strict_city_val1_to_city_day1.json').exists()
                    or not (GT3 / 'xsession' / 'cache' / 'city_day1' / 'done.json').exists(),
                    reason='xsession probe or GT v3 caches missing')
def test_xsession_reproduces_probe_strict_icp():
    """Same caches (the probe's are bit-identical: kf / off / T checked here), the probe's query scan and pass map
    ('stamp' convention), strict ICP from the probe's loose solution -> the probe's strict solution."""
    from lc2rerun.tools import xsession_gt as X
    out = GT3 / 'xsession'
    z = np.load(PROBE_XS / 'cache' / 'city_day1_kf.npz')
    d = X.cache_dir(out, 'city_day1')
    assert np.array_equal(np.load(d / 'kf.npy'), z['kf']) and np.array_equal(np.load(d / 'off.npy'), z['off'])
    assert np.array_equal(np.load(d / 'T.npy'), z['T'])
    rg = json.loads((PROBE_XS / 'regate_strict_city_val1_to_city_day1.json').read_text())
    pq = {r['qi']: r for r in json.loads((PROBE_XS / 'perquery_city_val1_to_city_day1.json').read_text())['queries']}
    DBs, Qs = X.Session('city_day1', BASE.roots.vivid), X.Session('city_val1', BASE.roots.vivid)
    DB = X.KFMap('city_day1', out, DBs, 'stamp')
    r = next(x for x in rg['rows'] if x['qi'] == 8)            # unique strict optimum (basin 0)
    rec = pq[r['qi']]
    p = rec['passes'][r['pass_i']]
    k_pcd = int(np.argmin(np.abs(Qs.pcd_ts - rec['t_lidar'])))
    src_pts = np.asarray(X.o3d_cloud(Qs.scan_points(k_pcd, deskew=True), 0.25).points)
    tgt = X.Target(DB.assemble(np.arange(p['db_kf_range'][0], p['db_kf_range'][1] + 1), 0.2))
    T = X.icp(X.o3d_cloud(src_pts), tgt, np.array(p['T_l']))
    dt_, dr_ = X.dev(np.array(r['T_strict']), T)
    assert dt_ < 1e-3 and dr_ < 0.01
    assert abs(X.metrics(src_pts, tgt, T)['fitness_0.5'] - r['strict']['fitness_0p5']) < 1e-3


@pytest.mark.skipif(not XS_FILE.exists() or not CLOCKS.exists(), reason='GT v3 file not built yet')
def test_gt_v3_file_and_protocol_configs():
    from lc2rerun import config as CF
    blob = json.loads(XS_FILE.read_text())
    assert blob['format'] == V.XS_FORMAT
    for q in ('campus_val1', 'campus_day2', 'city_val1', 'city_val2', 'campus_val2', 'city_day2'):
        s = blob['sessions'][q]
        assert s['map'] == ('campus_day1' if q.startswith('campus') else 'city_day1')
        assert s['convention'] == 'slam' and s['clocks']['sha256']
        n_pass = sum(1 for v in s['rows'].values() if v['row_pass'])
        assert n_pass >= 200, (q, n_pass)
        assert s['gate']['gate_g6'] == {'cont_t_m': 0.30, 'cont_dt_s': 1.0}
        assert s['gate']['gate_g7']['corr_t_m'] == 0.30 and s['gate']['gate_g7']['corr_r_deg'] == 1.0
        assert s['summary']['g7']['rows_without_pairs_file'] == 0, q
        for v in s['rows'].values():                       # strict rule over G1-G7: a passing row passes on every pass
            assert v['row_pass'] == (bool(v['passes']) and all(p['gate']['all'] for p in v['passes']))
            for p in v['passes']:
                assert p['gate']['all'] == (all(p['gate'][g] for g in ('G1', 'G2', 'G3', 'G4', 'G5')) and
                                            p['gate']['G6'] is True and p['gate']['G7'] is True)
                if p['gate']['all']:
                    assert p['cont_t_m'] is not None and p['cont_t_m'] <= 0.30 and p['cont_nbs']
                    if p['pair_applicable']:
                        assert p['pair_t_m'] is not None and p['pair_t_m'] <= 0.30 and p['pair_r_deg'] <= 1.0
            if v['row_pass']:
                assert v['g7_verified'] and any(p['pair_t_m'] is not None for p in v['passes'])
    for name in ('protocol_20261017.yaml', 'free_20261017.yaml', 'select_q15.yaml'):
        cfg = CF.load_config([str(ROOT / 'configs' / name)])
        assert cfg.vivid.dt_source == 'diag' and cfg.vivid.pose_time == 'diag' and cfg.vivid.db == 'cross:train'
        assert Path(cfg.vivid.alignment_file) == XS_FILE
