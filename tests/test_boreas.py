"""Boreas adapter on the real data (CPU, about a minute at high load). Run from the rerun root:
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m pytest -q -p no:cacheprovider tests/test_boreas.py

What is checked against independent sources (not against the adapter itself):
  * calibration identity across the six local drives, lever arm, mounting vertical;
  * frame counts and the download rule (camera_poses.csv rows [::25]);
  * GT: applanix camera vs LiDAR poses (gate G-B1 statistic; the inverted calibration gives about 0.91 m / 163 deg),
    and the meansub/lora relative-GT formulas of both directions, bit for bit;
  * pose parsing against pyboreas get_transform and the old csv/float parse, bit for bit;
  * depth renders against boreas_pipeline_meansub.lidar_to_depth_proper + infill and boreas_train_lora.lidar_to_depth,
    camera images against cv2.imread + cv2.resize, bit for bit;
  * the legacy cache layout against the DINOv2 feature_cache files (timestamps, positions) and against every stored
    keyframe distance (gt_dist) of meansub_pipeline_*.pt and lora_pipeline_*.pt (queries, DB, sensor positions).
Writes only under tests/.tmp_boreas (removed afterwards).
"""
import ast
import importlib.util
import itertools
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lc2rerun import api as A  # noqa: E402
from lc2rerun.datasets import boreas as B  # noqa: E402

ROOTS = A.RootsCfg()
BOREAS = Path(ROOTS.boreas)
EXP = Path(ROOTS.experiments)
RES = EXP / 'boreas_results'
TMP = ROOT / 'tests' / '.tmp_boreas'
MAP = 'boreas-2020-11-26-13-58'
SEASONS = {'winter': 'boreas-2021-01-26-11-22', 'spring': 'boreas-2021-04-29-15-55',
           'summer': 'boreas-2021-08-05-13-34', 'fall': 'boreas-2021-11-02-11-16'}
OTHER = 'boreas-2021-01-26-10-59'

pytestmark = pytest.mark.skipif(not (BOREAS / MAP).is_dir(), reason='Boreas raw data not mounted')


def _cfg(run_id='test_boreas', **kw):
    return A.RunConfig(run_id=run_id, **kw)


def _legacy_cfg(profile='boreas_meansub', pop='full_cached'):
    return A.RunConfig(run_id='test_boreas_legacy', protocol=f'old:{profile}',
                       boreas=A.BoreasCfg(query_rule=A.QueryRule('step_subset', n=200), retrieval_population=pop))


@pytest.fixture(scope='module')
def ad():
    return B.make_adapter(_cfg())


@pytest.fixture(scope='module')
def leg():
    return B.make_adapter(_legacy_cfg())


@pytest.fixture()
def tmpdir_rerun():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


def _legacy_fns(script, names):
    """Functions of a read-only legacy script, exec'd from its source (no top-level side effects)."""
    import cv2
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    src = EXP / script
    tree = ast.parse(src.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in body} == set(names), (script, names)
    ns = dict(np=np, cv2=cv2, Image=Image, distance_transform_edt=distance_transform_edt, Path=Path, MAX_DEPTH=80.0,
              INFILL_PX=15, DEPTH_INFILL_PX=15)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), 'exec'), ns)
    return ns


def _pyboreas_get_transform():
    """pyboreas.utils.utils.get_transform without running the pyboreas package __init__ (about 16 s of imports)."""
    spec = importlib.util.find_spec('pyboreas')
    if spec is None:
        pytest.skip('pyboreas not installed')
    saved = {k: v for k, v in sys.modules.items() if k == 'pyboreas' or k.startswith('pyboreas.')}
    pkg = types.ModuleType('pyboreas')
    pkg.__path__ = list(spec.submodule_search_locations)
    sys.modules['pyboreas'] = pkg
    try:
        from pyboreas.utils.utils import get_transform
    finally:
        for k in [k for k in sys.modules if k == 'pyboreas' or k.startswith('pyboreas.')]:
            del sys.modules[k]
        sys.modules.update(saved)
    return get_transform


# ── contract ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_contract(ad):
    assert A.check_conformance('lc2rerun.datasets.boreas') == []
    assert isinstance(ad, A.DatasetAdapter) and ad.name == 'boreas'
    assert ad.sequences('map') == [MAP] and ad.sequences('eval') == list(SEASONS.values())
    assert ad.sequences('train') == [MAP]


# ── calibration ───────────────────────────────────────────────────────────────────────────────────────────────

def test_calibration_identity_and_mounting(ad):
    drives = [MAP, OTHER] + list(SEASONS.values())
    T0, P0 = (np.loadtxt(BOREAS / MAP / 'calib' / f) for f in ('T_camera_lidar.txt', 'P_camera.txt'))
    for d in drives:
        T, P = (np.loadtxt(BOREAS / d / 'calib' / f) for f in ('T_camera_lidar.txt', 'P_camera.txt'))
        assert np.array_equal(T, T0) and np.array_equal(P, P0), d
    assert ad.validate() == []
    assert abs(ad.lever_arm_m() - 0.6759) < 1e-3                      # PROVENANCE: 0.68 m lever arm
    g = ad.mounting_vertical(MAP)
    assert abs(np.linalg.norm(g) - 1) < 1e-12
    assert np.degrees(np.arccos(abs(g @ np.array([0.0, -1.0, 0.0])))) < 2.0   # LiDAR z = camera -y within 2 deg


def test_validate_refusals(tmpdir_rerun):
    od = B.make_adapter(_cfg(boreas=A.BoreasCfg(lora_train='other_drive')))
    assert od.sequences('train') == [OTHER]
    probs = od.validate()
    assert any(OTHER in p and 'applanix' in p for p in probs), probs
    with pytest.raises(A.ConfigError):
        od.train_rows(MAP, 'lora')
    odo = B.make_adapter(_cfg(depth=A.DepthCfg(variant='acc5', acc_query_side='odometry')))
    assert any('odometry' in p for p in odo.validate())
    new_step = B.make_adapter(_cfg(boreas=A.BoreasCfg(query_rule=A.QueryRule('step_subset', n=200))))
    assert any('legacy-only' in p for p in new_step.validate())
    fc = B.make_adapter(_cfg(boreas=A.BoreasCfg(retrieval_population='full_cached')))
    assert any('full_cached' in p for p in fc.validate())
    assert any('DINOv2' in p for p in B.make_adapter(_cfg(retrieval=A.RetrievalCfg(backbone='dinov2_vitb14'))).validate())
    assert any('int16' in p for p in B.make_adapter(_cfg(boreas=A.BoreasCfg(render_scale=1.0))).validate())
    # a drive whose calibration differs is refused (fake tree: copies of the real calibration, one value changed)
    fake = tmpdir_rerun / 'boreas'
    for d in [MAP] + list(SEASONS.values()):
        for sub in ('camera', 'lidar', 'applanix', 'calib'):
            (fake / d / sub).mkdir(parents=True)
        for s in ('camera', 'lidar'):
            (fake / d / 'applanix' / f'{s}_poses.csv').write_text('GPSTime\n')
        for f in ('T_camera_lidar.txt', 'P_camera.txt'):
            shutil.copy(BOREAS / d / 'calib' / f, fake / d / 'calib' / f)
    P = np.loadtxt(fake / SEASONS['fall'] / 'calib' / 'P_camera.txt')
    P[0, 0] += 1.0
    np.savetxt(fake / SEASONS['fall'] / 'calib' / 'P_camera.txt', P)
    bad = B.make_adapter(_cfg(roots=A.RootsCfg(boreas=str(fake), work=str(tmpdir_rerun / 'work'))))
    assert any('calibration of ' + SEASONS['fall'] in p for p in bad.validate())


# ── rows ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_frame_counts_and_download_rule(ad):
    mp = ad.frame_table(MAP)
    assert len(mp) == 9984 and len(mp.gt_rows()) == 9984                     # every scan has a pose and a camera
    assert all(abs(f.extra['dt_us']) <= 50000 for f in mp.frames)
    assert [f.extra['scan_file_idx'] for f in mp.frames] == list(range(9984))
    want = {'winter': (566, 547), 'spring': (429, 413), 'summer': (448, 431), 'fall': (397, 383)}
    for season, drive in SEASONS.items():
        ft = ad.frame_table(drive)
        assert (len(ft), len(ft.gt_rows())) == want[season], season
        cp_ts, _ = B.read_pose_csv(BOREAS / drive / 'applanix' / 'camera_poses.csv')
        assert [f.extra['ts_cam_us'] for f in ft.frames] == [int(t) for t in cp_ts[::25]], season
        assert all(f.t_ref == f.t_cam and f.extra['anchor'] == 'camera' for f in ft.frames)
        assert all((f.scan_path is None) == (not f.has_gt_dep) for f in ft.frames)
        assert all(abs(f.extra['dt_us']) <= 50000 for f in ft.frames if f.has_gt_dep)
    # winter is fully downloaded: the rule equals the old get_files(...)[::25]
    old = B.get_files(BOREAS / SEASONS['winter'], 'camera', 'png')[::25]
    assert [f.extra['ts_cam_us'] for f in ad.frame_table(SEASONS['winter']).frames] == [t for t, _ in old]
    # deterministic across adapters
    assert B.make_adapter(_cfg('again')).frame_table(MAP).hash() == mp.hash()


def test_list_files_equals_get_files():
    for d, s, e in ((MAP, 'camera', 'png'), (MAP, 'lidar', 'bin'), (SEASONS['spring'], 'camera', 'png')):
        ts, paths = B.list_files(BOREAS / d, s, e)
        old = B.get_files(BOREAS / d, s, e)
        assert [int(t) for t in ts] == [t for t, _ in old] and paths == [str(p) for _, p in old]


def test_database_and_train_rows(ad):
    dbs = {d: ad.db(SEASONS['winter'], d) for d in B.DIRECTIONS}
    refs = dbs['c2l'].refs
    assert len(refs) == 1997 and all(dbs[d].refs == refs for d in dbs)        # one DB for every direction
    mp = ad.frame_table(MAP)
    assert all(r.seq == MAP and mp.frames[r.idx].has_gt and mp.frames[r.idx].extra['scan_file_idx'] % 5 == 0
               for r in refs)
    assert ad.db(SEASONS['fall'], 'l2c').refs == refs
    assert ad.train_rows(MAP, 'lora') == refs                                 # map_whole: LoRA rows = DB rows
    assert ad.train_rows(SEASONS['winter'], 'vocab') == refs
    assert len(ad.train_rows(MAP, 'query_mean')) == 1997 == len(ad.train_rows(MAP, 'plaus_bounds'))
    with pytest.raises(ValueError):
        ad.db(MAP, 'c2l')
    with pytest.raises(ValueError):
        ad.queries(MAP)
    f20 = B.make_adapter(_cfg(boreas=A.BoreasCfg(lora_train='map_first20')))
    tr, db = f20.train_rows(MAP, 'lora'), f20.db(SEASONS['winter'], 'c2l').refs
    assert (len(tr), len(db)) == (399, 1598) and not set(tr) & set(db)          # boreas_train_lora TRAIN_RATIO 0.2
    assert max(mp.frames[r.idx].t_ref for r in tr) < min(mp.frames[r.idx].t_ref for r in db)


# ── queries ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_route_uniform_unit():
    sel, info = B.route_uniform(np.arange(1000.0), 10)
    assert len(sel) == 10 and info['max_target_err_m'] <= 0.5 and sel == sorted(set(sel))
    assert B.route_uniform(np.arange(5.0), 10)[0] == list(range(5))
    rng = np.random.default_rng(3)
    for _ in range(20):                                   # DP equals brute force (least total error, distinct, ordered)
        arc = np.sort(rng.uniform(0, 100, 11))
        n = 4
        sel, _ = B.route_uniform(arc, n)
        tg = arc[0] + (np.arange(n) + 0.5) * (arc[-1] - arc[0]) / n
        best = min(itertools.combinations(range(len(arc)), n), key=lambda c: np.abs(arc[list(c)] - tg).sum())
        assert np.isclose(np.abs(arc[sel] - tg).sum(), np.abs(arc[list(best)] - tg).sum())
        assert sel == sorted(set(sel))


def test_queries_route_uniform(ad):
    again = B.make_adapter(_cfg('again2'))
    for season, drive in SEASONS.items():
        q = ad.queries(drive)
        ft = ad.frame_table(drive)
        assert len(q.idx) == 200 and q.idx == sorted(set(q.idx)) and q.seq == drive, season
        assert all(ft.frames[i].has_gt for i in q.idx)
        assert q.idx == again.queries(drive).idx and q.hash() == again.queries(drive).hash()
        m = q.meta
        assert 7800 < m['route_m'] < 8100 and m['mean_target_err_m'] < 15 and m['max_gap_m'] < 3 * m['spacing_m']
        assert m['first_m'] < 60 and m['last_m'] < 60                     # covers the whole route (fall included)
        assert ad.queries_for(drive, 'l2c').idx == q.idx                 # L->C uses each anchor's scan
        assert ad.retrieval_queries(drive, 'c2l').idx == q.idx
    al = B.make_adapter(_cfg(boreas=A.BoreasCfg(query_rule=A.QueryRule('all_local'), retrieval_population='all_local')))
    assert [len(al.queries(d).idx) for d in SEASONS.values()] == [547, 413, 431, 383]
    assert len(al.retrieval_queries(SEASONS['winter'], 'l2c').idx) == 547


# ── ground truth ──────────────────────────────────────────────────────────────────────────────────────────────

def test_gt_against_applanix_and_old_formulas(ad):
    g = ad.gt_consistency(MAP)
    gi = ad.gt_consistency(MAP, invert_calib=True)
    assert g['n'] > 1000 and g['median_m'] <= 0.05 and g['median_deg'] <= 0.05, g
    assert gi['median_m'] > 0.5 and gi['median_deg'] > 90, gi              # sensitivity: inverted calibration
    for drive in SEASONS.values():
        gq = ad.gt_consistency(drive)
        assert gq['n'] >= 10 and gq['median_m'] <= 0.05 and gq['median_deg'] <= 0.05, gq
    T_cl, _ = B.load_calib(BOREAS / MAP)
    T_lc = np.linalg.inv(T_cl)
    gm = ad.gt_table(MAP)
    gw = ad.gt_table(SEASONS['winter'])
    assert gm.world_id == gw.world_id == 'boreas:enu'
    # lever arm between the LiDAR sensor position and the camera centre at LiDAR time, every map row
    d = np.linalg.norm(gm.legacy['sensor_pos_dep'] - gm.T_w_dep[:, :3, 3], axis=1)
    assert np.allclose(d, ad.lever_arm_m(), atol=1e-9)
    assert np.array_equal(gm.legacy['sensor_pos_rgb'], gm.T_w_rgb[:, :3, 3])
    # old relative GT, both directions (boreas_pipeline_meansub.py:386-394), bit for bit
    # applanix poses read independently of the adapter (csv + float + get_transform, i.e. load_poses_csv), only
    # for the rows used; test_pose_parser_bit_identical ties get_transform to pyboreas
    def poses(drive, sensor, want):
        import csv
        with open(BOREAS / drive / 'applanix' / f'{sensor}_poses.csv') as fh:
            r = csv.reader(fh)
            next(r)
            return {int(row[0]): B.get_transform([float(v) for v in row]) for row in r if int(row[0]) in want}
    fm, fw = ad.frame_table(MAP).frames, ad.frame_table(SEASONS['winter']).frames
    pairs = ((3, 1200), (100, 50), (400, 7000))
    cam_m = poses(MAP, 'camera', {fm[d].extra['ts_cam_us'] for _, d in pairs})
    lid_m = poses(MAP, 'lidar', {fm[d].extra['ts_lidar_us'] for _, d in pairs})
    cam_w = poses(SEASONS['winter'], 'camera', {fw[q].extra['ts_cam_us'] for q, _ in pairs})
    lid_w = poses(SEASONS['winter'], 'lidar', {fw[q].extra['ts_lidar_us'] for q, _ in pairs})
    for qi, di in pairs:
        q, db = fw[qi], fm[di]
        old_c2l = np.linalg.inv(cam_w[q.extra['ts_cam_us']]) @ (lid_m[db.extra['ts_lidar_us']] @ T_lc)
        assert np.array_equal(np.linalg.inv(gw.T_w_rgb[qi]) @ gm.T_w_dep[di], old_c2l)
        old_l2c = np.linalg.inv(cam_m[db.extra['ts_cam_us']]) @ (lid_w[q.extra['ts_lidar_us']] @ T_lc)
        assert np.array_equal(np.linalg.inv(gm.T_w_rgb[di]) @ gw.T_w_dep[qi], old_l2c)
    assert not gw.has_dep.all() and np.isnan(gw.T_w_dep[~gw.has_dep]).all()


def test_pose_parser_bit_identical():
    pb = _pyboreas_get_transform()
    import csv
    for drive, sensor in ((MAP, 'lidar'), (SEASONS['winter'], 'camera')):
        path = BOREAS / drive / 'applanix' / f'{sensor}_poses.csv'
        ts, vals = B.read_pose_csv(path)
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            rows = [[float(v) for v in row] for row in r]
        assert np.array_equal(vals, np.asarray(rows))
        for i in range(0, len(rows), 7):
            assert np.array_equal(B.get_transform(vals[i]), pb(rows[i])), (drive, sensor, i)


# ── pixels ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_render_and_rgb_bit_identical(ad):
    import cv2
    ms = _legacy_fns('boreas_pipeline_meansub.py', ['load_calib', 'scale_K', 'lidar_to_depth_proper', 'infill'])
    tr = _legacy_fns('boreas_train_lora.py', ['lidar_to_depth'])
    T_cl, K0 = ms['load_calib'](BOREAS / MAP)
    K = ms['scale_K'](K0, 0.4)
    dv = ad.depth_variant(MAP, 'db')
    cv = ad.cam_variant(MAP, 'match')
    rows = [(MAP, 0), (MAP, 4321)] + [(SEASONS[s], next(f.idx for f in ad.frame_table(SEASONS[s]).frames[k:] if f.has_gt))
                                      for s, k in (('winter', 10), ('fall', 300))]
    for seq, i in rows:
        f = ad.frame_table(seq).frames[i]
        ref = A.FrameRef('boreas', seq, i)
        new = ad.render_depth(ref, ad.depth_variant(seq, 'query' if seq != MAP else 'db'))
        old = ms['infill'](ms['lidar_to_depth_proper'](Path(f.scan_path), T_cl, K, 979, 819), 15)
        assert new.dtype == np.float32 and new.shape == (819, 979) and np.array_equal(new, old), (seq, i)
        assert np.array_equal(new, tr['lidar_to_depth'](Path(f.scan_path), T_cl, K, 979, 819))
        img = ad.load_rgb(ref, cv)
        assert img.dtype == np.uint8 and img.shape == (819, 979, 3)
        assert np.array_equal(img, cv2.resize(cv2.imread(f.cam_path), (979, 819)))
    full = A.CamVariant('boreas', 'camera', (2448, 2048), scale=1.0)
    img0 = cv2.imread(ad.frame_table(MAP).frames[0].cam_path)
    assert np.array_equal(ad.load_rgb(A.FrameRef('boreas', MAP, 0), full), img0)
    with pytest.raises(OSError):
        ad.render_depth(A.FrameRef('boreas', SEASONS['winter'],
                                   next(f.idx for f in ad.frame_table(SEASONS['winter']).frames if not f.has_gt_dep)), dv)


def test_acc5_render():
    a5 = B.make_adapter(_cfg(depth=A.DepthCfg(variant='acc5')))
    ad = B.make_adapter(_cfg())
    dv_db, dv_q = a5.depth_variant(MAP, 'db'), a5.depth_variant(SEASONS['spring'], 'query')
    assert dv_db.id() == 'acc5:r0.5-80:f15:979x819:pin=boreas_s0.4:w2:p=gt'
    assert dv_q.poses == 'gt_upper_bound' and a5.calib(dv_q.id()).same_pinhole(ad.calib(ad.cam_variant(MAP, 'match').id()))
    ref = A.FrameRef('boreas', MAP, 4321)
    s1 = ad.render_depth(ref, ad.depth_variant(MAP, 'db'))
    acc = a5.render_depth(ref, dv_db)
    assert acc.dtype == np.float32 and acc.shape == s1.shape and (acc > 0).sum() > (s1 > 0).sum()
    # the centre scan alone moved by the identity equals the single-scan render
    pts = a5.accumulate(MAP, 4321, 0)
    raw = B.read_scan(ad.frame_table(MAP).frames[4321].scan_path)[:, :3].astype(np.float64)
    assert np.allclose(pts, raw, atol=1e-9)
    sk = B.make_adapter(_cfg(depth=A.DepthCfg(variant='acc5', acc_deskew=True)))
    dsk = sk.render_depth(ref, sk.depth_variant(MAP, 'db'))
    assert dsk.shape == acc.shape and abs(int((dsk > 0).sum()) - int((acc > 0).sum())) < 0.05 * (acc > 0).sum()
    with pytest.raises(A.ConfigError):
        a5.accumulate(MAP, 4321, 2, poses='odometry:none')


def test_variants_and_calib(ad):
    cv, dv = ad.cam_variant(MAP, 'match'), ad.depth_variant(MAP, 'db')
    assert cv.id() == 'boreas:camera:none:s0.4:979x819'
    assert dv.id() == 's1:r0.5-80:f15:979x819:pin=boreas_s0.4'
    assert ad.cam_variant(SEASONS['fall'], 'retrieval') == cv == ad.cam_variant(MAP, 'train')
    _, K0 = B.load_calib(BOREAS / MAP)
    c1, c2 = ad.calib(cv.id()), ad.calib(dv.id())
    assert c1.same_pinhole(c2) and (c1.W, c1.H) == (979, 819) and np.array_equal(c1.K, B.scale_K(K0, 0.4))
    for bad in ('boreas:camera:none:s0.4:980x819', 's1:r0.5-80:f15:979x819:pin=vivid_fullres', 'kitti360:x'):
        with pytest.raises(ValueError):
            ad.calib(bad)
    key = A.PairKey.for_direction('c2l', A.FrameRef('boreas', SEASONS['winter'], 3), A.FrameRef('boreas', MAP, 5),
                                  lambda r, role: ad.cam_variant(r.seq, 'match').id(),
                                  lambda r, role: ad.depth_variant(r.seq, role).id(), 'minima_roma_large')
    assert A.PairKey.parse(key.key_str()) == key and not key.same_ts()


# ── legacy cache layout (old:boreas_meansub / old:boreas_lora) ────────────────────────────────────────────────

def test_legacy_layout_counts(leg):
    assert leg.layout == 'legacy_cache' and leg.validate() == []
    w = SEASONS['winter']
    assert len(leg.db(w, 'c2l').refs) == 400 and len(leg.db(w, 'l2c').refs) == 825       # 21.4 m vs 10.4 m spacing
    assert {r.seq for r in leg.db(w, 'l2c').refs} == {MAP + '~cam25'}
    cams = {'winter': 566, 'spring': 429, 'summer': 448, 'fall': 397}
    lids = {'winter': 545, 'spring': 414, 'summer': 432, 'fall': 383}
    for s, d in SEASONS.items():
        assert len(leg.retrieval_queries(d, 'c2l').idx) == cams[s] and len(leg.retrieval_queries(d, 'l2c').idx) == lids[s]
        qc, ql = leg.queries_for(d, 'c2l'), leg.queries_for(d, 'l2c')
        assert len(qc.idx) == 200 and len(ql.idx) == 200 and ql.seq == d + '~lid25'
        assert qc.idx == B.step_subset(cams[s], 200)
    assert leg.queries_for(SEASONS['fall'], 'c2l').idx == list(range(200))     # step 1: first 200 frames (PROVENANCE)
    assert leg.cam_variant(MAP, 'retrieval').size == (2448, 2048) and leg.cam_variant(MAP, 'match').size == (979, 819)


@pytest.mark.skipif(not (RES / 'feature_cache').is_dir(), reason='legacy feature_cache not present')
def test_legacy_feature_cache_alignment(leg):
    for name in B.LEGACY_CACHES:
        assert leg.verify_legacy_cache(name) == [], name


@pytest.mark.skipif(not (RES / 'meansub_pipeline_winter_c2l.pt').exists(), reason='legacy results not present')
def test_legacy_results_keyframe_distances(leg):
    """Every stored gt_dist of the Table V files equals |sensor_q - sensor_db| on the adapter's legacy queries and DB."""
    import torch
    for prefix in ('meansub_pipeline', 'lora_pipeline'):
        for season, drive in SEASONS.items():
            for direction in ('c2l', 'l2c'):
                res = torch.load(RES / f'{prefix}_{season}_{direction}.pt', weights_only=False)['results']
                q = leg.queries_for(drive, direction)
                db = leg.db(drive, direction).refs
                gq = leg.gt_table(q.seq)
                key_q, key_d = ('sensor_pos_rgb', 'sensor_pos_dep')[::1 if direction == 'c2l' else -1]
                gts = {s: leg.gt_table(s) for s in {r.seq for r in db}}
                assert len(res) == len(q.idx) == 200
                n = 0
                for qi, r in zip(q.idx, res):
                    if r['db_idx'] < 0:
                        continue
                    ref = db[int(r['db_idx'])]
                    d = np.linalg.norm(gq.legacy[key_q][qi] - gts[ref.seq].legacy[key_d][ref.idx])
                    assert abs(d - r['gt_dist']) < 1e-9, (prefix, season, direction, qi)
                    n += 1
                assert n > 100, (prefix, season, direction, n)


# ── persistence and partial copies ────────────────────────────────────────────────────────────────────────────

def test_frame_table_persistence_and_partial_listing(tmpdir_rerun):
    cfg = _cfg(roots=A.RootsCfg(work=str(tmpdir_rerun / 'work')))
    a1 = B.make_adapter(cfg)
    paths = a1.save_frame_tables([MAP, SEASONS['spring']])
    assert all(p.exists() and p.is_relative_to(tmpdir_rerun) for p in paths)
    a2 = B.make_adapter(cfg)

    def boom(*_a, **_k):
        raise AssertionError('rebuilt instead of loaded')
    a2._build_table = boom
    for s in (MAP, SEASONS['spring']):
        assert a2.frame_table(s).hash() == a1.frame_table(s).hash()
        assert a2.frame_table(s).frames[7].extra == a1.frame_table(s).frames[7].extra
    # a partial LiDAR listing (e.g. a bundle with only the needed scans) is refused, never silently re-numbered
    # (a work root without prepared tables: `rr frames` writes them into the default work root)
    a3 = B.make_adapter(_cfg(roots=A.RootsCfg(work=str(tmpdir_rerun / 'work_without_tables'))))
    ts, p = a3._sensor_files(MAP, 'lidar')
    a3._files[(MAP, 'lidar')] = (ts[::2], p[::2])
    with pytest.raises(A.ConfigError):
        a3.frame_table(MAP)
