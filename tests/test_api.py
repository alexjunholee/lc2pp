"""Smoke tests of lc2rerun/api.py (CPU, seconds). Run from the rerun root:
    CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_api.py      (or: python3 tests/test_api.py)
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lc2rerun import api as A  # noqa: E402


def _key(direction='c2l'):
    cam = lambda r, role: A.CamVariant('vivid', 'vpr_raw', (1280, 1024), dt=1621837331.084855, undistort='fisheye_b0').id()
    dep = lambda r, role: A.DepthVariant('vivid', 's1', 'vivid_fullres', (1280, 1024)).id()
    q, d = A.FrameRef('vivid', 'campus_day2', 12), A.FrameRef('vivid', 'campus_day2', 40)
    return A.PairKey.for_direction(direction, q, d, cam, dep, 'minima_roma_large')


def test_pairkey_roundtrip_seed_shard():
    k = _key()
    s = k.key_str()
    assert A.PairKey.parse(s) == k and str(k) == s
    assert 0 <= k.seed() < 2 ** 31 and k.seed() == A.PairKey.parse(s).seed()
    assert 0 <= k.shard(3) < 3
    assert k.a.appearance == 'rgb' and k.b.appearance == 'depth' and k.lift == k.b.variant
    # l2c with swapped roles yields the same matcher inputs -> the same key (shared pair)
    l2c = A.PairKey.for_direction('l2c', A.FrameRef('vivid', 'campus_day2', 40), A.FrameRef('vivid', 'campus_day2', 12),
                                  lambda r, role: k.a.variant, lambda r, role: k.b.variant, 'minima_roma_large')
    assert l2c == k
    assert not k.same_ts()


def test_encoding_matches_pilot_rule():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0, 40, (64, 80)).astype(np.float32)
    mk_a, mk_b = rng.uniform(0, 79.99, (50, 2)), rng.uniform(0, 63.99, (50, 2))
    mk_b[:, 0] = np.minimum(mk_b[:, 0], 79.99)
    raw = A.RawMatches(mk_a, mk_b, rng.uniform(0, 1, 50).astype(np.float32))
    m = A.encode_matches(raw, depth, np.eye(3), (80, 64), (80, 64))
    a, b, c, d1 = A.decode_matches(m)
    assert np.abs(a - mk_a).max() <= 1 / 32 + 1e-9 and m.mk_a.dtype == np.int16 and m.conf.dtype == np.float16
    assert np.array_equal(d1, A.depth_at(depth, b))   # d1 read at the DEQUANTISED pixel
    st = A.conf_stats(m.conf)
    assert set(st) == {'mconf_mean', 'mconf_p90', 'hi_conf_ratio'}


def test_pnp_ids():
    ids = {k: v.pnp_id() for k, v in A.PNP_PRESETS.items()}
    assert len(set(ids.values())) == len(ids)
    assert ids['cap30'].endswith('_d0.1-30') and ids['capnone'].endswith('_d0.1-none')


def test_schema_decisions_and_legacy_registry():
    cfg = A.RunConfig(run_id='t')
    paths = dict(A.iter_fields())
    ids = {d.id for d in A.OPEN_DECISIONS}
    assert len(ids) == len(A.OPEN_DECISIONS)
    meta_ids = {f.metadata.get('decision') for _, f in A.iter_fields() if f.metadata.get('decision')}
    assert meta_ids <= ids, meta_ids - ids
    for d in A.OPEN_DECISIONS:          # every switch path named by a decision exists in the schema
        for p in d.paths:
            assert p in paths, (d.id, p)
    leg = A.legacy_only_values()
    for p in ('kitti360.pose_frame', 'eval.l2c_gt', 'eval.kf_centre', 'eval.f1_from_rounded', 'matching.order',
              'retrieval.backbone', 'retrieval.settings[].vlad.mean', 'retrieval.settings[].plugin',
              'vivid.frame_pose', 'lora.ckpt', 'eval.retr_criterion', 'eval.rte_missing'):
        assert p in leg, p
    assert 'gps2d' in leg['eval.kf_centre'] and 'transductive' in leg['retrieval.settings[].vlad.mean']
    assert cfg.eval.pnp_id == 'cap30' and cfg.retrieval.K_max == 10 and not cfg.is_legacy
    assert A.stable_hash(cfg) == A.stable_hash(A.RunConfig(run_id='t'))


def test_gate_registry():
    assert set(A.GATE_DEPS) == set(A.GATE_ORDER)
    g = A.GatesCfg()
    assert set(g.before_match + g.before_final) <= set(A.GATE_ORDER)
    for deps in A.GATE_DEPS.values():
        assert not any(d.startswith(('evaluate/report', 'cli', 'tools/bundle')) for d in deps)


def test_contract_classes_are_static():
    for mod, cls in A.MODULE_CONTRACTS.items():
        fns = [n for n, o in vars(cls).items() if isinstance(o, staticmethod)]
        assert fns, mod


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
