"""Config loader, validator and CLI guard (CPU, seconds).

    CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_config_guard.py
"""
import dataclasses
import glob
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lc2rerun import api as A  # noqa: E402
from lc2rerun import cli  # noqa: E402
from lc2rerun import config as CF  # noqa: E402

BASE = str(ROOT / 'configs' / 'base.yaml')
ALL = sorted(glob.glob(str(ROOT / 'configs' / '*.yaml')) + glob.glob(str(ROOT / 'configs' / 'old' / '*.yaml')) +
             glob.glob(str(ROOT / 'configs' / 'hosts' / '*.yaml')))
TMP = ROOT / 'tests' / '.tmp_config'


@pytest.fixture()
def tmpdir_local():
    import shutil
    TMP.mkdir(parents=True, exist_ok=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


@pytest.mark.parametrize('path', [p for p in ALL if '/hosts/' not in p])
def test_every_config_loads_and_validates(path, tmpdir_local):
    raw = CF.load_config_unchecked([path])
    overrides = {}
    if raw.vivid.diag_file and not Path(raw.vivid.diag_file).exists():
        dummy = tmpdir_local / 'dummy_clocks.json'
        dummy.write_text('{}')
        overrides['vivid.diag_file'] = str(dummy)
    if raw.vivid.alignment_file and not Path(raw.vivid.alignment_file).exists():
        dummy = tmpdir_local / 'dummy_align.json'
        dummy.write_text('{}')
        overrides['vivid.alignment_file'] = str(dummy)
    cfg = CF.load_config([path], overrides or None)
    assert CF.validate(cfg) == []
    prof = cfg.protocol[4:] if cfg.is_legacy else None
    if prof:
        assert Path(path).stem == prof               # the profile file and its protocol name agree


def test_host_overlays_merge():
    c = CF.load_config([BASE, str(ROOT / 'configs' / 'hosts' / 'colab.yaml')])
    assert c.compute.pnp_workers == 10 and c.compute.venue == 'colab'
    assert CF.config_hash(c) == CF.config_hash(CF.load_config([BASE]))      # compute does not change results
    ex = CF.load_config([BASE, str(ROOT / 'configs' / 'hosts' / 'example.yaml')])
    assert ex.compute.venue == 'local'


def test_pretrained_lora_adapter_fallback(tmpdir_local):
    from lc2rerun.retrieval import plugins as PL
    cfg = CF.load_config([BASE], {'roots.work': str(tmpdir_local)})
    pre = tmpdir_local / 'adapters' / 'kitti360' / '0000' / 'pretrained'
    pre.mkdir(parents=True, exist_ok=True)
    (pre / 'adapter_config.json').write_text('{"r": 64}\n')
    assert PL.adapter_dir(cfg, 'kitti360', '0000') == pre


def test_base_equals_api_defaults():
    assert CF.config_hash(CF.load_config([BASE])) == CF.config_hash(A.RunConfig(run_id='x'))


def test_every_open_decision_is_documented_in_base():
    txt = Path(BASE).read_text()
    for d in A.OPEN_DECISIONS:
        if d.paths:
            assert f'[{d.id}]' in txt, d.id


@pytest.mark.parametrize('override', [
    {'eval.kf_centre': 'gps2d'}, {'kitti360.pose_frame': 'unrectified'}, {'eval.pose_ok': '[5, null]'},
    {'lora.fill_px': '10'}, {'vivid.eval_seqs': '[campus_val1, city_day1]'}, {'eval.l2c_gt': 'inverted'},
    {'boreas.query_rule': '{rule: step_subset, n: 200}'}, {'depth.variant': 'acc5'}, {'vivid.dt_source': 'fitted'},
    {'lora.ckpt.kitti360': 'best_on_eval'}, {'retrieval.K_max': '5'}, {'eval.selection': 'argmax_rho'},
    {'matching.order': 'query_first'}, {'eval.f1_from_rounded': 'true'}, {'vivid.db': "'cross:train'"},
    {'vivid.eval_seqs': '[city_val1]'}, {'eval.acceptance.rule': 'plaus'}, {'retrieval.backbone': 'dinov2_vitb14'},
    {'kitti360.queries': '{rule: pilot_plan}'}, {'vivid.queries': '{rule: viable_per_row, n: 200, seed: 42}'},
    {'eval.pnp_id': 'reproj3'}, {'protocol': 'old:nonexistent'},
    # 2026-10-17 review: legacy Table III criterion, legacy VIVID query pool, gate switches
    {'eval.table3_correct': 'keyframe'}, {'vivid.query_pool': 'protocol'},
    # 2026-10-17 decided protocol: required before matching = G, F, GR, R0, R2; nothing required before --final
    {'gates.before_match': '[]'}, {'gates.before_match': '[G, F, GR, R0]'}, {'gates.before_match': '[G, F, GR, R2]'},
    {'gates.allow_ungated': 'true'}, {'eval.pose_ok': '[10.0, null]'}, {'matching.seed_per_pair': 'false'},
])
def test_validator_refuses_under_new(override):
    with pytest.raises(A.ConfigError):
        CF.load_config([BASE], override)


@pytest.mark.skipif(not (ROOT / 'configs' / 'old').is_dir(), reason='legacy prototype profiles omitted from public release')
def test_legacy_values_allowed_under_old():
    c = CF.load_config([BASE], {'protocol': 'old:kitti_zs_confhi', 'eval.kf_centre': 'imu', 'eval.l2c_gt': 'inverted',
                                'kitti360.pose_frame': 'unrectified'})
    assert c.is_legacy and c.eval.kf_centre == 'imu'


@pytest.mark.parametrize('text,needle', [
    ("retrieval: {baselines: off}", 'quote'),           # YAML 1.1 boolean
    ("kitti360: {seqs: [0000]}", 'quote'),             # 0000 read as an int
    ("eval: {selction: argmax_s}", 'unknown key'),       # typo
    ("eval: {kf_m: [five]}", "expected float"),
])
def test_yaml_traps(tmpdir_local, text, needle):
    p = tmpdir_local / 'bad.yaml'
    p.write_text(f'extends: {BASE}\nrun_id: t\n{text}\n')
    with pytest.raises(A.ConfigError) as e:
        CF.load_config([str(p)])
    assert needle in str(e.value)


def test_extends_merge_and_overrides(tmpdir_local):
    p = tmpdir_local / 'child.yaml'
    p.write_text(f'extends: {BASE}\nrun_id: child\neval: {{acceptance: {{s_min: 0.3}}}}\nlora: {{lr: 1e-4}}\n')
    c = CF.load_config([str(p)], {'eval.fallback': 'none'})
    assert c.eval.acceptance.s_min == 0.3 and c.eval.acceptance.rule == 's'     # nested keys merge
    assert c.lora.lr == 1e-4 and c.eval.fallback == 'none' and c.run_id == 'child'
    assert CF.config_files(c)[0].endswith('base.yaml') and CF.config_files(c)[-1].endswith('child.yaml')
    q = tmpdir_local / 'dump.yaml'
    q.write_text(CF.dump_yaml(c))
    assert CF.config_hash(CF.load_config([str(q)])) == CF.config_hash(c)      # dump round-trips


def test_settings_are_dataclasses_with_nested_vlad():
    c = CF.load_config([str(ROOT / 'configs' / 'new_s2_vladtm.yaml')])
    v = [s for s in c.retrieval.settings if s.name == 'ZS-VLADtm'][0]
    assert isinstance(v, A.SettingCfg) and isinstance(v.vlad, A.VladCfg) and v.vlad.tokens == 'with_registers'
    assert isinstance(c.eval.pose_ok, tuple) and isinstance(c.vivid.queries, A.QueryRule)
    assert isinstance(c.vivid.camera_source, A.VividCameraSource)


def test_cli_guard():
    assert cli.guard_problems(cwd=str(ROOT)) == []
    probs = cli.guard_problems(cwd='/tmp/somewhere')
    assert probs and '/tmp' in probs[0]


def test_cli_guard_shadowed_stdlib(monkeypatch):
    import importlib.util as iu
    real = iu.find_spec

    class Spec:
        origin = str(ROOT / 'inspect.py')

    monkeypatch.setattr(iu, 'find_spec', lambda name, *a: Spec() if name == 'inspect' else real(name, *a))
    assert any('inspect' in p for p in cli.guard_problems(cwd=str(ROOT)))


def test_cli_show_config_and_exit_codes(capsys):
    assert cli.main(['show-config', '--config', BASE]) == A.EXIT_OK
    assert 'config_hash' in capsys.readouterr().out
    assert cli.main(['show-config', '--config', BASE, '--set', 'eval.kf_centre=gps2d']) == A.EXIT_CONFIG
    # refused at config load on every host (best_on_eval is legacy-only), so it never trains here
    assert cli.main(['train-lora', '--config', BASE, '--dataset', 'kitti360', '--train-seq', '0000', '--set',
                     'lora.ckpt={kitti360: best_on_eval, vivid: best_val, boreas: last}']) == A.EXIT_CONFIG


def test_cli_help_of_every_command():
    ap = cli.build_parser()
    for cmd in cli.COMMANDS:
        with pytest.raises(SystemExit) as e:
            ap.parse_args([cmd, '--help'])
        assert e.value.code == 0


def test_review_gate_switches_and_ungated_only_for_pilots():
    """The reviewed case: emptied gate lists + allow_ungated + legacy values validate to nothing under protocol new."""
    over = {'gates.before_match': '[]', 'gates.before_final': '[]', 'gates.allow_ungated': 'true',
            'eval.pose_ok': '[10.0, null]'}
    probs = CF.validate(CF.load_config_unchecked([BASE], over))
    assert any('before_match' in x for x in probs)
    assert not any('before_final' in x for x in probs)        # nothing is required before --final (2026-10-17)
    assert any('allow_ungated' in x for x in probs) and any('pose_ok' in x for x in probs)
    c = CF.load_config([BASE], {'gates.before_match': '[G, F, P, GR, R0, R1, R2, R3]'})   # a superset is fine
    assert 'R3' in c.gates.before_match
    if (ROOT / 'configs' / 'old' / 'pilot.yaml').is_file():
        pilot = CF.load_config([str(ROOT / 'configs' / 'old' / 'pilot.yaml')])
        assert pilot.gates.allow_ungated and not CF.gate_problems(pilot)
        with pytest.raises(A.ConfigError, match='allow_ungated'):
            CF.load_config([str(ROOT / 'configs' / 'old' / 'vivid_zs.yaml')], {'gates.allow_ungated': 'true'})


@pytest.mark.parametrize('cmd', ['plan', 'match', 'pnp-variants', 'report', 'evaluate', 'regress'])
def test_no_validate_refused_for_matching_and_final_commands(cmd):
    from lc2rerun import cli
    extra = {'match': ['--plan', 'x', '--shard', '0/1'], 'pnp-variants': ['--presets', 'capnone'],
             'regress': ['--gate', 'G']}.get(cmd, [])
    args = cli.build_parser().parse_args([cmd, '--no-validate', '--config', BASE] + extra)
    with pytest.raises(A.ConfigError, match='inspection only'):
        cli.load_cfg(args)
    ok = cli.build_parser().parse_args(['show-config', '--no-validate', '--config', BASE,
                                        '--set', 'gates.before_match=[]'])
    assert cli.load_cfg(ok).gates.before_match == []          # inspection commands still load an invalid config
