"""lc2rerun.match (see docs/RERUN_SPEC_v2.md, module plan): matcher.py, pnp.py, core.py.

Attributes are resolved lazily (PEP 562), so `import lc2rerun.match.pnp` in a spawned PnP worker imports only
lc2rerun.api, numpy and cv2, while `from lc2rerun.match import run_shard` still works.
"""
import importlib

_EXPORTS = {
    'load_matcher': 'matcher', 'fake_matcher': 'matcher', 'seed_all': 'matcher', 'FakeMatcher': 'matcher',
    'pnp_from_matches': 'pnp', 'pnp_job': 'pnp', 'worker_init': 'pnp', 'make_pool': 'pnp',
    'plan_pairs': 'core', 'run_shard': 'core', 'bench': 'core', 'pnp_variants': 'core', 'shard_status': 'core',
    'needed_keys': 'core', 'matcher_id_for': 'core', 'match_pnp_configs': 'core',
}


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(f'{__name__}.{_EXPORTS[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(list(globals()) + list(_EXPORTS))
