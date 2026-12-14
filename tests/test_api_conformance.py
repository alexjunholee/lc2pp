"""Every implemented module matches its contract in lc2rerun/api.py (names, parameter names/kinds/defaults).

A module that does not exist yet, or that defines none of its contract functions yet, is skipped; a module that
defines some of them must define all of them with the contract signatures. Run from the rerun root:
    CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_api_conformance.py
"""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lc2rerun import api as A  # noqa: E402


@pytest.mark.parametrize('module_name', sorted(A.MODULE_CONTRACTS))
def test_module_conforms(module_name):
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name and module_name.startswith(e.name):
            pytest.skip(f'{module_name} not implemented yet')
        raise
    names = [n for n, o in vars(A.MODULE_CONTRACTS[module_name]).items() if isinstance(o, staticmethod)]
    if not any(hasattr(mod, n) for n in names):
        pytest.skip(f'{module_name} defines none of {names} yet')
    problems = A.check_conformance(module_name)
    assert not problems, '\n'.join(problems)
