"""lc2rerun.datasets: adapter registry (contract api.datasets_api; spec section 4).

get_adapter(ds, cfg) imports api.ADAPTER_MODULES[ds] and calls its make_adapter(cfg). Adapters are cached per
(ds, config_hash, roots, protocol): config_hash excludes roots.work / roots.store, but adapters keep caches under the
work root (Boreas frame tables), so the roots are part of the key. Adapter modules are imported lazily, so importing
this package stays cheap.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
from typing import Any, Dict, Tuple

from .. import api as A

_CACHE: Dict[Tuple[str, str, str], Any] = {}


def _key(ds: str, cfg: A.RunConfig) -> Tuple[str, str, str]:
    from ..config import config_hash
    return ds, config_hash(cfg), json.dumps(dataclasses.asdict(cfg.roots), sort_keys=True) + '|' + cfg.protocol


def get_adapter(ds: str, cfg: A.RunConfig) -> A.DatasetAdapter:
    """Import ADAPTER_MODULES[ds] and call its make_adapter(cfg); cached per (ds, config_hash)."""
    if ds not in A.ADAPTER_MODULES:
        raise A.ConfigError(f'unknown dataset {ds!r} (known: {sorted(A.ADAPTER_MODULES)})')
    k = _key(ds, cfg)
    if k not in _CACHE:
        mod = importlib.import_module(A.ADAPTER_MODULES[ds])
        ad = mod.make_adapter(cfg)
        if not isinstance(ad, A.DatasetAdapter):
            raise TypeError(f'{A.ADAPTER_MODULES[ds]}.make_adapter returned {type(ad).__name__}, not a DatasetAdapter')
        _CACHE[k] = ad
    return _CACHE[k]


def clear_cache() -> None:
    _CACHE.clear()


__all__ = ['get_adapter', 'clear_cache']
