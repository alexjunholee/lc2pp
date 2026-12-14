"""Alias of lc2rerun.datasets.kitti360 (the module name bound by api.MODULE_CONTRACTS / api.ADAPTER_MODULES).

Kept so that `lc2rerun.datasets.kitti` resolves to the same adapter; the implementation lives only in kitti360.py.
"""
from lc2rerun.datasets.kitti360 import *  # noqa: F401,F403
from lc2rerun.datasets.kitti360 import Kitti360Adapter, make_adapter  # noqa: F401
