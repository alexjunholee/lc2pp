"""Compatibility alias: the metrics and selection code lives in lc2rerun/evaluate/metrics.py and
lc2rerun/evaluate/select_accept.py (spec v2 module plan; contracts api.metrics_api / api.select_api).
Import from those modules; this alias only re-exports them for callers written against the v1 layout."""
from lc2rerun.evaluate.metrics import *  # noqa: F401,F403
from lc2rerun.evaluate.metrics import (extras, k_sweep, retrieval_cell, table2_cell, table3_rows,  # noqa: F401
                                       table5_cell)
from lc2rerun.evaluate.select_accept import accept, decide, select, with_threshold  # noqa: F401
