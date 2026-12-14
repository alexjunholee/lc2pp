"""Alias of lc2rerun.match.pnp under the task-plan name 'pnp' (P3P-RANSAC on stored matches, spawn pool).

No logic lives here: api.MODULE_CONTRACTS and api.GATE_DEPS name lc2rerun/match/pnp.py.
"""
from .match.pnp import (InlinePool, METHOD_FLAGS, effective_config, lift, make_pool, match_filter,  # noqa: F401
                        pnp_from_matches, pnp_job, worker_init)
