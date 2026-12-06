"""Variant of swarm.formal.sim_adapter with the silent-drift fault switched off (a killed scout always lands).

    .venv/bin/python -m swarm.formal.falsify --sim swarm.formal.sim_adapter_nodrift --specs separation nfz ...

Why: in the full search space every separation / NFZ counterexample can come from the failed, uncontrolled
silent-drift scout, which no controller commands. This sub-space asks the narrower question whether the drones
the coordination controller actually commands can be driven into a separation or NFZ violation. It is a restriction
of the SEARCH SPACE only; the specs are unchanged. Everything else (scenario seeds, T_max, controller) is identical.
"""
from __future__ import annotations

from swarm.formal import sim_adapter as _base

BOUNDS = {k: v for k, v in _base.BOUNDS.items() if k != "silent_drift_u"}
TUNING_SEEDS = _base.TUNING_SEEDS
monitor_overrides = _base.monitor_overrides


def _full(params):
    return None if not params else {**params, "silent_drift_u": 0.0}


def config(params=None, seed=0, base=None):
    return _base.config(_full(params), seed, base)


def simulate(params, seed=0, keep_dir=None):
    return _base.simulate(_full(params), seed, keep_dir=keep_dir)


def run_dir_name(params, seed):
    return _base.run_dir_name(_full(params), seed)


def settings(fresh: bool = False):
    return {**_base.settings(fresh=fresh), "variant": "silent drift off (killed scout lands)"}
