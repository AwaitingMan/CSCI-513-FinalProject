"""Integration: the coordination controllers driven by the real simulator engine via the brain hook
(swarm.coordination.sim_adapter). No perception is wired, so this checks flight, coverage, failure handling,
separation and the NFZ margin, not victims. Small map, tuning seed 0 (swarm/experiments/config.toml)."""
from __future__ import annotations

import numpy as np
import pytest

from swarm.coordination.sim_adapter import make_controller
from swarm.interfaces import FaultConfig, ScenarioConfig, trace_columns
from swarm.sim.engine import SimOptions, run_scenario


@pytest.fixture(scope="module")
def fault_run():
    cfg = ScenarioConfig(seed=0, map_size="small", frames=False,
                         faults=FaultConfig(level="none", kill_scout="s1", kill_time_s=60.0))
    return run_scenario(cfg, SimOptions(controller_factory=make_controller, quiet=True, write_truth=False))


def _col(res, name):
    return res.trace[:, trace_columns().index(name)]


def test_sim_mission_covers_and_finishes(fault_run):
    cov = _col(fault_run, "cov")
    assert cov[-1] >= 0.95
    assert any(e.type == "mission_complete" for e in fault_run.events)


def test_sim_failure_detected_and_reassigned_same_tick(fault_run):
    ev = fault_run.events
    hb = [e for e in ev if e.type == "hb_timeout" and e.details.get("scout") == "s1"]
    re = [e for e in ev if e.type == "reassigned" and "s1" in e.details.get("failed", [])]
    assert hb and re and abs(re[0].t - hb[0].t) < 1e-6
    assert _col(fault_run, "orphan_age").max() <= 10.0                 # T-FAULT-1 signal (05-formal.md)
    assert _col(fault_run, "declared_failed_s1")[-1] == 1.0
    assert not [e for e in ev if e.type == "scout_declared_failed" and e.details["scout"] != "s1"]


def test_sim_separation_and_nfz(fault_run):
    cols = trace_columns()
    sep = min(fault_run.trace[:, i].min() for i, c in enumerate(cols) if c.startswith("sep_"))
    nfz = min(fault_run.trace[:, i].min() for i, c in enumerate(cols) if c.startswith("nfz_sd_"))
    assert sep >= 2.0                                                   # d_min
    assert nfz > 0.0                                                    # no violation (planned margin 15 m)
    assert not [e for e in fault_run.events if e.type == "nfz_violation"]
