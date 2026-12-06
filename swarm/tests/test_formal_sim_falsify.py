"""Falsification plug for the real simulator (swarm.formal.sim_adapter) and the evaluation cache of the falsifier."""
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from swarm.formal import falsify, sim_adapter, toy_sim
from swarm.formal.falsify_report import classify
from swarm.formal.monitor import monitor_trace
from swarm.formal.specs import MonitorParams

REPO = Path(__file__).resolve().parents[2]
P_MID = {k: (lo + hi) / 2 for k, (lo, hi) in sim_adapter.BOUNDS.items()}


def test_tuning_seeds_match_experiment_config():
    cfg = tomllib.loads((REPO / "swarm/experiments/config.toml").read_text())
    assert tuple(cfg["seeds"]["tuning"]) == sim_adapter.TUNING_SEEDS
    assert not set(cfg["seeds"]["held_out"]) & set(sim_adapter.TUNING_SEEDS)


def test_held_out_seeds_are_refused():
    with pytest.raises(ValueError):
        sim_adapter.config(None, 1001)
    with pytest.raises(ValueError):
        sim_adapter.config({k: v for k, v in P_MID.items() if k != "scenario_u"}, 1003)


def test_param_mapping():
    p = {**P_MID, "scenario_u": 4.99, "kill_scout_u": 2.5, "t_fail_frac": 0.5, "silent_drift_u": 0.7,
         "blackout_start_frac": 0.25, "blackout_len": 12.34, "pkt_loss": 0.2, "delay_s": 0.4}
    cfg = sim_adapter.config(p, 0)
    T = sim_adapter.FALSIFY_T_MAX_S[sim_adapter.MAP_SIZE]
    assert cfg.seed == 4 and cfg.t_max_s == T and cfg.frames is False
    f = cfg.faults
    assert (f.level, f.kill_scout, f.kill_time_s, f.silent_drift) == ("none", "s2", round(0.5 * T, 1), True)
    assert (f.blackout_start_s, f.blackout_len_s) == (round(0.25 * T, 1), 12.3)
    assert (cfg.comms.loss, cfg.comms.delay_mean_s) == (0.2, 0.4)
    assert sim_adapter.config({**p, "scenario_u": 0.0}, 0).seed == 0
    mp = MonitorParams.from_config(cfg, **sim_adapter.monitor_overrides(p))
    assert mp.fault_level == "high" and mp.t_max_s == T


def test_settings_name_the_coordination_controller():
    s = sim_adapter.settings()
    assert s["controller"] == "swarm.coordination.sim_adapter:make_controller"
    assert s["frames"] is False
    assert {"sim", "coordination", "perception", "interfaces.py", "experiments/config.toml", "all"} <= set(s["code_sha256"])
    assert sim_adapter.settings(fresh=True)["code_sha256"] == s["code_sha256"]   # nothing changed in between


def test_cache_key_changes_with_code(tmp_path, monkeypatch):
    camp = falsify.CampaignSpec("separation", "random", 0, 2, 5, 0, "swarm.formal.sim_adapter", str(tmp_path),
                                cache_dir=str(tmp_path / "cache"))
    cost = falsify.SwarmCost(camp)
    k1 = cost._cache_path(P_MID)
    cost.settings = {**cost.settings, "code_sha256": {**cost.settings["code_sha256"], "all": "different"}}
    assert cost._cache_path(P_MID) != k1


def test_real_sim_run_is_deterministic_and_uses_the_coordination_controller(tmp_path):
    p = {**P_MID, "scenario_u": 1.2, "t_fail_frac": 0.3, "silent_drift_u": 0.1, "blackout_len": 5.0}
    a = sim_adapter.simulate(p, 0, keep_dir=tmp_path)
    b = sim_adapter.simulate(p, 0)
    assert all(np.array_equal(a[c], b[c]) for c in a)
    run = next(tmp_path.iterdir())
    meta = json.loads((run / "meta.json").read_text())
    assert meta["controller"].startswith("swarm.coordination.sim_adapter")
    assert meta["config"]["seed"] == 1 and meta["frames_mode"] is False
    events = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    kinds = {e["type"] for e in events}
    assert {"scout_fail", "scout_declared_failed", "reassigned"} <= kinds   # the coordinator handled the failure
    res = monitor_trace(a, falsify.monitor_params_for(sim_adapter, p, 0))
    assert res["specs"]["coverage_fault"]["applicable"] and res["specs"]["coverage_fault"]["robustness"] is not None


def test_cache_gives_the_same_campaign(tmp_path):
    runs = {}
    for name, cache in (("plain", None), ("cached", str(tmp_path / "cache")), ("cached2", str(tmp_path / "cache"))):
        camp = falsify.CampaignSpec("separation", "random", 0, 8, 5, 0, "swarm.formal.toy_sim",
                                    str(tmp_path / name), cache_dir=cache)
        runs[name] = falsify.run_campaign(camp)
    assert runs["plain"]["best_so_far"] == runs["cached"]["best_so_far"] == runs["cached2"]["best_so_far"]
    recs = [json.loads(x) for x in Path(runs["cached2"]["log"]).read_text().splitlines()]
    assert len(recs) == 8 and all(r["cached"] for r in recs)


def test_classify_separation_and_nfz_with_toy_trace():
    p = {k: (lo + hi) / 2 for k, (lo, hi) in toy_sim.BOUNDS.items()}
    tr = toy_sim.simulate(p, 0)
    cfg = toy_sim.config(p, 0)
    mp = falsify.monitor_params_for(toy_sim, p, 0)
    cls, ev = classify("separation", tr, cfg, mp, [])
    assert cls in ("sep_vs_failed_drifting_scout", "sep_live_pair") and "pair" in ev
    cls, ev = classify("nfz", tr, cfg, mp, [])
    assert cls in ("nfz_failed_drifting_scout", "nfz_live_drone") and ev["drone"] in ("s0", "s1", "s2", "c")
