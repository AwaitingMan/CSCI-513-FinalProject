"""Evaluation-matrix config: seed split guard, matrix size, presets, T_max guards."""
import json
from pathlib import Path

import pytest

from swarm.experiments import calibrate
from swarm.experiments import config as xcfg
from swarm.interfaces import FaultConfig


def _write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text)
    return p


def test_default_config_is_valid_and_splits_are_disjoint():
    cfg = xcfg.load()
    tun, held = set(xcfg.seeds(cfg, "tuning")), set(xcfg.seeds(cfg, "held_out"))
    assert tun and held and not (tun & held)
    runs = xcfg.matrix_runs(cfg, "held_out")
    assert len(runs) == 45 and len({r.run_id for r in runs}) == 45
    assert {r.map_size for r in runs} == {"small", "medium", "large"}
    assert {r.failure_level for r in runs} == {"none", "low", "high"}


def test_presets_match_interfaces():
    cfg = xcfg.load()
    for lvl in ("none", "low", "high"):
        mine, theirs = cfg["failure_levels"][lvl], FaultConfig.preset(lvl)
        assert mine["loss"] == theirs["loss"] and mine["blackout_len_s"] == theirs["blackout_len_s"]
        assert mine["kill"] == theirs["kill"]


def test_overlapping_seeds_rejected(tmp_path):
    text = xcfg.DEFAULT_CONFIG.read_text().replace("held_out = [1001, 1002, 1003, 1004, 1005]",
                                                   "held_out = [4, 1002, 1003, 1004, 1005]")
    with pytest.raises(xcfg.ConfigError, match="overlap"):
        xcfg.load(_write(tmp_path, text))


def test_empty_held_out_seeds_rejected(tmp_path):
    text = xcfg.DEFAULT_CONFIG.read_text().replace("held_out = [1001, 1002, 1003, 1004, 1005]",
                                                   "held_out = []")
    with pytest.raises(xcfg.ConfigError, match="no held-out"):
        xcfg.load(_write(tmp_path, text))


def test_preset_drift_rejected(tmp_path):
    text = xcfg.DEFAULT_CONFIG.read_text().replace("loss = 0.30", "loss = 0.25")
    with pytest.raises(xcfg.ConfigError, match="preset"):
        xcfg.load(_write(tmp_path, text))


def test_held_out_scenario_needs_calibrated_t_max():
    cfg = xcfg.load()
    run = xcfg.matrix_runs(cfg, "held_out")[0]
    with pytest.raises(xcfg.ConfigError, match="T_max"):
        xcfg.scenario_for(cfg, run, {})
    sc = xcfg.scenario_for(cfg, run, {run.map_size: 300.0}, frames=False)
    assert sc.t_max_s == 300.0 and sc.seed == run.seed and sc.faults.level == run.failure_level
    assert sc.d_min_m == cfg["scenario"]["d_min_m"]
    with pytest.raises(xcfg.ConfigError):
        xcfg.scenario_for(cfg, xcfg.RunSpec("small", "none", 1001, "tuning"), {"small": 1.0})


def test_t_max_file_must_come_from_tuning_seeds(tmp_path):
    cfg = xcfg.load()
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"t_max": {"small": {"seeds": [1001], "t_max_s": 100.0}}}))
    with pytest.raises(xcfg.ConfigError, match="non-tuning"):
        xcfg.load_t_max(cfg, p)
    p.write_text(json.dumps({"t_max": {"small": {"seeds": [0, 1], "t_max_s": 100.0}}}))
    assert xcfg.load_t_max(cfg, p) == {"small": 100.0}


def test_calibration_rule():
    cfg = xcfg.load()
    rows = [{"map_size": "small", "seed": s, "t95_s": t} for s, t in zip(range(5), [100, 120, 131, 90, 110])]
    rows += [{"map_size": "medium", "seed": s, "t95_s": 200.0} for s in range(5)]
    rows += [{"map_size": "large", "seed": s, "t95_s": float("nan") if s == 2 else 300.0} for s in range(5)]
    out = calibrate.compute(cfg, rows)
    assert out["small"]["t_max_s"] == 150.0          # ceil(1.1 * 131 / 10) * 10 = ceil(14.41) * 10
    assert out["medium"]["t_max_s"] == 220.0
    assert out["large"]["t_max_s"] is None and "never reached" in out["large"]["reason"]
    with pytest.raises(xcfg.ConfigError):
        calibrate.compute(cfg, [{"map_size": "small", "seed": 1001, "t95_s": 1.0}])
