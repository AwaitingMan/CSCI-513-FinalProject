"""Falsification plug for the project simulator (same module contract as swarm.formal.toy_sim).

    .venv/bin/python -m swarm.formal.falsify --sim swarm.formal.sim_adapter --out runs/falsify_sim --sim-seed <tuning seed>

Search space (research 05 section 8), mapped onto ScenarioConfig fields that exist today:
  kill_scout_u -> faults.kill_scout (floor: s0/s1/s2)     t_fail_frac -> faults.kill_time_s = frac x T_ref
  silent_drift_u -> faults.silent_drift (>= 0.5)          blackout_start_frac -> faults.blackout_start_s = frac x T_ref
  blackout_len -> faults.blackout_len_s                   pkt_loss -> comms.loss          delay_s -> comms.delay_mean_s
T_ref = base.t_max_s (set by calibration) or swarm.sim.faults.NOMINAL_MISSION_S[map_size].
Wind and initial-position perturbations are in the research search space but ScenarioConfig has no field for them;
they are added automatically (EXTRA_BOUNDS) once ScenarioConfig gains `wind_mps` / `start_offset_m` fields.

The simulator entry point is SWARM_SIM_ENTRY (default "swarm.sim.engine:run_scenario"), called as
run_scenario(cfg, SimOptions(out_dir=..., quiet=True, save_frames=0[, controller_factory=SWARM_CONTROLLER])); it writes
out_dir/trace.csv (+ meta.json, events.jsonl). SWARM_CONTROLLER="package.module:factory" selects the coordination
controller (default: the simulator's built-in controller).
Runs use cfg.frames = False (fast mode). FaultConfig.level is set to "none" so swarm.sim.faults honours every explicit
value as given (for "low"/"high" it replaces a zero loss or blackout length with the preset); the monitor is told the
run is a fault run through monitor_overrides(), so the 1.5 x T_max coverage deadline applies.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import inspect
import os
import tempfile
from pathlib import Path

from swarm.formal import trace_io
from swarm.interfaces import SCOUT_IDS, CommsConfig, FaultConfig, ScenarioConfig

ENTRY_DEFAULT = "swarm.sim.engine:run_scenario"
MAP_SIZE = os.environ.get("SWARM_FALSIFY_MAP", "small")

BOUNDS = {
    "kill_scout_u": (0.0, 3.0),
    "t_fail_frac": (0.1, 0.9),
    "silent_drift_u": (0.0, 1.0),
    "blackout_start_frac": (0.0, 1.0),
    "blackout_len": (0.0, 30.0),
    "pkt_loss": (0.0, 0.30),
    "delay_s": (0.0, 1.0),
}
EXTRA_BOUNDS = {   # need ScenarioConfig fields that do not exist yet
    "wind_x": (-1.5, 1.5), "wind_y": (-1.5, 1.5),
    "start_dx": (-5.0, 5.0), "start_dy": (-5.0, 5.0),
}
_FIELDS = {f.name for f in dataclasses.fields(ScenarioConfig)}
if "wind_mps" in _FIELDS:
    BOUNDS.update({k: EXTRA_BOUNDS[k] for k in ("wind_x", "wind_y")})
if "start_offset_m" in _FIELDS:
    BOUNDS.update({k: EXTRA_BOUNDS[k] for k in ("start_dx", "start_dy")})


def base_config(seed: int) -> ScenarioConfig:
    return ScenarioConfig(seed=seed, map_size=MAP_SIZE, frames=False)


def t_ref(cfg: ScenarioConfig) -> float:
    if cfg.t_max_s:
        return float(cfg.t_max_s)
    from swarm.sim.faults import NOMINAL_MISSION_S
    return float(NOMINAL_MISSION_S[cfg.map_size])


def config(params: dict | None = None, seed: int = 0, base: ScenarioConfig | None = None) -> ScenarioConfig:
    base = base or base_config(seed)
    if not params:
        return dataclasses.replace(base, faults=FaultConfig(level="none"))
    T = t_ref(base)
    faults = FaultConfig(
        level="none",
        kill_scout=SCOUT_IDS[int(min(2, max(0, params["kill_scout_u"] // 1)))],
        kill_time_s=round(params["t_fail_frac"] * T, 1),
        blackout_start_s=round(params["blackout_start_frac"] * T, 1),
        blackout_len_s=round(float(params["blackout_len"]), 1),
        silent_drift=bool(params["silent_drift_u"] >= 0.5))
    comms = dataclasses.replace(base.comms if isinstance(base.comms, CommsConfig) else CommsConfig(),
                                loss=float(params["pkt_loss"]), delay_mean_s=float(params["delay_s"]))
    extra = {}
    if "wind_x" in params and "wind_mps" in _FIELDS:
        extra["wind_mps"] = (float(params["wind_x"]), float(params["wind_y"]))
    if "start_dx" in params and "start_offset_m" in _FIELDS:
        extra["start_offset_m"] = (float(params["start_dx"]), float(params["start_dy"]))
    return dataclasses.replace(base, faults=faults, comms=comms, frames=False, **extra)


def monitor_overrides(params: dict | None) -> dict:
    return {"fault_level": "high"}


def _entry():
    ref = os.environ.get("SWARM_SIM_ENTRY", ENTRY_DEFAULT)
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def _controller_factory():
    """SWARM_CONTROLLER = "package.module:factory" (same syntax as swarm.sim.run --controller); default: the sim's."""
    ref = os.environ.get("SWARM_CONTROLLER")
    if not ref:
        return None
    mod, _, attr = ref.partition(":")
    return getattr(importlib.import_module(mod), attr or "Controller")


def _call_entry(entry, cfg: ScenarioConfig, out_dir: Path):
    sig = inspect.signature(entry)
    if "opts" in sig.parameters:                      # swarm.sim.engine.run_scenario(cfg, opts: SimOptions)
        from swarm.sim.engine import SimOptions
        kw = dict(out_dir=str(out_dir), quiet=True)
        if "save_frames" in {f.name for f in dataclasses.fields(SimOptions)}:
            kw["save_frames"] = 0
        fac = _controller_factory()
        if fac is not None:
            kw["controller_factory"] = fac
        return entry(cfg, SimOptions(**kw))
    if "out_dir" in sig.parameters:
        return entry(cfg, out_dir=out_dir)
    return entry(cfg, out_dir)


def run_config(cfg: ScenarioConfig, out_dir: str | Path) -> Path:
    """Run the simulator for one ScenarioConfig; return the trace.csv path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _call_entry(_entry(), cfg, out_dir)
    tp = out_dir / "trace.csv"
    if not tp.exists():
        raise FileNotFoundError(f"simulator did not write {tp}")
    return tp


def simulate(params: dict, seed: int = 0) -> dict:
    cfg = config(params, seed)
    keep = os.environ.get("SWARM_FALSIFY_KEEP_RUNS")
    if keep:
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
        d = Path(keep) / f"seed{seed}_{key}"
        return trace_io.read_trace(run_config(cfg, d))
    with tempfile.TemporaryDirectory(prefix="falsify_") as d:
        return trace_io.read_trace(run_config(cfg, d))
