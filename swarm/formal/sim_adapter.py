"""Falsification plug for the project simulator (same module contract as swarm.formal.toy_sim).

    .venv/bin/python -m swarm.formal.falsify --sim swarm.formal.sim_adapter --out results/falsification_runs \
        --budget 200 --repeats 3 --procs 2 --cache-dir results/falsification_runs/cache

What runs: the REAL simulator (swarm.sim.engine.run_scenario, no-frames mode, so no camera rendering and no
perception) with the REAL coordination controller (FALSIFY_CONTROLLER, default
"swarm.coordination.sim_adapter:make_controller"). Without perception scouts emit no tags; coverage, fault
detection, reassignment, comms, separation and NFZ behaviour are the full controller's.

Search space (research 05 section 8), mapped onto ScenarioConfig fields the simulator supports today:
  scenario_u          -> scenario seed TUNING_SEEDS[floor(scenario_u)]  (tuning seeds only; held-out seeds refused)
  kill_scout_u        -> faults.kill_scout (floor: s0/s1/s2)
  t_fail_frac         -> faults.kill_time_s       = frac x T_ref
  silent_drift_u      -> faults.silent_drift      (>= 0.5: the failed scout keeps flying, stops talking)
  blackout_start_frac -> faults.blackout_start_s  = frac x T_ref
  blackout_len        -> faults.blackout_len_s
  pkt_loss            -> comms.loss
  delay_s             -> comms.delay_mean_s
T_ref = T_max of the map (FALSIFY_T_MAX_S). Map size: SWARM_FALSIFY_MAP (default "small", for speed).
Wind and initial-position perturbations are in the research search space but ScenarioConfig has no field for them;
they are added automatically (EXTRA_BOUNDS) once ScenarioConfig gains `wind_mps` / `start_offset_m` fields.

T_max: the coverage spec needs T_max, which the coordinator calibrates later on tuning seeds (FINAL_PLAN step 6).
FALSIFY_T_MAX_S is a PROVISIONAL, falsification-only value computed with the same rule as
swarm.experiments.calibrate (1.1 x slowest time to 95 % coverage over tuning seeds 0-4, no faults, rounded up to
10 s), measured on 2026-12-05 with this controller in no-frames mode: small map t95 = 205.0, 211.0, 214.0, 189.0,
187.0 s -> 1.1 x 214.0 = 235.4 -> 240 s. It is a constant here (not read from swarm/experiments/t_max.json) so that
saved counterexamples replay identically even after the official calibration is written.

FaultConfig.level is set to "none" so swarm.sim.faults honours every explicit value as given; the monitor is told
the run is a fault run through monitor_overrides(), so the 1.5 x T_max coverage deadline applies.

`run_config(cfg, out_dir)` is also used by swarm.experiments (runner, calibrate); its default controller is still
SWARM_CONTROLLER or the simulator's built-in one, unchanged. Only `simulate()` (falsification) pins the
coordination controller.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import json
import os
import tempfile
from pathlib import Path

from swarm.formal import trace_io
from swarm.interfaces import SCOUT_IDS, CommsConfig, FaultConfig, ScenarioConfig

ENTRY_DEFAULT = "swarm.sim.engine:run_scenario"
FALSIFY_CONTROLLER = os.environ.get("SWARM_FALSIFY_CONTROLLER", "swarm.coordination.sim_adapter:make_controller")
MAP_SIZE = os.environ.get("SWARM_FALSIFY_MAP", "small")
TUNING_SEEDS = (0, 1, 2, 3, 4)          # = swarm/experiments/config.toml [seeds] tuning (checked by a test)
FALSIFY_T_MAX_S = {"small": 240.0}     # provisional, see module docstring

BOUNDS = {
    "scenario_u": (0.0, float(len(TUNING_SEEDS))),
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


def scenario_seed(params: dict | None, seed: int) -> int:
    """Effective scenario seed: TUNING_SEEDS[floor(scenario_u)] if searched, else `seed`. Tuning seeds only."""
    if params and "scenario_u" in params:
        seed = TUNING_SEEDS[int(min(len(TUNING_SEEDS) - 1, max(0, params["scenario_u"] // 1)))]
    if int(seed) not in TUNING_SEEDS:
        raise ValueError(f"falsification uses tuning seeds only {TUNING_SEEDS}; got {seed} (held-out seeds are "
                         "reserved for reported results)")
    return int(seed)


def base_config(seed: int) -> ScenarioConfig:
    tmax = os.environ.get("SWARM_FALSIFY_TMAX")
    return ScenarioConfig(seed=seed, map_size=MAP_SIZE, frames=False,
                          t_max_s=float(tmax) if tmax else FALSIFY_T_MAX_S.get(MAP_SIZE))


def t_ref(cfg: ScenarioConfig) -> float:
    if cfg.t_max_s:
        return float(cfg.t_max_s)
    from swarm.sim.faults import NOMINAL_MISSION_S
    return float(NOMINAL_MISSION_S[cfg.map_size])


def config(params: dict | None = None, seed: int = 0, base: ScenarioConfig | None = None) -> ScenarioConfig:
    base = base or base_config(scenario_seed(params, seed))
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


CODE_PACKAGES = ("sim", "coordination", "perception")
CODE_FILES = ("interfaces.py", "formal/sim_adapter.py", "experiments/config.toml")


def code_fingerprint() -> dict:
    """sha256 of the code and config that can change a falsification run, read from disk NOW.

    Per package (swarm/sim, swarm/coordination, swarm/perception: every *.py) and per file (interfaces.py, this
    adapter, experiments/config.toml), plus "all" over everything. It is part of the falsifier's evaluation-cache
    key, so a code change can never reuse stale results."""
    root = Path(__file__).resolve().parents[1]
    out, h_all = {}, hashlib.sha256()
    for pkg in CODE_PACKAGES:
        h = hashlib.sha256()
        for p in sorted((root / pkg).glob("*.py")):
            b = p.read_bytes()
            for x in (h, h_all):
                x.update(f"{pkg}/{p.name}".encode())
                x.update(b)
        out[pkg] = h.hexdigest()[:16]
    for f in CODE_FILES:
        b = (root / f).read_bytes()
        out[f] = hashlib.sha256(b).hexdigest()[:16]
        h_all.update(f.encode())
        h_all.update(b)
    out["all"] = h_all.hexdigest()[:16]
    return out


_SETTINGS_AT_IMPORT = None


def settings(fresh: bool = False) -> dict:
    """Everything outside `params` that changes a run; logged with every campaign and counterexample.

    The code hash is taken once per process (at the first call, before the simulator modules are imported by the
    first simulate()), so it describes the code this process actually runs; fresh=True re-reads the disk (used at
    campaign end to detect a code change during the campaign)."""
    global _SETTINGS_AT_IMPORT
    if _SETTINGS_AT_IMPORT is None or fresh:
        st = {"controller": FALSIFY_CONTROLLER, "map_size": MAP_SIZE,
              "t_max_s": base_config(TUNING_SEEDS[0]).t_max_s,
              "entry": os.environ.get("SWARM_SIM_ENTRY", ENTRY_DEFAULT), "frames": False, "perception": None,
              "tuning_seeds": list(TUNING_SEEDS), "code_sha256": code_fingerprint()}
        if fresh:
            return st
        _SETTINGS_AT_IMPORT = st
    return dict(_SETTINGS_AT_IMPORT)


def _entry():
    ref = os.environ.get("SWARM_SIM_ENTRY", ENTRY_DEFAULT)
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def _load_factory(ref: str | None):
    """"package.module:factory" (same syntax as swarm.sim.run --controller); None -> the simulator's default."""
    if not ref or ref == "builtin":
        return None
    mod, _, attr = ref.partition(":")
    return getattr(importlib.import_module(mod), attr or "Controller")


def _call_entry(entry, cfg: ScenarioConfig, out_dir: Path, controller: str | None, write_truth: bool):
    sig = inspect.signature(entry)
    if "opts" in sig.parameters:                      # swarm.sim.engine.run_scenario(cfg, opts: SimOptions)
        from swarm.sim.engine import SimOptions
        names = {f.name for f in dataclasses.fields(SimOptions)}
        kw = dict(out_dir=str(out_dir), quiet=True)
        if "save_frames" in names:
            kw["save_frames"] = 0
        if not write_truth and "write_truth" in names:
            kw["write_truth"] = False
        fac = _load_factory(controller)
        if fac is not None:
            kw["controller_factory"] = fac
        return entry(cfg, SimOptions(**kw))
    if "out_dir" in sig.parameters:
        return entry(cfg, out_dir=out_dir)
    return entry(cfg, out_dir)


def run_config(cfg: ScenarioConfig, out_dir: str | Path, controller: str | None = None,
               write_truth: bool = True) -> Path:
    """Run the simulator for one ScenarioConfig; return the trace.csv path.

    controller: "module:factory"; default SWARM_CONTROLLER, else the simulator's built-in controller."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _call_entry(_entry(), cfg, out_dir, controller if controller is not None else os.environ.get("SWARM_CONTROLLER"),
                write_truth)
    tp = out_dir / "trace.csv"
    if not tp.exists():
        raise FileNotFoundError(f"simulator did not write {tp}")
    return tp


def run_dir_name(params: dict, seed: int) -> str:
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    return f"seed{scenario_seed(params, seed)}_{key}"


def simulate(params: dict, seed: int = 0, keep_dir: str | Path | None = None) -> dict:
    """One falsification run with the coordination controller. keep_dir (or SWARM_FALSIFY_KEEP_RUNS) keeps the
    run directory (trace.csv, events.jsonl, meta.json) under <keep_dir>/<run_dir_name>."""
    cfg = config(params, seed)
    keep = keep_dir or os.environ.get("SWARM_FALSIFY_KEEP_RUNS")
    if keep:
        d = Path(keep) / run_dir_name(params, seed)
        return trace_io.read_trace(run_config(cfg, d, controller=FALSIFY_CONTROLLER, write_truth=False))
    with tempfile.TemporaryDirectory(prefix="falsify_") as d:
        return trace_io.read_trace(run_config(cfg, d, controller=FALSIFY_CONTROLLER, write_truth=False))
