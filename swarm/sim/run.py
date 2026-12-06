"""One command to run a scenario.

  .venv/bin/python -m swarm.sim.run --seed 0 --size small --out runs/sim_demo
  .venv/bin/python -m swarm.sim.run --seed 0 --size medium --out runs/x --no-frames --fault-level high

Outputs in --out: trace.csv (10 Hz, interfaces.trace_columns()), events.jsonl, meta.json, frames/ (sample PNGs, or
every frame as JPEG with --save-frames all), truth/ (ground-truth side channel: ground_truth.json, frames_gt.jsonl,
annotated samples, overview.png). Prints a one-line JSON summary.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys

from swarm.interfaces import CameraSpec, CommsConfig, FaultConfig, NoiseProfile, ScenarioConfig
from swarm.sim.engine import SimOptions, run_scenario


def _load_factory(spec: str):
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr or "Controller")


def config_from_dict(d: dict) -> ScenarioConfig:
    d = dict(d)
    sub = {"camera": CameraSpec, "noise": NoiseProfile, "comms": CommsConfig, "faults": FaultConfig}
    for k, cls in sub.items():
        if isinstance(d.get(k), dict):
            d[k] = cls(**d[k])
    return ScenarioConfig(**d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML/JSON file with ScenarioConfig fields (CLI flags override)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--size", choices=["small", "medium", "large"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-frames", action="store_true", help="fast mode: no rendering (falsification)")
    ap.add_argument("--camera-hz", type=float, help="camera stream rate (default 1 Hz; demo 10 Hz)")
    ap.add_argument("--victims", type=int)
    ap.add_argument("--distractors", type=int)
    ap.add_argument("--nfz", type=int)
    ap.add_argument("--obstacle-density", type=float)
    ap.add_argument("--t-max", type=float, help="T_max (s); the trace then runs to at least 1.5 x T_max")
    ap.add_argument("--fault-level", choices=["none", "low", "high"])
    ap.add_argument("--kill-scout")
    ap.add_argument("--kill-time", type=float)
    ap.add_argument("--silent-drift", action="store_true")
    ap.add_argument("--blackout-start", type=float)
    ap.add_argument("--blackout-len", type=float)
    ap.add_argument("--loss", type=float)
    ap.add_argument("--delay", type=float)
    ap.add_argument("--jitter", type=float)
    ap.add_argument("--range", type=float, dest="range_m")
    ap.add_argument("--controller", help="package.module:factory (default: built-in lawnmower)")
    ap.add_argument("--sprite-mode", choices=["baked", "camera"], default="baked")
    ap.add_argument("--save-frames", default="6", help="number of sample PNGs, or 'all' (every frame as JPEG)")
    ap.add_argument("--crops-person", help="dir of person crops (default data/crops/person)")
    ap.add_argument("--crops-distractor", help="dir of distractor crops (default data/crops/distractor)")
    ap.add_argument("--tiles", help="comma-separated LINZ tiles (large: NW,NE,SW,SE)")
    ap.add_argument("--t-cap", type=float)
    ap.add_argument("--t-end", type=float, help="stop at exactly this sim time")
    a = ap.parse_args(argv)

    base: dict = {}
    if a.config:
        import yaml
        with open(a.config) as f:
            base = yaml.safe_load(f) or {}
    if a.seed is not None:
        base["seed"] = a.seed
    if "seed" not in base:
        ap.error("--seed is required (or give seed in --config)")
    if a.size:
        base["map_size"] = a.size
    for k, v in (("n_victims", a.victims), ("n_distractors", a.distractors), ("n_nfz", a.nfz),
                 ("obstacle_density", a.obstacle_density), ("t_max_s", a.t_max)):
        if v is not None:
            base[k] = v
    if a.no_frames:
        base["frames"] = False
    cfg = config_from_dict(base)
    if a.camera_hz is not None:
        cfg = dataclasses.replace(cfg, camera=dataclasses.replace(cfg.camera, rate_hz=a.camera_hz))
    cm = {k: v for k, v in (("loss", a.loss), ("delay_mean_s", a.delay), ("delay_jitter_s", a.jitter),
                            ("range_m", a.range_m)) if v is not None}
    if cm:
        cfg = dataclasses.replace(cfg, comms=dataclasses.replace(cfg.comms, **cm))
    fm = {k: v for k, v in (("level", a.fault_level), ("kill_scout", a.kill_scout), ("kill_time_s", a.kill_time),
                            ("blackout_start_s", a.blackout_start), ("blackout_len_s", a.blackout_len)) if v is not None}
    if a.silent_drift:
        fm["silent_drift"] = True
    if fm:
        cfg = dataclasses.replace(cfg, faults=dataclasses.replace(cfg.faults, **fm))
    opts = SimOptions(out_dir=a.out, sprite_mode=a.sprite_mode,
                      save_frames="all" if a.save_frames == "all" else int(a.save_frames),
                      crops_person=a.crops_person, crops_distractor=a.crops_distractor,
                      tiles=a.tiles.split(",") if a.tiles else None, t_cap_s=a.t_cap, t_end_s=a.t_end)
    if a.controller:
        opts.controller_factory = _load_factory(a.controller)
    res = run_scenario(cfg, opts)
    s = {k: v for k, v in res.summary.items() if k != "sample_frames"}
    s["out"] = a.out
    print(json.dumps(s, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
