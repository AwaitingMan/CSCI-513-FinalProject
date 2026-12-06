"""Load and validate the evaluation-matrix config; build the run list and one ScenarioConfig per run.

Guards (TARGETS rule 3): tuning and held-out seeds never overlap; T_max comes only from the calibration file
written by swarm.experiments.calibrate on tuning seeds; held-out runs need a calibrated T_max for their map size.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from swarm.interfaces import CommsConfig, FaultConfig, ScenarioConfig

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
SPLITS = ("tuning", "held_out")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RunSpec:
    map_size: str
    failure_level: str
    seed: int
    split: str

    @property
    def run_id(self) -> str:
        return f"{self.map_size}_{self.failure_level}_s{self.seed}"


def config_sha256(path: str | Path = DEFAULT_CONFIG) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    tun, held = list(cfg["seeds"]["tuning"]), list(cfg["seeds"]["held_out"])
    overlap = sorted(set(tun) & set(held))
    if overlap:
        raise ConfigError(f"tuning and held-out seeds overlap: {overlap}")
    if len(set(held)) != len(held) or len(set(tun)) != len(tun):
        raise ConfigError("duplicate seeds in a seed list")
    if not held:
        raise ConfigError("no held-out seeds in config")
    fl = cfg["matrix"]["failure_levels"]
    for lvl in fl:
        mine = cfg["failure_levels"][lvl]
        theirs = FaultConfig.preset(lvl)
        if (float(mine["loss"]), float(mine["blackout_len_s"]), bool(mine["kill"])) != \
                (float(theirs["loss"]), float(theirs["blackout_len_s"]), bool(theirs["kill"])):
            raise ConfigError(f"failure level {lvl}: config {mine} differs from swarm.interfaces.FaultConfig.preset "
                              f"{theirs}; the simulator would use a different preset")
    cfg["_path"] = str(path)
    cfg["_sha256"] = config_sha256(path)
    return cfg


def seeds(cfg: dict, split: str) -> list[int]:
    if split not in SPLITS:
        raise ConfigError(split)
    return list(cfg["seeds"][split])


def matrix_runs(cfg: dict, split: str = "held_out") -> list[RunSpec]:
    return [RunSpec(m, lvl, s, split) for m in cfg["matrix"]["map_sizes"] for lvl in cfg["matrix"]["failure_levels"]
            for s in seeds(cfg, split)]


def t_max_path(cfg: dict) -> Path:
    p = Path(cfg["calibration"]["t_max_file"])
    return p if p.is_absolute() else REPO / p


def load_t_max(cfg: dict, path: str | Path | None = None) -> dict[str, float]:
    p = Path(path) if path else t_max_path(cfg)
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    tun = set(seeds(cfg, "tuning"))
    out = {}
    for m, rec in doc["t_max"].items():
        used = set(rec["seeds"])
        if not used <= tun:
            raise ConfigError(f"T_max for {m} was calibrated on non-tuning seeds {sorted(used - tun)}")
        if rec.get("t_max_s") is not None:
            out[m] = float(rec["t_max_s"])
    return out


def scenario_for(cfg: dict, run: RunSpec, t_max: dict[str, float] | None = None, *,
                 require_t_max: bool = True, frames: bool | None = None) -> ScenarioConfig:
    """ScenarioConfig for one matrix run. Fault times / killed scout are left to swarm.sim.faults (per-seed draw)."""
    if run.split == "held_out" and run.seed not in seeds(cfg, "held_out"):
        raise ConfigError(f"seed {run.seed} is not a held-out seed")
    if run.split == "tuning" and run.seed not in seeds(cfg, "tuning"):
        raise ConfigError(f"seed {run.seed} is not a tuning seed")
    tm = (t_max or {}).get(run.map_size)
    if require_t_max and tm is None:
        raise ConfigError(f"no calibrated T_max for map size {run.map_size}; run swarm.experiments.calibrate first")
    lv = cfg["failure_levels"][run.failure_level]
    sc = cfg.get("scenario", {})
    return ScenarioConfig(
        seed=run.seed, map_size=run.map_size, t_max_s=tm, d_min_m=float(sc.get("d_min_m", 2.0)),
        comms=dataclasses.replace(CommsConfig(), loss=float(lv["loss"])),
        faults=FaultConfig(level=run.failure_level, blackout_len_s=float(lv["blackout_len_s"])),
        frames=bool(sc.get("frames", True) if frames is None else frames))
