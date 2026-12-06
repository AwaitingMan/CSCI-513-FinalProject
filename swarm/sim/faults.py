"""Fault schedule from FaultConfig (decision 2: a killed scout lands; D3 presets are PENDING, planner's proposal).

Explicit FaultConfig fields always win. For level "low"/"high", missing values come from FaultConfig.preset():
  loss          = comms.loss if > 0 else preset loss (0.10 / 0.30)
  blackout_len  = faults.blackout_len_s if > 0 else preset (10 s / 30 s)
  blackout_start, kill_time = drawn uniformly in [0.2, 0.6] x T_ref, T_ref = t_max_s if set else NOMINAL_MISSION_S
  kill_scout (high only) = drawn uniformly from the scouts
The "faults" stream always draws the same four numbers in the same order, so presets do not shift other draws.
The schedule is hidden from controllers: they must detect faults themselves.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from swarm.interfaces import SCOUT_IDS, FaultConfig, ScenarioConfig
from swarm.sim.rng import stream

# Reference mission length per map size for drawing fault times, measured with the built-in lawnmower controller
# on seed 0 (no faults): 290.1 s, 694.7 s, 2546.7 s, rounded up. A placeholder until T_max is fixed on tuning seeds (PLAN section 5).
NOMINAL_MISSION_S = {"small": 300.0, "medium": 700.0, "large": 2550.0}


@dataclass(frozen=True)
class FaultSchedule:
    level: str
    loss: float
    kill_scout: Optional[str]
    kill_time_s: Optional[float]
    silent_drift: bool
    blackout_start_s: Optional[float]
    blackout_len_s: float

    @property
    def blackout(self) -> Optional[tuple]:
        if self.blackout_start_s is None or self.blackout_len_s <= 0:
            return None
        return (self.blackout_start_s, self.blackout_start_s + self.blackout_len_s)

    def to_json(self) -> dict:
        return asdict(self)


def make_fault_schedule(cfg: ScenarioConfig) -> FaultSchedule:
    f: FaultConfig = cfg.faults
    rng = stream(cfg.seed, "faults")
    u_blk, u_kill, u_who, _spare = (float(v) for v in rng.random(4))
    t_ref = cfg.t_max_s if cfg.t_max_s else NOMINAL_MISSION_S[cfg.map_size]
    loss, blk_len, kill = cfg.comms.loss, f.blackout_len_s, False
    if f.level != "none":
        p = FaultConfig.preset(f.level)
        loss = cfg.comms.loss if cfg.comms.loss > 0 else p["loss"]
        blk_len = f.blackout_len_s if f.blackout_len_s > 0 else p["blackout_len_s"]
        kill = p["kill"]
    blk_start = f.blackout_start_s
    if blk_start is None and blk_len > 0:
        blk_start = (0.2 + 0.4 * u_blk) * t_ref
    who, when = f.kill_scout, f.kill_time_s
    if who is None and kill:
        who = SCOUT_IDS[min(int(u_who * len(SCOUT_IDS)), len(SCOUT_IDS) - 1)]
    if who is not None and when is None:
        when = (0.2 + 0.4 * u_kill) * t_ref
    if who is not None and who not in SCOUT_IDS:
        raise ValueError(f"kill_scout must be one of {SCOUT_IDS}, got {who!r}")
    return FaultSchedule(f.level, float(loss), who, None if when is None else float(when), bool(f.silent_drift),
                         None if blk_start is None else float(blk_start), float(blk_len))
