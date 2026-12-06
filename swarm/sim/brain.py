"""The pluggable "brain" hook: how coordination (and onboard perception) code drives the simulator.

Every control tick (10 Hz, t = 0.0, 0.1, ...) the engine calls `controller.step(t, obs)` with one Observation per
LIVE drone (failed drones get no observation and their commands are ignored) and expects a Command per drone id
(missing ids = no change). Rules a controller must follow (the engine can only partly enforce them):
  - information moves between drones ONLY through Command.outbox (delivered by the radio model, swarm.sim.comms);
    a controller object that hosts several drones must keep their states separate (use PerDroneController);
  - never import swarm.sim.truth; never read cfg.n_victims / n_distractors (they are hidden as -1).

Factories: the engine builds the controller with `factory(public: PublicScenario)` (public.cfg is the sanitised
ScenarioConfig). Pass `--controller package.module:factory` to swarm.sim.run, or `controller_factory=` to
swarm.sim.engine.run_scenario.

Optional controller methods read by the engine every tick:
  trace_signals() -> dict with any of: fault_det, orphans, orphan_age, declared_failed_s0..s2 (0 if missing)
  done() -> bool   mission over (the engine stops once done and the minimum trace length is reached)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np

from swarm.interfaces import Event, Frame, Status, Task


@dataclass
class Observation:
    drone_id: str
    t: float
    est_pos: tuple                 # (x, y, z) GNSS + baro estimate, ENU m; z above flat ground
    est_vel: tuple                 # (vx, vy, vz) m/s
    est_yaw: float                 # rad, from East CCW (true heading + yaw noise is only in Frames; this is the
                                   # autopilot heading, assumed accurate enough for control)
    airborne: bool
    mode: str                      # GROUND, FLYING, LANDING, LANDED, ...
    path_index: int                # index of the waypoint currently being flown to in the active list
    n_waypoints: int               # length of the active waypoint list
    inbox: list = field(default_factory=list)       # [(src_id, message)] delivered since the last tick
    frames: list = field(default_factory=list)      # scouts: [(Frame, image ndarray BGR uint8 or None)]
    neighbors: list = field(default_factory=list)   # local sensing (no radio), within 50 m:
                                                    # [(drone_id, dx, dy, dz, dvx, dvy, dvz)] relative to self


@dataclass
class Command:
    task: Optional[Task] = None                     # fly task.waypoints (replaces the active list)
    waypoints: Optional[Sequence] = None            # or raw [(x, y, z), ...] (replaces the active list)
    velocity: Optional[tuple] = None                # (vx, vy, vz): overrides waypoint following this tick
    land: bool = False                              # descend at the current position and land
    outbox: list = field(default_factory=list)      # [(dst_id or "*", message)]
    events: list = field(default_factory=list)      # [Event] appended to events.jsonl
    status: Optional[Status] = None                 # informational, recorded only via the controller's messages


class Controller(Protocol):
    def step(self, t: float, obs: dict) -> dict: ...


class DroneBrain(Protocol):
    def step(self, obs: Observation) -> Command: ...


class PerDroneController:
    """Adapter: one independent brain object per drone, plus optional shared trace-signal / done sources."""

    def __init__(self, brains: dict, signals_from: Optional[object] = None, done_from: Optional[object] = None):
        self.brains = brains
        self._signals = signals_from
        self._done = done_from

    def step(self, t: float, obs: dict) -> dict:
        return {d: self.brains[d].step(o) for d, o in sorted(obs.items()) if d in self.brains}

    def trace_signals(self) -> dict:
        return self._signals.trace_signals() if self._signals is not None else {}

    def done(self) -> bool:
        return bool(self._done.done()) if self._done is not None else False


NEIGHBOR_RANGE_M = 50.0


def neighbors_of(i: int, ids: list, pos: np.ndarray, vel: np.ndarray, airborne: np.ndarray) -> list:
    out = []
    for j, d in enumerate(ids):
        if j == i or not airborne[j]:
            continue
        dp = pos[j] - pos[i]
        if float(np.linalg.norm(dp)) <= NEIGHBOR_RANGE_M:
            dv = vel[j] - vel[i]
            out.append((d, *(float(v) for v in dp), *(float(v) for v in dv)))
    return out


__all__ = ["Observation", "Command", "Controller", "DroneBrain", "PerDroneController", "Event", "Frame"]
