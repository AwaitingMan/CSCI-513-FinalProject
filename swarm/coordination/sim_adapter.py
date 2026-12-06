"""Brain adapter: plugs the coordination controllers into the simulator's hook (swarm/sim/brain.py).

    .venv/bin/python -m swarm.sim.run --controller swarm.coordination.sim_adapter:make_controller ...

Factory: `make_controller(public: PublicScenario) -> SimController`. Each 0.1 s tick the engine calls
`step(t, {drone_id: Observation})` for live drones and applies the returned `{drone_id: Command}`:
  - one ScoutController per scout and one CoordinatorController for "c", each with its own state (the
    PerDroneController rule: drones exchange information only through Command.outbox);
  - Observation.inbox [(src, msg)] -> the controller's inbox; ControlOutput.messages -> Command.outbox;
  - Observation.neighbors (id, dx, dy, dz, dvx, dvy, dvz) relative -> [(rel_pos, abs_vel)] for the CBF filter;
  - ControlOutput.velocity (CBF-filtered) -> Command.velocity every tick. The simulator only applies velocity
    overrides in FLYING mode, so on a drone's first tick on the ground the adapter also sends a one-point
    waypoint list above its pad (this switches GROUND -> FLYING); after that only velocities are sent;
  - Observation.frames -> tags through an optional per-scout perception callable (see `perception`); with
    none, scouts emit no tags (coverage, fault handling, separation and NFZ still run; victims cannot be
    found). Killed scouts get no observation; the simulator lands them.
Optional engine hooks: trace_signals() (fault_det, orphans, orphan_age, declared_failed_s0..s2) and done()
(coordinator mission_complete, plus 5 s so the last events reach the log).

Only public data is used: PublicScenario (never swarm.sim.truth) and the sanitised ScenarioConfig.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from swarm.interfaces import COORD_ID, SCOUT_IDS
from swarm.sim.brain import Command

from .controller import CoordinatorController, ScoutController
from .gridmap import GridMap
from .params import CoordParams

# perception(scout_id, public) -> callable(obs) -> [Tag]   (obs = brain.Observation of that scout)
PerceptionFactory = Callable[[str, object], Callable[[object], list]]


class SimController:
    def __init__(self, pub, params: Optional[CoordParams] = None, perception: Optional[PerceptionFactory] = None):
        self.pub = pub
        cfg = pub.cfg
        self.p = params or CoordParams.from_scenario(cfg)
        self.grid = GridMap.from_public(pub, nfz_margin_m=self.p.nfz_margin_m, nfz_extra_m=self.p.nfz_extra_m,
                                        cover_r_m=self.p.cover_r_m)
        self.ids = list(SCOUT_IDS[: cfg.n_scouts])
        self.coord = CoordinatorController(cfg, self.grid, {s: pub.launch[s][:2] for s in self.ids},
                                           pub.launch[COORD_ID], self.p, scout_ids=self.ids)
        self.scouts = {s: ScoutController(s, self.grid, self.p, pub.launch[s]) for s in self.ids}
        self.perc = {s: perception(s, pub) for s in self.ids} if perception is not None else {}
        self.launched: set = set()
        self.t = 0.0
        self.t_complete: Optional[float] = None

    def step(self, t: float, obs: dict) -> dict:
        self.t = t
        out = {}
        for d in sorted(obs):
            o = obs[d]
            vel = np.asarray(o.est_vel, float)
            nb = [((n[1], n[2], n[3]), tuple(vel + np.array(n[4:7], float))) for n in o.neighbors]
            msgs = [m for _, m in o.inbox]
            if d == COORD_ID:
                co = self.coord.step(t, msgs, o.est_pos, nb)
                alt = self.p.coord_alt_m
            elif d in self.scouts:
                tags = self.perc[d](o) if d in self.perc else []
                co = self.scouts[d].step(t, o.est_pos, o.est_vel, msgs, tags, nb)
                alt = self.p.survey_alt_m
            else:
                continue
            cmd = Command(velocity=tuple(float(v) for v in co.velocity),
                          outbox=[(m.dst, m.msg) for m in co.messages], events=list(co.events), status=co.status)
            if d not in self.launched and o.mode in ("GROUND", "LANDED"):
                self.launched.add(d)
                x, y, _ = o.est_pos
                cmd.waypoints = [(float(x), float(y), float(alt))]      # GROUND -> FLYING; velocity takes over
            out[d] = cmd
        if self.coord.mission_complete and self.t_complete is None:
            self.t_complete = t
        return out

    def trace_signals(self) -> dict:
        return self.coord.trace_signals(self.t)

    def done(self) -> bool:
        return self.t_complete is not None and self.t >= self.t_complete + 5.0


def make_controller(pub) -> SimController:
    """Engine factory (no perception wired: no tags). See onnx_perception for a detector-backed variant."""
    return SimController(pub)


def onnx_perception(model_path: str, confidence_model=None) -> PerceptionFactory:
    """Per-scout perception from the perception package: OnnxDetector -> LookTracker -> interfaces.Tag.

    Needs rendered frames (ScenarioConfig.frames True); frames without an image are skipped. The confidence
    model defaults to the tracker's placeholder (UncalibratedConfidence) until the perception agent's fitted
    model is passed. Untested end to end by the coordination agent (no HERIDAL-trained weights here)."""
    def factory(scout_id: str, pub):
        from swarm.perception import DetectorConfig, LookTracker, OnnxDetector
        from swarm.perception.geotag import GeotagNoise
        det = OnnxDetector(DetectorConfig(model_path=model_path))
        kw = {} if confidence_model is None else {"confidence_model": confidence_model}
        trk = LookTracker(scout_id=scout_id, noise=GeotagNoise.from_profile(pub.cfg.noise), **kw)

        def run(o) -> list:
            tags = []
            for fr, img in o.frames:
                if img is None:
                    continue
                tags += trk.update(fr, det.detect_frame(fr, img), velocity_xy=tuple(o.est_vel[:2]))
            return tags
        return run
    return factory
