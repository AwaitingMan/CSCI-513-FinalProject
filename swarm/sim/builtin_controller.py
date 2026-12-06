"""Trivial built-in controller so the simulator runs on its own. A stand-in, NOT the project's coordinator.

- Coordinator: sends each scout one search Task (resent every 0.2 s until TaskAck), climbs to coord_alt_m over its
  pad, holds over the map centre, tracks heartbeats (telemetry, 3 s timeout, declared failed only if another scout
  was heard within the timeout; all scouts silent = link outage, then one timeout of grace after it ends), and lands back on its pad once every scout is LANDED or declared failed.
  It does NOT reassign a failed scout's strip, so `orphans` / `orphan_age` stay up after a failure.
- Scouts: wait on the ground for their Task, ack it, fly it (vertical climb, then a lawnmower over a fixed vertical
  strip, one third of the map width each), land where the strip ends, send Telemetry at 5 Hz throughout.
- Lanes run south-north on cell centres, 3 cells (30 m) apart (footprint across-track 48.4 m). Lanes and transits
  use only reachable cells at least one cell away from any NFZ cell (BFS through the grid), so the planned path
  keeps >= 15 m from NFZ polygons before GNSS navigation error.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage

from swarm.interfaces import COORD_ID, SCOUT_IDS, Event, Status, Task, TaskAck, Telemetry
from swarm.sim.brain import Command, Observation
from swarm.sim.scenario import NFZ, PublicScenario

LANE_CELLS = 3
TELEMETRY_EVERY_TICKS = 2          # 10 Hz ticks -> 5 Hz telemetry
RESEND_S = 0.2


def flyable_mask(pub: PublicScenario) -> np.ndarray:
    near_nfz = ndimage.binary_dilation(pub.grid == NFZ, structure=np.ones((3, 3), bool))
    return pub.reachable & ~near_nfz


def bfs_path(mask: np.ndarray, a: tuple, b: tuple) -> list:
    """4-connected shortest cell path a -> b over mask (inclusive). [] if unreachable."""
    if a == b:
        return [a]
    ny, nx = mask.shape
    prev = {a: None}
    q = deque([a])
    while q:
        cur = q.popleft()
        if cur == b:
            break
        r, c = cur
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < ny and 0 <= nb[1] < nx and mask[nb] and nb not in prev:
                prev[nb] = cur
                q.append(nb)
    if b not in prev:
        return []
    path, cur = [], b
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]


def _simplify(cells: list) -> list:
    if len(cells) <= 2:
        return cells
    out = [cells[0]]
    for i in range(1, len(cells) - 1):
        d0 = (cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1])
        d1 = (cells[i + 1][0] - cells[i][0], cells[i + 1][1] - cells[i][1])
        if d0 != d1:
            out.append(cells[i])
    out.append(cells[-1])
    return out


def plan_strip(pub: PublicScenario, mask: np.ndarray, k: int, n: int, pad_xy: tuple, alt: float) -> list:
    ny, nx = mask.shape
    c0, c1 = round(k * nx / n), round((k + 1) * nx / n)
    cols = list(range(c0 + 1, c1, LANE_CELLS))
    if cols and (c1 - 1) - cols[-1] > 2:
        cols.append(c1 - 1)
    runs = []
    for li, c in enumerate(cols):
        rows = np.flatnonzero(mask[:, c])
        if len(rows) == 0:
            continue
        splits = np.flatnonzero(np.diff(rows) > 1)
        segs = [(int(s[0]), int(s[-1])) for s in np.split(rows, splits + 1)]
        if li % 2 == 1:
            segs = [(b, a) for a, b in reversed(segs)]
        runs += [((a, c), (b, c)) for a, b in segs]
    wps = [(pad_xy[0], pad_xy[1], alt)]
    cur = pub.cell_of(*pad_xy)
    for a, b in runs:
        path = bfs_path(mask, cur, a)
        if not path:
            continue
        for cell in _simplify(path)[1:]:
            wps.append((*pub.cell_center(*cell), alt))
        if b != a:
            wps.append((*pub.cell_center(*b), alt))
        cur = b
    return wps


class _Scout:
    def __init__(self, sid: str):
        self.sid = sid
        self.task: Task | None = None
        self.epoch = -1
        self.seq = 0
        self.tick = 0
        self.landing = False

    def step(self, o: Observation) -> Command:
        cmd = Command()
        for src, m in o.inbox:
            if isinstance(m, Task) and m.assigned_scout == self.sid and m.epoch >= self.epoch:
                cmd.outbox.append((COORD_ID, TaskAck(m.task_id, m.epoch, self.sid, o.t)))
                if self.task is None or m.task_id != self.task.task_id:
                    self.task, self.epoch, self.landing = m, m.epoch, False
                    cmd.task = m
        if self.task is not None and not self.landing and o.airborne and o.path_index >= o.n_waypoints:
            cmd.land, self.landing = True, True
        if o.mode == "LANDED":
            st = Status.LANDED
        elif self.landing or o.mode == "LANDING":
            st = Status.LANDING
        elif self.task is None:
            st = Status.IDLE
        elif o.path_index == 0:
            st = Status.TAKEOFF
        else:
            st = Status.SWEEP
        if self.tick % TELEMETRY_EVERY_TICKS == 0:
            self.seq += 1
            cmd.outbox.append((COORD_ID, Telemetry(self.sid, o.t, self.seq, *o.est_pos, *o.est_vel, st,
                                                   self.task.task_id if self.task else None, o.path_index)))
        self.tick += 1
        return cmd


class _Coordinator:
    def __init__(self, pub: PublicScenario, plans: dict):
        self.pub = pub
        cfg = pub.cfg
        self.timeout = cfg.comms.heartbeat_timeout_s
        self.tasks = {s: Task(f"search-{s}-e0", 0, "search", s, 0.0, tuple(plans[s])) for s in plans}
        self.acked: set = set()
        self.last_sent = {s: -1e9 for s in plans}
        self.last_heard = {s: 0.0 for s in plans}
        self.status = {s: Status.IDLE for s in plans}
        self.declared: dict = {}
        self.fault_det = 0
        self.returning = False
        self.landed = False
        pad = pub.launch[COORD_ID]
        self.station = [(pad[0], pad[1], cfg.coord_alt_m), (pub.width_m / 2, pub.height_m / 2, cfg.coord_alt_m)]
        self.home = [(pad[0], pad[1], cfg.coord_alt_m), (pad[0], pad[1], 5.0)]
        self.started = False
        self.t = 0.0
        self.in_outage = False
        self.grace_until = -1.0

    def step(self, o: Observation) -> Command:
        cmd = Command()
        t = self.t = o.t
        if not self.started:
            cmd.waypoints, self.started = self.station, True
        for src, m in o.inbox:
            if src in self.last_heard:
                self.last_heard[src] = t
                if src in self.declared:
                    del self.declared[src]
                    cmd.events.append(Event(t, "scout_rejoined", COORD_ID, {"scout": src}))
            if isinstance(m, TaskAck) and m.drone_id in self.tasks and m.task_id == self.tasks[m.drone_id].task_id:
                self.acked.add(m.drone_id)
            if isinstance(m, Telemetry):
                self.status[m.drone_id] = m.status
        for s in sorted(self.tasks):
            if s not in self.acked and t - self.last_sent[s] >= RESEND_S - 1e-9:
                if self.last_sent[s] < 0:
                    cmd.events.append(Event(t, "task_assigned", COORD_ID, {"task_id": self.tasks[s].task_id, "scout": s}))
                self.last_sent[s] = t
                cmd.outbox.append((s, self.tasks[s]))
        # outage rule (research 04 s4.3): if every live scout went silent, it is a link outage, not failures;
        # after the link returns, wait one more timeout before declaring anyone, so late scouts can be heard.
        live = [x for x in self.tasks if x not in self.declared]
        if live and all(t - self.last_heard[x] > self.timeout for x in live):
            self.in_outage = True
        elif self.in_outage:
            self.in_outage, self.grace_until = False, t + self.timeout
        for s in sorted(self.tasks):
            if self.in_outage or t < self.grace_until:
                break
            silent = t - self.last_heard[s] > self.timeout
            others = any(t - self.last_heard[x] <= self.timeout for x in self.tasks if x != s and x not in self.declared)
            if silent and others and s not in self.declared:
                self.declared[s] = t
                self.fault_det = 1
                cmd.events.append(Event(t, "hb_timeout", COORD_ID, {"scout": s, "last_heard": self.last_heard[s]}))
        done = all(self.status[s] == Status.LANDED or s in self.declared for s in self.tasks)
        if done and not self.returning and t > 1.0:
            self.returning = True
            cmd.waypoints = self.home
            cmd.events.append(Event(t, "mission_complete", COORD_ID, {"declared_failed": sorted(self.declared)}))
        if self.returning and not self.landed and o.path_index >= o.n_waypoints and o.airborne:
            cmd.land = True
        if o.mode == "LANDED" and self.returning:
            self.landed = True
        return cmd

    def trace_signals(self) -> dict:
        sig = {"fault_det": self.fault_det, "orphans": len(self.declared),
               "orphan_age": (self.t - min(self.declared.values())) if self.declared else 0.0}
        for s in SCOUT_IDS:
            sig[f"declared_failed_{s}"] = 1 if s in self.declared else 0
        return sig


class LawnmowerController:
    """Built-in stand-in controller. Factory signature: LawnmowerController(public_scenario)."""

    def __init__(self, pub: PublicScenario):
        mask = flyable_mask(pub)
        alt = pub.cfg.camera.survey_alt_m
        scouts = [s for s in SCOUT_IDS[:pub.cfg.n_scouts]]
        self.plans = {s: plan_strip(pub, mask, k, len(scouts), pub.launch[s][:2], alt) for k, s in enumerate(scouts)}
        self.coord = _Coordinator(pub, self.plans)
        self.scouts = {s: _Scout(s) for s in scouts}

    def step(self, t: float, obs: dict) -> dict:
        out = {}
        for d in sorted(obs):
            if d == COORD_ID:
                out[d] = self.coord.step(obs[d])
            elif d in self.scouts:
                out[d] = self.scouts[d].step(obs[d])
        return out

    def trace_signals(self) -> dict:
        return self.coord.trace_signals()

    def done(self) -> bool:
        return self.coord.landed
