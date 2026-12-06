"""Radio channel model (T-COORD-4; docs/research/04-coordination.md section 4.1).

Every message between drones goes through `Channel.send`. A message is dropped if, in this order:
  1. the sender or receiver is dead (failed scout radio is off);
  2. a coordinator-link blackout is active and the coordinator is an endpoint (at send or at arrival time);
  3. the true 3D distance between the endpoints exceeds range_m at send time;
  4. an i.i.d. Bernoulli(loss) draw says lost.
Otherwise it arrives after delay = max(0, delay_mean_s + U(-delay_jitter_s, +delay_jitter_s)); messages can be
reordered. Arrivals are handed out at the first control tick at or after the arrival time, ordered by
(arrival time, send sequence). Payloads are the swarm.interfaces dataclasses, passed by reference (all frozen).
All randomness is the "comms" stream, consumed in send order, which is deterministic.
Collision-avoidance neighbour state does NOT use this channel (local sensing, research 04 section 4.1).
"""
from __future__ import annotations

import heapq
from collections import Counter

import numpy as np

from swarm.interfaces import COORD_ID, CommsConfig


class Channel:
    def __init__(self, cfg: CommsConfig, loss: float, blackout: tuple | None, ids, rng: np.random.Generator):
        self.cfg = cfg
        self.loss = float(loss)
        self.blackout = blackout                 # (start, end) or None
        self.ids = list(ids)
        self.rng = rng
        self.dead: set = set()
        self._heap: list = []
        self._seq = 0
        self.stats = Counter()
        self.last_rx: dict = {}                  # (dst, src) -> last arrival time

    def blackout_active(self, t: float) -> bool:
        return self.blackout is not None and self.blackout[0] <= t < self.blackout[1]

    def send(self, t: float, src: str, dst: str, msg, pos: dict) -> None:
        dsts = [d for d in self.ids if d != src] if dst == "*" else [dst]
        for d in dsts:
            self.stats["sent"] += 1
            if src in self.dead or d in self.dead:
                self.stats["drop_dead"] += 1
                continue
            if COORD_ID in (src, d) and self.blackout_active(t):
                self.stats["drop_blackout"] += 1
                continue
            if float(np.linalg.norm(np.subtract(pos[src], pos[d]))) > self.cfg.range_m:
                self.stats["drop_range"] += 1
                continue
            u_loss, u_delay = self.rng.random(2)
            if u_loss < self.loss:
                self.stats["drop_loss"] += 1
                continue
            delay = max(0.0, self.cfg.delay_mean_s + (2.0 * u_delay - 1.0) * self.cfg.delay_jitter_s)
            self._seq += 1
            heapq.heappush(self._heap, (t + delay, self._seq, src, d, msg))

    def deliver(self, t: float) -> dict:
        out: dict = {i: [] for i in self.ids}
        eps = 1e-9
        while self._heap and self._heap[0][0] <= t + eps:
            ta, _, src, d, msg = heapq.heappop(self._heap)
            if d in self.dead:
                self.stats["drop_dead"] += 1
                continue
            if COORD_ID in (src, d) and self.blackout_active(ta):
                self.stats["drop_blackout"] += 1
                continue
            self.stats["delivered"] += 1
            self.last_rx[(d, src)] = ta
            out[d].append((src, msg))
        return out
