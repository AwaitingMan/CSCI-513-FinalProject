"""Radio channel model: loss, delay + jitter, range gate, blackout (T-COORD-4)."""
from __future__ import annotations

import numpy as np

from swarm.interfaces import CommsConfig, TaskAck
from swarm.sim.comms import Channel

IDS = ["s0", "s1", "s2", "c"]
NEAR = {"s0": (0, 0, 40), "s1": (50, 0, 40), "s2": (100, 0, 40), "c": (0, 10, 60)}


def _run(loss=0.0, blackout=None, pos=NEAR, n=4000, cfg=CommsConfig()):
    ch = Channel(cfg, loss, blackout, IDS, np.random.default_rng(3))
    got, delays = 0, []
    for k in range(n):
        t = k * 0.1
        ch.send(t, "s0", "c", TaskAck(f"x{k}", 0, "s0", t), pos)
        for src, m in ch.deliver(t + 1.0)["c"]:
            got += 1
            delays.append(None)
    return ch, got


def test_loss_rate_takes_effect():
    for p in (0.0, 0.1, 0.3):
        ch, got = _run(loss=p)
        rate = 1 - got / 4000
        assert abs(rate - p) < 0.03, (p, rate)
        assert ch.stats["drop_loss"] == 4000 - got


def test_delay_within_bounds_and_ordered_delivery():
    cfg = CommsConfig(delay_mean_s=0.3, delay_jitter_s=0.1)
    ch = Channel(cfg, 0.0, None, IDS, np.random.default_rng(0))
    for k in range(500):
        ch.send(0.0, "s1", "c", TaskAck(str(k), 0, "s1", 0.0), NEAR)
    assert sum(len(v) for v in ch.deliver(0.199).values()) == 0
    arrivals = sorted(a for a, *_ in ch._heap)
    assert 0.2 - 1e-9 <= arrivals[0] and arrivals[-1] <= 0.4 + 1e-9
    assert len(ch.deliver(0.4)["c"]) == 500


def test_range_gate_drops_far_messages():
    far = dict(NEAR, c=(0.0, 2000.0, 60.0))
    ch, got = _run(pos=far, n=100)
    assert got == 0 and ch.stats["drop_range"] == 100


def test_blackout_drops_coordinator_link_only():
    ch = Channel(CommsConfig(), 0.0, (10.0, 20.0), IDS, np.random.default_rng(0))
    ch.send(15.0, "s0", "c", TaskAck("a", 0, "s0", 15.0), NEAR)        # dropped: coordinator link down
    ch.send(15.0, "s0", "s1", TaskAck("b", 0, "s0", 15.0), NEAR)       # scout-to-scout unaffected
    ch.send(9.99, "s0", "c", TaskAck("c", 0, "s0", 9.99), NEAR)        # in flight when the blackout starts
    out = ch.deliver(16.0)
    assert [m.task_id for _, m in out["s1"]] == ["b"]
    assert out["c"] == []
    assert ch.stats["drop_blackout"] == 2
    ch.send(21.0, "s0", "c", TaskAck("d", 0, "s0", 21.0), NEAR)
    assert [m.task_id for _, m in ch.deliver(22.0)["c"]] == ["d"]


def test_dead_nodes_neither_send_nor_receive():
    ch = Channel(CommsConfig(), 0.0, None, IDS, np.random.default_rng(0))
    ch.dead.add("s2")
    ch.send(0.0, "s2", "c", TaskAck("a", 0, "s2", 0.0), NEAR)
    ch.send(0.0, "c", "s2", TaskAck("b", 0, "c", 0.0), NEAR)
    assert all(v == [] for v in ch.deliver(1.0).values())
    assert ch.stats["drop_dead"] == 2
