"""Seeded random streams. One independent numpy Generator per concern, derived from the scenario seed
and a fixed integer stream id (no Python hash(), no wall clock), so adding draws to one concern never
shifts another (lesson from the spike, docs/research/01-simulator.md section 3.2)."""
from __future__ import annotations

import numpy as np

STREAM_IDS = {
    "scenario": 1,     # obstacles, NFZ, sun
    "truth": 2,        # victims and distractors (ground truth)
    "faults": 3,       # fault times drawn from the preset
    "wind": 4,         # Ornstein-Uhlenbeck gusts
    "sensors": 5,      # GNSS / baro bias processes, yaw bias
    "frame_noise": 6,  # per-frame attitude noise
    "comms": 7,        # loss and delay
    "render": 8,       # pixel noise, compositing jitter (never affects the trace)
    "controller": 9,   # free for controllers
    "crops": 10,       # placeholder crop synthesis
}


def stream(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), STREAM_IDS[name]]))
