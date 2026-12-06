"""Waypoint follower that produces a desired velocity (before the CBF filter)."""
from __future__ import annotations

import numpy as np


def follow(pos, target, nxt, cruise: float, accel: float, climb: float, corner_r: float = 3.0,
           vel=None, lag_s: float = 0.0):
    """Desired velocity towards `target`, slowing for the turn at `target` towards `nxt` (None = stop).

    Corner speed v_c = max(cruise * cos(theta), sqrt(accel * corner_r) * cos(theta / 2)) for turn angle
    theta (0 for a reversal or the last waypoint); approach speed sqrt(v_c^2 + 2 a_b d_eff) with
    a_b = 0.75 * accel so an acceleration-limited point mass can make the turn. With the current velocity
    `vel` and the autopilot's velocity time constant `lag_s`, d_eff = d - |v_h| * lag_s: braking starts that
    much earlier (without it the simulator's 0.6 s lag overshot lane-end corners by 6-8 m toward an NFZ)."""
    pos = np.asarray(pos, float)
    tgt = np.asarray(target, float)
    d_vec = tgt - pos
    d = float(np.linalg.norm(d_vec))
    if d < 1e-6:
        return np.zeros(3)
    v_c = 0.0
    if nxt is not None:
        a = tgt[:2] - pos[:2]
        b = np.asarray(nxt, float)[:2] - tgt[:2]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-6 and nb > 1e-6:
            cos_t = float(np.clip(a @ b / (na * nb), -1.0, 1.0))
            cos_half = float(np.sqrt(max(0.0, (1.0 + cos_t) / 2.0)))
            v_c = min(cruise, max(cruise * cos_t, float(np.sqrt(accel * corner_r)) * cos_half))
    d_eff = d
    if vel is not None and lag_s > 0.0:
        d_eff = max(d - float(np.linalg.norm(np.asarray(vel, float)[:2])) * lag_s, 0.0)
    speed = min(cruise, float(np.sqrt(v_c ** 2 + 2.0 * 0.75 * accel * d_eff)))
    v = d_vec / d * speed
    if abs(v[2]) > climb:                       # vertical limit; keep horizontal heading
        v[2] = np.sign(v[2]) * climb
    sp = np.linalg.norm(v[:2])
    if sp > cruise:
        v[:2] *= cruise / sp
    return v
