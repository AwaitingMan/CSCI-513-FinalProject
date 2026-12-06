"""Toy 4-drone model for testing the falsification harness. NOT the project simulator; its numbers are not results.

Ported and extended from spikes/formal/toy_swarm.py. Three scouts cross a 150 m square to their sector goals at
40 m altitude while the coordinator hovers above the crossing point at 60 m. Every scout runs the same reactive
separation controller on neighbour positions received over a lossy, delayed peer link, and is pushed away from
one circular no-fly zone. Coordinator logic: 5 Hz heartbeats over a lossy link, 3 s heartbeat timeout
(suppressed while the coordinator knows its link is blacked out, with a fresh grace period when it returns),
then the failed scout's remaining sector work is split between the survivors; each half is a task resent
every 0.5 s until acknowledged. The first survivor also flies to the failed scout's goal. A killed scout either
lands (decision 2: alive=0) or, if silent_drift, keeps flying uncontrolled and drifts with the wind.
Coverage is an analytic work model (each scout covers its third of the area at a fixed rate).

simulate(params, seed) -> trace dict with exactly swarm.interfaces.trace_columns() at 10 Hz.
"""
from __future__ import annotations

import numpy as np

from swarm.formal.synth import closest_approach
from swarm.interfaces import (DRONE_IDS, SCOUT_IDS, SEP_PAIRS, TRACE_DT_S, CommsConfig, FaultConfig,
                              ScenarioConfig, trace_columns)

DT = TRACE_DT_S
T_END = 90.0
T_MAX_TOY = 55.0                 # toy T_max: 1.1 x nominal t95 (47.5 s) rounded up; toy constant, not calibrated
R_AVOID, K_AVOID, V_MAX = 12.0, 10.0, 10.0
CRUISE = np.array([6.0, 4.5, 7.0])   # per-scout cruise speed (m/s); unequal so the crossing is not symmetric
DRIFT = 0.3
SCOUT_ALT, COORD_ALT = 40.0, 60.0
NFZ_C, NFZ_R = np.array([42.0, 92.0]), 9.0
NFZ_MARGIN, K_NFZ = 5.0, 4.0
COMMS = CommsConfig()
HB_TIMEOUT = COMMS.heartbeat_timeout_s
HB_PERIOD = 1.0 / COMMS.telemetry_hz
TASK_RESEND_S = 0.5
WORK_RATE = 1.0 / 150.0          # coverage fraction per second per scout; nominal finish at 50 s

START = np.array([[0.0, 0.0], [150.0, 0.0], [75.0, -20.0]])
GOAL = np.array([[150.0, 150.0], [0.0, 150.0], [75.0, 180.0]])
COORD_XY = np.array([75.0, 75.0])

# search space: name -> (low, high). Categorical choices are encoded as continuous ranges (see decode()).
BOUNDS = {
    "kill_scout_u": (0.0, 3.0),        # floor -> s0/s1/s2
    "t_fail": (5.0, 60.0),
    "silent_drift_u": (0.0, 1.0),      # >= 0.5 -> silent drift instead of landing
    "blackout_start": (0.0, 60.0),
    "blackout_len": (0.0, 30.0),
    "pkt_loss": (0.0, 0.30),
    "delay_s": (0.0, 1.0),
    "wind_x": (-1.5, 1.5),
    "wind_y": (-1.5, 1.5),
    "start_dx_s0": (-5.0, 5.0),
    "start_dx_s1": (-5.0, 5.0),
    "start_dx_s2": (-5.0, 5.0),
}


def decode(params: dict) -> dict:
    p = dict(params)
    p["kill_scout"] = int(min(2, max(0, np.floor(p["kill_scout_u"]))))
    p["silent_drift"] = bool(p["silent_drift_u"] >= 0.5)
    return p


def config(params: dict | None = None, seed: int = 0) -> ScenarioConfig:
    """ScenarioConfig describing a toy run (used for monitor parameters and logs)."""
    p = decode(params) if params else None
    faults = FaultConfig(level="high",
                         kill_scout=f"s{p['kill_scout']}" if p else None, kill_time_s=p["t_fail"] if p else None,
                         blackout_start_s=p["blackout_start"] if p else None,
                         blackout_len_s=p["blackout_len"] if p else 0.0,
                         silent_drift=p["silent_drift"] if p else False)
    comms = CommsConfig(loss=p["pkt_loss"] if p else 0.0)
    return ScenarioConfig(seed=seed, map_size="small", t_max_s=T_MAX_TOY, faults=faults, comms=comms, frames=False)


def _nfz_sd(xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xy - NFZ_C, axis=-1) - NFZ_R


def simulate(params: dict, seed: int = 0) -> dict[str, np.ndarray]:
    p = decode(params)
    rng = np.random.default_rng([seed, 513])
    n = int(round(T_END / DT)) + 1
    t = np.round(np.arange(n) * DT, 6)
    lag = int(round(p["delay_s"] / DT))
    wind = np.array([p["wind_x"], p["wind_y"]])
    loss = float(p["pkt_loss"])
    kill = p["kill_scout"]
    t_fail = float(p["t_fail"])
    b0, b1 = float(p["blackout_start"]), float(p["blackout_start"] + p["blackout_len"])
    has_blk = p["blackout_len"] > 0

    goal = GOAL.copy()
    P = np.zeros((n, 3, 2))
    P[0] = START + np.array([[p["start_dx_s0"], 0.0], [p["start_dx_s1"], 0.0], [p["start_dx_s2"], 0.0]])
    bcast = np.zeros((n, 3, 2))       # last position each scout's peers have received from it
    bcast[0] = P[0]
    alive = np.ones((n, 3))
    truly = np.zeros((n, 3))
    declared = np.zeros((n, 3))
    last_rx = np.zeros(3)             # coordinator: last heartbeat received
    timer_ref = np.zeros(3)           # coordinator: timeout reference (reset after a known blackout)
    is_declared = np.zeros(3, bool)
    t_declared = None
    pending = []                      # unacked orphan task recipients
    next_send = 0.0
    work = np.zeros(3)                # own-sector work done (fraction of the area)
    orphan_queue = np.zeros(3)        # reassigned work each survivor must still do
    orphan_left = 0.0                 # failed scout's remaining work not yet acknowledged by anyone
    cov = np.zeros(n)
    fault_det = np.zeros(n)
    orphans = np.zeros(n)
    orphan_age = np.zeros(n)
    blackout = np.zeros(n)
    link_age = np.zeros(n)
    since_end = np.full(n, -1.0)
    was_blk = False

    for k in range(n):
        tk = t[k]
        failed = tk >= t_fail
        in_blk = has_blk and (b0 <= tk < b1)
        blackout[k] = float(in_blk)
        if has_blk and tk >= b1:
            since_end[k] = tk - b1
        if failed:
            truly[k, kill] = 1.0
            if not p["silent_drift"]:
                alive[k, kill] = 0.0

        # --- coordinator link: heartbeats at 5 Hz from every scout that can still talk
        if abs((tk / HB_PERIOD) - round(tk / HB_PERIOD)) < 1e-6:
            for i in range(3):
                if (i == kill and failed) or in_blk:
                    continue
                if rng.random() >= loss:
                    last_rx[i] = tk
                    timer_ref[i] = max(timer_ref[i], tk)
        if was_blk and not in_blk:
            timer_ref[:] = tk          # grace period after a known blackout
        was_blk = in_blk
        live = [i for i in range(3) if truly[k, i] < 0.5]
        link_age[k] = max(tk - last_rx[i] for i in live) if live else 0.0
        if not in_blk:
            for i in range(3):
                if not is_declared[i] and tk - timer_ref[i] >= HB_TIMEOUT - 1e-9:
                    is_declared[i] = True
                    if t_declared is None:
                        t_declared = tk
                    if i == kill and failed:
                        orphan_left = max(0.0, 1.0 / 3.0 - work[i])
                        pending = [j for j in range(3) if j != i and not is_declared[j]]
                        next_send = tk
        declared[k] = is_declared
        # --- task resend until acknowledged (task and ack both cross the lossy link)
        if pending and not in_blk and tk >= next_send - 1e-9:
            for j in list(pending):
                if rng.random() >= loss and rng.random() >= loss:
                    pending.remove(j)
                    orphan_queue[j] += orphan_left / 2.0
                    if j == min([x for x in range(3) if x != kill]):
                        goal[j] = GOAL[kill]
            if not pending:
                orphan_left = 0.0
            next_send = tk + TASK_RESEND_S
        if t_declared is not None:
            fault_det[k] = 1.0
        orphans[k] = len(pending)
        orphan_age[k] = (tk - t_declared) if pending else 0.0

        # --- coverage work model
        for i in range(3):
            if truly[k, i] >= 0.5:
                continue
            if work[i] < 1.0 / 3.0:
                work[i] = min(1.0 / 3.0, work[i] + WORK_RATE * DT)
            elif orphan_queue[i] > 0:
                d = min(orphan_queue[i], WORK_RATE * DT)
                orphan_queue[i] -= d
                work[i] += d
        cov[k] = min(1.0, float(work.sum()))

        if k == n - 1:
            break
        # --- motion
        seen = bcast[max(k - lag, 0)]
        v = np.zeros((3, 2))
        for i in range(3):
            if i == kill and failed:
                v[i] = DRIFT * wind if p["silent_drift"] else 0.0
                continue
            e = goal[i] - P[k, i]
            d = np.linalg.norm(e)
            v[i] = CRUISE[i] * e / d if d > 0.5 else 0.0
            r = P[k, i] - seen
            dist = np.linalg.norm(r, axis=1)
            for j in range(3):
                if j != i and alive[k, j] >= 0.5 and 1e-6 < dist[j] < R_AVOID:
                    v[i] += K_AVOID * (R_AVOID - dist[j]) / R_AVOID * r[j] / dist[j]
            sd = _nfz_sd(P[k, i])
            if sd < NFZ_MARGIN:
                nrm = (P[k, i] - NFZ_C) / max(1e-9, np.linalg.norm(P[k, i] - NFZ_C))
                v[i] += K_NFZ * (NFZ_MARGIN - sd) / NFZ_MARGIN * nrm
            sp = np.linalg.norm(v[i])
            if sp > V_MAX:
                v[i] *= V_MAX / sp
            v[i] = v[i] + 0.5 * wind
        P[k + 1] = P[k] + DT * v
        if not p["silent_drift"]:
            P[k + 1, kill] = np.where(failed, P[k, kill], P[k + 1, kill])
        bcast[k + 1] = bcast[k]
        for i in range(3):
            if i == kill and failed:
                continue                     # stops broadcasting
            if rng.random() >= loss:
                bcast[k + 1, i] = P[k + 1, i]

    # --- trace assembly
    tr = {"t": t}
    pos = {}
    for i, s in enumerate(SCOUT_IDS):
        z = np.full(n, SCOUT_ALT)
        if not p["silent_drift"]:
            dead = t >= t_fail
            if i == kill:
                z[dead] = np.maximum(0.0, SCOUT_ALT - 2.0 * (t[dead] - t_fail))
        pos[s] = np.column_stack([P[:, i, 0], P[:, i, 1], z])
        tr[f"alive_{s}"] = alive[:, i]
        tr[f"nfz_sd_{s}"] = _nfz_sd(P[:, i])
    pos["c"] = np.column_stack([np.full(n, COORD_XY[0]), np.full(n, COORD_XY[1]), np.full(n, COORD_ALT)])
    tr["alive_c"] = np.ones(n)
    tr["nfz_sd_c"] = _nfz_sd(np.tile(COORD_XY, (n, 1)))
    for d in DRONE_IDS:
        v = np.gradient(pos[d], DT, axis=0)
        tr.update({f"x_{d}": pos[d][:, 0], f"y_{d}": pos[d][:, 1], f"z_{d}": pos[d][:, 2],
                   f"vx_{d}": v[:, 0], f"vy_{d}": v[:, 1], f"vz_{d}": v[:, 2]})
    for pr in SEP_PAIRS:
        a, b = pr[:2], pr[2:]
        tr[f"sep_{pr}"] = closest_approach(pos[a], pos[b], tr[f"alive_{a}"], tr[f"alive_{b}"])
    tr.update(cov=cov, fault_det=fault_det, orphans=orphans, orphan_age=orphan_age, blackout=blackout,
              pkt_loss=np.full(n, loss), link_age_max=link_age, since_blk_end=since_end)
    for i, s in enumerate(SCOUT_IDS):
        tr[f"declared_failed_{s}"] = declared[:, i]
        tr[f"truly_failed_{s}"] = truly[:, i]
    return {c: np.asarray(tr[c], dtype=float) for c in trace_columns()}
