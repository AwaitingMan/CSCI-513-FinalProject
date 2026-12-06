"""Regression tests for the two coordination defects found by real-simulator falsification (runs/falsify_real):

1. separation: the velocity-level CBF let a live scout come within 0.68 m of a failed scout flying home
   uncontrolled at about 8 m/s (the airframe's 0.6 s velocity lag and 4 m/s^2 limit break the barrier's
   single-integrator assumption). Fixed by the braking-distance barrier (cbf.py, mode "braking").
2. no_false_failure: a blackout shorter than the heartbeat timeout never started the post-outage grace, so a
   live scout whose first post-blackout messages were lost was declared failed. Fixed in heartbeat.py (grace
   after any quiet gap longer than others_window_s).

The plant below copies the velocity response of swarm/sim/kinematics.py (Fleet.step: horizontal speed clip,
first-order lag TAU_V = 0.6 s, acceleration clip a_max = 4 m/s^2, semi-implicit Euler at 0.05 s) with the
controller at 0.1 s (engine.py), without wind.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from swarm.coordination import CoordParams, HeartbeatMonitor, cbf_filter

TAU, A_MAX, V_MAX, PHYS_DT, SUB = 0.6, 4.0, 8.0, 0.05, 2
D_MIN, R_SAFE = 2.0, 5.0


def _plant_step(p, v, u):
    """One control tick (2 physics steps) of the simulator's velocity response."""
    for _ in range(SUB):
        ud = np.array(u, float)
        hs = np.linalg.norm(ud[:2])
        if hs > V_MAX:
            ud[:2] *= V_MAX / hs
        ud[2] = float(np.clip(ud[2], -4.0, 4.0))
        a = (ud - v) / TAU
        an = np.linalg.norm(a)
        if an > A_MAX:
            a *= A_MAX / an
        v = v + a * PHYS_DT
        p = p + v * PHYS_DT
    return p, v


def _filter(mode, v_des, nb, v_self):
    if mode == "velocity":
        return cbf_filter(np.zeros(3), v_des, nb, r_safe=R_SAFE, v_max=V_MAX, vz_max=3.0)
    return cbf_filter(np.zeros(3), v_des, nb, r_safe=R_SAFE, v_max=V_MAX, vz_max=3.0, v_self=v_self)


def _encounter(mode, ang_deg, turn, t_hit=6.0, t_end=20.0):
    """Ego flies a lane at 8 m/s (optionally turning back 1 s before the would-be collision, as at a lane
    end); an uncontrolled intruder flies a straight line at 8 m/s through the ego's predicted position."""
    p, v = np.array([0.0, 0.0, 40.0]), np.array([8.0, 0.0, 0.0])
    goal = np.array([400.0, 0.0, 40.0])
    th = math.radians(ang_deg)
    vj = 8.0 * np.array([-math.cos(th), -math.sin(th), 0.0])
    pj = p + v * t_hit - vj * t_hit
    dmin, methods = 1e9, set()
    for k in range(int(round(t_end / (PHYS_DT * SUB)))):
        if turn and k * PHYS_DT * SUB > t_hit - 1.0:
            goal = np.array([-400.0, 0.0, 40.0])
        d = goal - p
        u, info = _filter(mode, d / np.linalg.norm(d) * 8.0, [(pj - p, vj)], v)
        methods.add(info["method"])
        p0, pj0 = p, pj
        p, v = _plant_step(p, v, u)
        pj = pj + vj * PHYS_DT * SUB
        dmin = min(dmin, float(np.linalg.norm(p - pj)), float(np.linalg.norm(p0 - pj0)))
    return dmin, methods


ANGLES = list(range(0, 180, 15))          # 0 = head-on; 180 would start both drones at the same point


@pytest.mark.parametrize("turn", [False, True])
def test_braking_cbf_keeps_separation_against_uncontrolled_intruder(turn):
    worst = min(_encounter("braking", a, turn)[0] for a in ANGLES)
    assert worst >= D_MIN, worst


def test_velocity_cbf_defect_reproduced_by_lagged_plant():
    """The original barrier (kept as mode "velocity") violates d_min in the same encounters: this is the
    defect, reproduced without the full simulator."""
    worst = min(_encounter("velocity", a, t)[0] for a in ANGLES for t in (False, True))
    assert worst < D_MIN, worst


# Logged with the CBF instrumented on the pre-fix code (re-simulation bit-identical to the logged robustness
# -1.3166): the live scout s1's desired velocity (path follower output, before the CBF) and the failed scout s0's
# velocity at 10 Hz from t = 214.6 s, in runs/falsify_real/separation/tpe_r0/cex/separation_i0058.json.
VDES = [(8.0, -0.24), (8.0, -0.25), (8.0, -0.26), (7.99, -0.29), (8.0, -0.27), (7.99, -0.3), (7.99, -0.29),
        (7.99, -0.28), (7.99, -0.29), (0.58, -2.0), (0.09, -2.4), (-0.6, -2.64), (-1.15, -2.8), (-2.69, -3.77),
        (-4.17, -3.98), (-5.39, -3.73), (-6.23, -3.43), (-7.33, -2.71), (-7.67, -2.24), (-7.86, -1.41),
        (-7.97, -0.59), (-7.99, -0.29), (-7.99, -0.13), (-7.99, 0.22), (-7.96, 0.72), (-7.9, 1.21), (-7.79, 1.8),
        (-7.72, 2.1), (-7.53, 2.7), (-7.39, 3.07), (-7.2, 3.48), (-7.03, 3.81), (-6.74, 4.3), (-6.61, 4.51),
        (-6.52, 4.64), (-6.23, 5.01), (-6.16, 5.1), (-6.15, 5.11), (-6.09, 5.19), (-6.15, 5.11)]
VJ = [(-3.85, -6.24), (-3.85, -6.36), (-3.87, -6.47), (-3.88, -6.56), (-3.9, -6.64), (-3.92, -6.71), (-3.94, -6.76),
      (-3.95, -6.8), (-3.97, -6.84), (-3.99, -6.87), (-4.03, -6.9), (-4.06, -6.93), (-4.08, -6.97), (-4.07, -7.0),
      (-4.07, -7.02), (-4.07, -7.06), (-4.07, -7.08), (-4.07, -7.09), (-4.08, -7.1), (-4.09, -7.09), (-4.1, -7.09),
      (-4.13, -7.09), (-4.14, -7.09), (-4.16, -7.07), (-4.17, -7.04), (-4.18, -7.03), (-4.2, -7.03), (-4.2, -7.01),
      (-4.21, -6.99), (-4.22, -6.97), (-4.23, -6.96), (-4.24, -6.96), (-4.23, -6.96), (-4.23, -6.94), (-4.22, -6.93),
      (-4.19, -6.91), (-4.16, -6.92), (-4.14, -6.92), (-4.12, -6.94), (-4.11, -6.95)]


def _replayed_geometry(mode, k0=9):
    """Logged state of the worst real-simulator counterexample at t = 214.6 + 0.1 k0 s, then the logged desired
    velocities and intruder velocities, open loop (no wind, so not bit-identical to the simulator). k0 = 9 is
    t = 215.5 s, the tick at which s1's lane turns back and the old filter switched to 'unconstrained'
    (16.8 m to 8.4 m, as in the falsification diagnosis): s1 at (6.32, -1.29, 0.08) m/s, the failed s0 at
    (+14.87, +11.81, -0.62) m, 19.0 m away, flying home uncontrolled at about 8 m/s."""
    assert k0 == 9
    p, v = np.array([0.0, 0.0, 40.0]), np.array([6.32, -1.29, 0.08])
    pj = p + np.array([14.87, 11.81, -0.62])
    dmin = 1e9
    for (vx, vy), (jx, jy) in zip(VDES[k0:], VJ[k0:]):
        vj = np.array([jx, jy, 0.0])
        u, _ = _filter(mode, np.array([vx, vy, 0.0]), [(pj - p, vj)], v)
        p, v = _plant_step(p, v, u)
        pj = pj + vj * PHYS_DT * SUB
        dmin = min(dmin, float(np.linalg.norm(p - pj)))
    return dmin


def test_replayed_counterexample_geometry_old_fails_new_holds():
    assert _replayed_geometry("velocity") < D_MIN
    assert _replayed_geometry("braking") >= D_MIN


def test_braking_cbf_feasible_on_barrier_boundary_and_within_accel_limit():
    """h = 0 (closing exactly at the braking-limited speed): a solution exists that the airframe can fly."""
    a_b = 2.5
    for d in (6.0, 8.0, 12.0, 17.0):                                   # closing speed 2.2-7.4 m/s
        c = math.sqrt(2 * a_b * (d - R_SAFE))
        v_self = np.array([c, 0.0, 0.0])                                 # flying straight at a hovering drone
        u, info = cbf_filter(np.zeros(3), np.array([8.0, 0.0, 0.0]), [(np.array([d, 0.0, 0.0]), np.zeros(3))],
                             r_safe=R_SAFE, v_self=v_self, a_brake=a_b)
        assert info["method"] != "evade", (d, info)
        kappa = (TAU / 0.1) * (1 - math.exp(-0.1 / TAU))
        a = (np.asarray(u) - v_self) / (TAU / kappa)
        assert np.linalg.norm(a) <= kappa * A_MAX + 1e-6
        assert a[0] <= -a_b + 1e-6                                       # decelerates at least at a_b


def test_braking_cbf_infeasible_case_evades_sideways_instead_of_braking_to_zero():
    """Nearly head-on at 16 m/s closing, 6 m apart: no command within the acceleration limit satisfies the barrier,
    so the drone accelerates at its limit sideways, out of the intruder's relative path, on the side it is
    already on (the original fallback commanded v = 0)."""
    v = np.array([8.0, 0.0, 0.0])
    u, info = cbf_filter(np.zeros(3), v, [(np.array([6.0, 0.5, 0.0]), np.array([-8.0, 0.0, 0.0]))],
                         r_safe=R_SAFE, v_self=v)
    assert info["method"] == "evade"
    kappa = (TAU / 0.1) * (1 - math.exp(-0.1 / TAU))
    a = (np.asarray(u) - v) / (TAU / kappa)
    assert a[1] == pytest.approx(-kappa * A_MAX, rel=1e-3)   # intruder at +y: full escape toward -y,
    assert a[0] <= 0.0                                        # perpendicular to the relative velocity; forward
    assert np.linalg.norm(np.asarray(u)[:2]) <= V_MAX         # speed is shed only to respect the speed limit


def _turnaround(off, d0, vy0, ego_v):
    """Failed scout in silent drift turning back home: it starts d0 m ahead (lateral offset off) flying away at
    vy0, then accelerates at 4.2 m/s^2 toward the ego up to 7.4 m/s (as logged in the post-fix counterexample
    runs/falsify_real_postfix_v1_partial/separation/tpe_r0/cex/separation_i0054.json: 1.7 -> -7.4 m/s in 2.2 s).
    The ego wants to fly toward it at 8 m/s. A constant-velocity neighbour model cannot anticipate this."""
    p, v = np.array([0.0, 0.0, 40.0]), np.array([0.0, ego_v, 0.0])
    pj, vj = np.array([off, d0, 39.4]), np.array([0.0, vy0, 0.0])
    dmin = 1e9
    for _ in range(60):
        u, _ = _filter("braking", np.array([0.0, 8.0, 0.0]), [(pj - p, vj.copy())], v)
        p, v = _plant_step(p, v, u)
        for _ in range(SUB):
            vj[1] = max(vj[1] - 4.2 * PHYS_DT, -7.4)
            pj = pj + vj * PHYS_DT
        dmin = min(dmin, float(np.linalg.norm(p - pj)))
    return dmin


TURN_GRID = [(off, d0, vy0, ev) for off in (0.0, 1.0, 2.0, 4.0) for d0 in (10.0, 20.0, 30.0)
             for vy0 in (0.0, 5.0) for ev in (0.0, 6.0)]


def test_evasive_fallback_against_turning_intruder(monkeypatch):
    import swarm.coordination.cbf as cbf_mod
    sideways = min(_turnaround(*g) for g in TURN_GRID)
    monkeypatch.setattr(cbf_mod, "_escape_dir", lambda n, dv, **k: n)       # fix v1: straight away from it
    radial = min(_turnaround(*g) for g in TURN_GRID)
    assert sideways >= D_MIN, sideways
    assert radial < D_MIN, radial


def test_braking_cbf_leaves_nominal_command_alone_when_safe():
    v = np.array([8.0, 0.0, 0.0])
    u, info = cbf_filter(np.zeros(3), v, [(np.array([0.0, 40.0, 0.0]), np.array([8.0, 0.0, 0.0]))],
                         r_safe=R_SAFE, v_self=v)
    assert info["method"] == "unconstrained" and np.allclose(u, v)
    u, info = cbf_filter(np.zeros(3), v, [(np.array([3.0, 0.0, 20.0]), np.zeros(3))], r_safe=R_SAFE, v_self=v)
    assert np.allclose(u, v)                                            # coordinator's altitude layer


def test_braking_cbf_cooperative_swap_keeps_separation_and_arrives():
    """Cooperative scouts (all filtered, lagged plant): no loss of separation and no deadlock."""
    for n in (2, 3):
        ang = np.arange(n) * 2 * np.pi / n + 0.1
        P = np.c_[40 * np.cos(ang), 40 * np.sin(ang), np.full(n, 40.0)]
        goals = -P.copy()
        goals[:, 2] = 40.0
        V = np.zeros_like(P)
        dmin = 1e9
        for _ in range(600):
            U = []
            for i in range(n):
                d = goals[i] - P[i]
                dist = np.linalg.norm(d)
                v_des = d / dist * min(V_MAX, math.sqrt(2 * 0.75 * A_MAX * dist)) if dist > 1e-6 else np.zeros(3)
                nb = [(P[j] - P[i], V[j]) for j in range(n) if j != i]
                U.append(_filter("braking", v_des, nb, V[i])[0])
            for i in range(n):
                P[i], V[i] = _plant_step(P[i], V[i], U[i])
            for i in range(n):
                for j in range(i + 1, n):
                    dmin = min(dmin, float(np.linalg.norm(P[i] - P[j])))
        assert dmin >= D_MIN, (n, dmin)
        assert np.all(np.linalg.norm(P - goals, axis=1) < 2.0), n


def test_controller_uses_braking_barrier_by_default():
    assert CoordParams().cbf_mode == "braking"


# ---------------------------------------------------------------------- heartbeat
def _run_hb(t_end, blackout, first_after, dead=None, t_dead=None, loss_rng=None, loss=0.0):
    """Scouts s0, s1, s2 send at 5 Hz (offset per scout). Nothing arrives inside the blackout [b0, b1); after it,
    scout s is heard again only from first_after[s]. dead: scout id that stops sending at t_dead.
    Returns {scout: first declaration time}."""
    hb = HeartbeatMonitor(["s0", "s1", "s2"], timeout_s=3.0, others_window_s=1.0)
    declared = {}
    for k in range(int(round(t_end * 10)) + 1):
        t = round(k * 0.1, 6)
        for i, s in enumerate(("s0", "s1", "s2")):
            if (k + i) % 2:                                             # 5 Hz, staggered
                continue
            if dead == s and t >= t_dead:
                continue
            if blackout and blackout[0] <= t < blackout[1]:
                continue
            if blackout and t >= blackout[1] and t < first_after.get(s, blackout[1]):
                continue
            if loss_rng is not None and loss_rng.random() < loss:
                continue
            hb.heard(s, t)
        failed, _ = hb.check(t)
        for s in failed:
            declared.setdefault(s, t)
    return declared


# the replayed counterexamples: (blackout, first post-blackout message per scout)
FALSE_FAILURE_CASES = [
    ((236.4, 239.0), {"s1": 239.0, "s2": 239.6}),     # full search space, replay: s2 declared at 239.5 s
    ((50.6, 52.4), {"s1": 52.6, "s2": 52.6, "s0": 53.6}),   # silent-drift-off run, 0.9 s mean delay
    ((231.9, 234.6), {"s0": 234.6, "s1": 234.9}),
]


@pytest.mark.parametrize("blackout,first_after", FALSE_FAILURE_CASES)
def test_short_blackout_with_lost_first_messages_declares_nobody(blackout, first_after):
    declared = _run_hb(blackout[1] + 10.0, blackout, first_after)
    assert declared == {}, declared


def test_real_failure_without_blackout_detected_within_timeout():
    declared = _run_hb(80.0, None, {}, dead="s1", t_dead=50.0)
    assert list(declared) == ["s1"]
    assert 52.9 < declared["s1"] <= 53.2                       # last message 49.9 s (staggered) + 3 s


def test_real_failure_with_packet_loss_detected_within_timeout():
    for seed in range(5):
        declared = _run_hb(80.0, None, {}, dead="s1", t_dead=50.0, loss_rng=np.random.default_rng(seed), loss=0.3)
        assert list(declared) == ["s1"], (seed, declared)
        assert declared["s1"] <= 53.2, (seed, declared)


def test_failure_just_before_short_blackout_detected_after_grace():
    """Documented bound: a scout that dies just before (or during) a quiet gap is declared at most one timeout
    after the gap ends (it cannot be told apart from a live scout whose messages are late)."""
    declared = _run_hb(80.0, (50.5, 52.5), {}, dead="s1", t_dead=50.0)
    assert list(declared) == ["s1"]
    assert 52.5 + 3.0 - 0.1 <= declared["s1"] <= 52.5 + 3.0 + 0.3


def test_failure_after_short_blackout_detection_unchanged():
    declared = _run_hb(80.0, (40.0, 42.0), {}, dead="s1", t_dead=50.0)
    assert 52.9 < declared["s1"] <= 53.2
