"""Control-barrier-function (CBF) separation filter for velocity commands, decentralised.

Each drone filters its own desired velocity against locally sensed neighbours (position, velocity), NOT
against state sent over the lossy coordinator link (docs/research/04-coordination.md section 5; the spike
showed the CBF fails with 1 s stale state). Each agent takes full responsibility (assumes the neighbour keeps
its sensed velocity), which is more conservative than the half/half split and is the right assumption for a
non-cooperative neighbour (a failed scout). 3-D distances are used, so the coordinator's altitude layer
(60 m vs 40 m) makes its constraints inactive (altitude layering). A deterministic right-hand bias breaks the
symmetric head-on deadlock. Two barriers are implemented:

1. "velocity" (v_self=None; the original filter, kept for reference and the old unit tests). Robotarium
   single-integrator barrier certificate (robotarium_python_simulator, rps/utilities/barrier_certificates.py,
   MIT; own code here):

       min ||v - v_des||^2  s.t.  2 (p_i - p_j) . (v - v_j) >= -gamma (||p_i - p_j||^2 - r_safe^2),  box on v

   Forward invariant only if the drone's velocity EQUALS the command. The simulated airframe tracks the
   command with a 0.6 s first-order lag and a 4 m/s^2 acceleration limit (swarm/sim/kinematics.py), so at
   high closing speed the filter approves commands the drone cannot reach in time. Real-simulator
   falsification found this (runs/falsify_real, separation, min separation 0.68 m against a failed scout
   flying home uncontrolled at about 8 m/s; the filter said "unconstrained" from 16.8 m to 8.4 m because the
   COMMANDED velocity looked safe while the ACTUAL velocity was still closing, then braked to v = 0 in the
   intruder's path).

2. "braking" (v_self given; used by the controller since the safety fix, Dec 6). Braking-distance barrier for
   a double integrator with bounded acceleration (Wang, Ames, Egerstedt, "Safety barrier certificates for
   collisions-free multirobot systems", IEEE T-RO 33(3), 2017), ego-only responsibility:

       h_j = sqrt(2 a_b (||dp|| - r_safe)) + n . dv,     dp = p_i - p_j, n = dp / ||dp||, dv = v_i - v_j

   h_j >= 0 means: braking the closing speed with a_b alone stops before r_safe. Constraint dh_j/dt >= -k h_j:

       n . a_i >= -k h_j - (||dv||^2 - (n . dv)^2) / ||dp|| - a_b (n . dv) / sqrt(2 a_b (||dp|| - r_safe))

   (neighbour acceleration taken as 0). The acceleration a_i is mapped to a velocity command through the
   airframe model: with the command u held for one control tick dt, the first-order lag gives a mean
   acceleration kappa (u - v_i) / tau, kappa = (tau / dt)(1 - exp(-dt / tau)), so u = v_i + (tau / kappa) a_i
   and each barrier row is linear in u (same QP as before). The airframe's acceleration limit is enforced:
   if the QP optimum needs ||a|| > kappa a_max, the command is moved along the segment toward the
   minimum-acceleration command that satisfies every barrier row (convex, so the rows still hold) until
   ||a|| <= kappa a_max. If that is impossible, the drone accelerates at its limit SIDEWAYS out of the most
   critical neighbour's relative path (component of the separation perpendicular to the relative velocity;
   evasive fallback instead of braking to zero). A first version accelerated straight away from the
   neighbour; re-running the falsifier on it (runs/falsify_real_postfix_v1_partial, separation, 1/6 campaigns,
   min separation 1.64 m) found a failed scout that turned back toward a live one (accelerating at about
   4 m/s^2 up to 7.4 m/s): running away along the intruder's own path cannot outpace a faster intruder, and the
   constant-velocity neighbour model did not see the turn coming. The fallback is a heuristic, not part of
   the guarantee below.

   Guarantee (under this model, not in general): for ONE neighbour that keeps a constant velocity, with
   a_b <= kappa a_max - (disturbance acceleration), the constraint is always feasible (accelerating away at
   a_b satisfies it on h = 0) and h stays >= 0, so the separation stays >= r_safe. Assumptions: velocity
   estimate exact (the simulator's est_vel is the true velocity), sensed neighbour state exact and current,
   a_b = 2.5 m/s^2 leaves kappa a_max - a_b = 1.2 m/s^2 for the wind gusts (stationary std 0.47 m/s^2 in the
   simulator, so about 2.5 sigma), neighbour acceleration 0 (holds for a drone flying a straight line; a
   manoeuvring neighbour breaks it, e.g. a failed scout turning back home; then only the evasive fallback
   acts). With several neighbours joint feasibility is not guaranteed (evasive fallback). Inactive rows are removed only beyond the sensing range, so no braking distance is cut off.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.optimize import minimize


def _feasible(v, A, b, vmax, vzmax, tol=1e-7):
    if len(A) and np.any(A @ v < b - tol):
        return False
    return abs(v[0]) <= vmax + tol and abs(v[1]) <= vmax + tol and abs(v[2]) <= vzmax + tol


def _right_hand_bias(p_i, v_des, near, r_safe, activate_m, bias_gain):
    """Neighbour ahead and nearly head-on -> add a component to the right of v_des (in place)."""
    sp = np.linalg.norm(v_des[:2])
    if sp > 1e-6 and bias_gain > 0:
        u = v_des[:2] / sp
        right = np.array([u[1], -u[0]])
        for p_j, _ in near:
            rel = p_j[:2] - p_i[:2]
            dist = np.linalg.norm(rel)
            if dist > 1e-6 and abs(p_j[2] - p_i[2]) < r_safe and rel @ u / dist > 0.7 and dist < 0.5 * activate_m:
                v_des[:2] += bias_gain * sp * right


def _qp(target, A, b, feasible, lin_bounds=None, bounds=None):
    """min ||v - target||^2 s.t. A v >= b and the drone's speed limits. Exact active-set enumeration over the
    barrier rows (<= 3 neighbours), SLSQP fallback. Returns (v, method) or (None, None) if infeasible."""
    best = None
    m = len(A)
    for k in range(1, min(m, 3) + 1):
        for S in combinations(range(m), k):
            As, bs = A[list(S)], b[list(S)]
            G = As @ As.T
            try:
                lam = np.linalg.solve(G, bs - As @ target)
            except np.linalg.LinAlgError:
                continue
            if np.any(lam < -1e-9):
                continue
            v = target + As.T @ lam
            if feasible(v):
                c = float(((v - target) ** 2).sum())
                if best is None or c < best[0]:
                    best = (c, v)
    if best is not None:
        return best[1], "active_set"
    cons = [{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}]
    if lin_bounds is not None:
        Gb, gb = lin_bounds                                  # Gb x <= gb
        cons.append({"type": "ineq", "fun": lambda x: gb - Gb @ x, "jac": lambda x: -Gb})
    res = minimize(lambda x: ((x - target) ** 2).sum(), np.zeros(3), jac=lambda x: 2 * (x - target),
                   constraints=cons, bounds=bounds, method="SLSQP", options={"maxiter": 100, "ftol": 1e-10})
    if res.success and feasible(res.x, 1e-5):
        return res.x, "slsqp"
    return None, None


def cbf_filter(p_i, v_des, neighbours, r_safe: float, gamma: float = 1.0, v_max: float = 8.0,
               vz_max: float = 3.0, activate_m: float = 30.0, bias_gain: float = 0.3, v_self=None,
               a_brake: float = 2.5, a_max: float = 4.0, tau_v: float = 0.6, dt: float = 0.1,
               brake_gamma: float = 1.0, brake_activate_m: float = 50.0):
    """Return (v_safe, info). neighbours: iterable of (p_j, v_j) 3-vectors (locally sensed).
    v_self None -> velocity-level barrier (original); v_self = own velocity -> braking-distance barrier."""
    if v_self is not None:
        return _cbf_braking(p_i, v_des, neighbours, r_safe, v_max, vz_max, activate_m, bias_gain,
                            np.asarray(v_self, float), a_brake, a_max, tau_v, dt, brake_gamma, brake_activate_m)
    p_i = np.asarray(p_i, float)
    v_des = np.asarray(v_des, float).copy()
    near = []
    for p_j, v_j in neighbours:
        p_j = np.asarray(p_j, float)
        if np.linalg.norm(p_i - p_j) <= activate_m:
            near.append((p_j, np.asarray(v_j, float)))
    if not near:
        return v_des, {"active": False, "method": "none"}
    _right_hand_bias(p_i, v_des, near, r_safe, activate_m, bias_gain)
    A, b = [], []
    for p_j, v_j in near:
        dp = p_i - p_j
        h = dp @ dp - r_safe ** 2
        A.append(2 * dp)
        b.append(2 * dp @ v_j - gamma * h)
    A, b = np.array(A), np.array(b)
    if _feasible(v_des, A, b, v_max, vz_max):
        return v_des, {"active": True, "method": "unconstrained", "n": len(near)}
    feas = lambda v, tol=1e-7: _feasible(v, A, b, v_max, vz_max, tol)
    v, method = _qp(v_des, A, b, feas, bounds=[(-v_max, v_max), (-v_max, v_max), (-vz_max, vz_max)])
    if v is not None:
        return v, {"active": True, "method": method, "n": len(near)}
    return np.zeros(3), {"active": True, "method": "brake", "n": len(near)}


# horizontal speed limit as an inscribed octagon (|u_xy| <= v_max exactly as the simulator clips it)
_OCT = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]],
                float)
_OCT[4:] /= math.sqrt(2.0)
_OCT_FACE = math.cos(math.pi / 8)


def _cbf_braking(p_i, v_des, neighbours, r_safe, v_max, vz_max, activate_m, bias_gain, v, a_b, a_max, tau, dt,
                 k_gamma, act_m):
    p_i = np.asarray(p_i, float)
    v_des = np.asarray(v_des, float).copy()
    near = []
    for p_j, v_j in neighbours:
        p_j = np.asarray(p_j, float)
        if np.linalg.norm(p_i - p_j) <= act_m:
            near.append((p_j, np.asarray(v_j, float)))
    if not near:
        return v_des, {"active": False, "method": "none"}
    _right_hand_bias(p_i, v_des, near, r_safe, activate_m, bias_gain)
    kappa = (tau / dt) * (1.0 - math.exp(-dt / tau))       # mean of the lag response over one held command
    tau_eff = tau / kappa
    a_cap = kappa * a_max
    N, r, H, DV = [], [], [], []
    for p_j, v_j in near:
        dp = p_i - p_j
        d = float(np.linalg.norm(dp))
        if d < 1e-6:
            continue
        n = dp / d
        dv = v - v_j
        c = float(n @ dv)                                   # < 0: closing
        root = math.sqrt(2.0 * a_b * max(d - r_safe, 0.0))
        h = root + c
        tang = max(float(dv @ dv) - c * c, 0.0) / d
        drift = a_b * c / max(root, 1e-3)
        N.append(n)
        r.append(-k_gamma * h - tang - drift)               # required n . a_i
        H.append(h)
        DV.append(dv)
    if not N:
        return v_des, {"active": False, "method": "none"}
    N, r = np.array(N), np.array(r)
    Gb = np.vstack([_OCT, [[0, 0, 1.0], [0, 0, -1.0]]])
    gb = np.r_[np.full(8, _OCT_FACE * v_max), vz_max, vz_max]

    def feas(u, tol=1e-7):
        return bool(np.all(N @ ((u - v) / tau_eff) >= r - tol) and np.all(Gb @ u <= gb + tol))

    info = {"active": True, "n": len(N), "h_min": round(float(min(H)), 3)}
    # nominal command: check the acceleration the airframe will actually produce (speed clip, accel limit)
    u_n = v_des.copy()
    hs = np.linalg.norm(u_n[:2])
    if hs > v_max:
        u_n[:2] *= v_max / hs
    u_n[2] = float(np.clip(u_n[2], -vz_max, vz_max))
    a_n = (u_n - v) / tau
    an = float(np.linalg.norm(a_n))
    if an > a_max:
        a_n *= a_max / an
    if np.all(N @ (kappa * a_n) >= r - 1e-7):
        return v_des, {**info, "method": "unconstrained"}
    A = N
    b = N @ v + tau_eff * r                                 # rows in u: n . u >= n . v + tau_eff * rhs
    bounds = [(-v_max, v_max), (-v_max, v_max), (-vz_max, vz_max)]
    u_s, method = _qp(v_des, A, b, feas, lin_bounds=(Gb, gb), bounds=bounds)
    if u_s is not None:
        a_s = (u_s - v) / tau_eff
        if float(np.linalg.norm(a_s)) <= a_cap + 1e-9:
            return u_s, {**info, "method": method}
        u_c, _ = _qp(v, A, b, feas, lin_bounds=(Gb, gb), bounds=bounds)   # least-acceleration safe command
        if u_c is not None:
            a_c = (u_c - v) / tau_eff
            if float(np.linalg.norm(a_c)) <= a_cap + 1e-9:
                w = a_s - a_c
                ww, cw, cc = float(w @ w), float(a_c @ w), float(a_c @ a_c)
                s = 0.0 if ww < 1e-12 else max(0.0, (-cw + math.sqrt(max(cw * cw - ww * (cc - a_cap ** 2), 0.0))) / ww)
                return v + tau_eff * (a_c + min(s, 1.0) * w), {**info, "method": method + "+accel_limit"}
    # infeasible under the acceleration limit: full acceleration sideways out of the most critical neighbour's
    # relative path (evasive fallback; see _escape_dir)
    k = int(np.argmin(H))
    e = _escape_dir(N[k], DV[k])
    u = v + tau_eff * a_cap * e
    R = _OCT_FACE * v_max
    if np.linalg.norm(u[:2]) > R:                           # speed limit: keep the escape component, shed the rest
        eh = e[:2] / max(np.linalg.norm(e[:2]), 1e-9)
        q = np.array([-eh[1], eh[0]])
        al, be = float(u[:2] @ eh), float(u[:2] @ q)
        al = float(np.clip(al, -R, R))
        u[:2] = al * eh + np.sign(be) * math.sqrt(max(R * R - al * al, 0.0)) * q
    u[2] = float(np.clip(u[2], -vz_max, vz_max))
    return u, {**info, "method": "evade"}


def _escape_dir(n, dv, min_rel_speed=0.5, min_perp=1e-3):
    """Unit direction that moves the drone out of the neighbour's relative path: the component of n (unit vector
    neighbour -> self) perpendicular to the relative velocity dv = v_i - v_j, i.e. the side the drone is already
    on, the direction that grows the closest-approach distance fastest. Accelerating along n itself (straight
    away) only slows the closing when the intruder is the faster one, which is the failure seen in the post-fix
    falsification (a failed scout turning back toward a live one at 7.4 m/s). Exactly dead-on (|perp| <
    min_perp): horizontal, to the right of dv (deterministic, same convention as the right-hand bias).
    Negligible relative speed: straight away (n)."""
    w = float(np.linalg.norm(dv))
    if w < min_rel_speed:
        return n
    wh = dv / w
    m = n - (n @ wh) * wh
    nm = float(np.linalg.norm(m))
    if nm >= min_perp:
        return m / nm
    right = np.array([wh[1], -wh[0], 0.0])
    nr = float(np.linalg.norm(right))
    return right / nr if nr > 1e-6 else n
