"""Control-barrier-function (CBF) separation filter for velocity commands, decentralised.

Each drone filters its own desired velocity against locally sensed neighbours (position, velocity), NOT
against state sent over the lossy coordinator link (docs/research/04-coordination.md section 5; the spike
showed the CBF fails with 1 s stale state). Formulation as in the Robotarium single-integrator barrier
certificate (robotarium_python_simulator, rps/utilities/barrier_certificates.py, MIT; own code here):

    min ||v - v_des||^2   s.t.  for every neighbour j:  2 (p_i - p_j) . (v - v_j) >= -gamma (||p_i - p_j||^2 - r_safe^2)
                                ||v_xy||_inf <= v_max, |v_z| <= vz_max

Each agent takes full responsibility (assumes the neighbour keeps its sensed velocity), which is more
conservative than the half/half split. 3-D distances are used, so the coordinator's altitude layer
(60 m vs 40 m) makes its constraints inactive (altitude layering). A deterministic right-hand bias breaks
the symmetric head-on deadlock. Solved exactly by active-set enumeration (<= 3 neighbours); SLSQP fallback;
if infeasible, brake (v = 0).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import minimize


def _feasible(v, A, b, vmax, vzmax, tol=1e-7):
    if len(A) and np.any(A @ v < b - tol):
        return False
    return abs(v[0]) <= vmax + tol and abs(v[1]) <= vmax + tol and abs(v[2]) <= vzmax + tol


def cbf_filter(p_i, v_des, neighbours, r_safe: float, gamma: float = 1.0, v_max: float = 8.0,
               vz_max: float = 3.0, activate_m: float = 30.0, bias_gain: float = 0.3):
    """Return (v_safe, info). neighbours: iterable of (p_j, v_j) 3-vectors (locally sensed)."""
    p_i = np.asarray(p_i, float)
    v_des = np.asarray(v_des, float).copy()
    near = []
    for p_j, v_j in neighbours:
        p_j = np.asarray(p_j, float)
        if np.linalg.norm(p_i - p_j) <= activate_m:
            near.append((p_j, np.asarray(v_j, float)))
    if not near:
        return v_des, {"active": False, "method": "none"}
    # right-hand bias: neighbour ahead and nearly head-on -> add a component to the right
    sp = np.linalg.norm(v_des[:2])
    if sp > 1e-6 and bias_gain > 0:
        u = v_des[:2] / sp
        right = np.array([u[1], -u[0]])
        for p_j, _ in near:
            rel = p_j[:2] - p_i[:2]
            dist = np.linalg.norm(rel)
            if dist > 1e-6 and abs(p_j[2] - p_i[2]) < r_safe and rel @ u / dist > 0.7 and dist < 0.5 * activate_m:
                v_des[:2] += bias_gain * sp * right
    A, b = [], []
    for p_j, v_j in near:
        dp = p_i - p_j
        h = dp @ dp - r_safe ** 2
        A.append(2 * dp)
        b.append(2 * dp @ v_j - gamma * h)
    A, b = np.array(A), np.array(b)
    if _feasible(v_des, A, b, v_max, vz_max):
        return v_des, {"active": True, "method": "unconstrained", "n": len(near)}
    best = None
    m = len(A)
    for k in range(1, min(m, 3) + 1):
        for S in combinations(range(m), k):
            As, bs = A[list(S)], b[list(S)]
            G = As @ As.T
            try:
                lam = np.linalg.solve(G, bs - As @ v_des)
            except np.linalg.LinAlgError:
                continue
            if np.any(lam < -1e-9):
                continue
            v = v_des + As.T @ lam
            if _feasible(v, A, b, v_max, vz_max):
                c = float(((v - v_des) ** 2).sum())
                if best is None or c < best[0]:
                    best = (c, v)
    if best is not None:
        return best[1], {"active": True, "method": "active_set", "n": len(near)}
    bounds = [(-v_max, v_max), (-v_max, v_max), (-vz_max, vz_max)]
    res = minimize(lambda x: ((x - v_des) ** 2).sum(), np.zeros(3), jac=lambda x: 2 * (x - v_des),
                   constraints=[{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}],
                   bounds=bounds, method="SLSQP", options={"maxiter": 100, "ftol": 1e-10})
    if res.success and _feasible(res.x, A, b, v_max, vz_max, tol=1e-5):
        return res.x, {"active": True, "method": "slsqp", "n": len(near)}
    return np.zeros(3), {"active": True, "method": "brake", "n": len(near)}
