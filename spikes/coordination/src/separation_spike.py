"""Minimum-separation spike: no avoidance vs ORCA (pyrvo, PyPI) vs CBF safety filter (own code, scipy QP).

Planar single-integrator agents (drones at the SAME altitude: the hard case; altitude layering
would make this trivially safe). Metric = STL robustness of G(min_ij ||p_i - p_j|| >= D_MIN),
i.e. rho = min_t min_ij d_ij(t) - D_MIN.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyrvo
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parents[1] / "out"
D_MIN = 5.0       # m, required separation (STL spec)
R_SAFE = 6.0      # m, safety radius used by the avoidance layer (margin 1 m over spec)
VMAX = 5.0        # m/s
DT = 0.1          # s
T_END = 60.0


def nominal_vel(p, goals):
    d = goals - p
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(n > 1e-6, d / np.maximum(n, 1e-6) * np.minimum(VMAX, n / DT), 0.0)


def cbf_filter(p_seen, v_des, gamma=1.0):
    """min ||v - v_des||^2 s.t. for all i<j: 2(p_i-p_j).(v_i-v_j) >= -gamma*(|p_i-p_j|^2 - R_SAFE^2),
    |v_i|_inf <= VMAX.  Solved with SLSQP (fine for <= ~10 agents)."""
    n = len(p_seen)
    A, b = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dp = p_seen[i] - p_seen[j]
            h = dp @ dp - R_SAFE ** 2
            row = np.zeros(2 * n)
            row[2 * i:2 * i + 2] = 2 * dp
            row[2 * j:2 * j + 2] = -2 * dp
            A.append(row); b.append(-gamma * h)
    if not A:
        return v_des
    A, b = np.array(A), np.array(b)
    x0 = v_des.ravel()
    res = minimize(lambda x: ((x - x0) ** 2).sum(), x0, jac=lambda x: 2 * (x - x0),
                   constraints=[{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}],
                   bounds=[(-VMAX, VMAX)] * (2 * n), method="SLSQP", options={"maxiter": 100, "ftol": 1e-9})
    if not res.success:
        return np.zeros_like(v_des)  # fail-safe: hover
    return res.x.reshape(n, 2)


def run(starts, goals, method, delay_s=0.0, noise=0.0, rng=None):
    n = len(starts)
    p = starts.astype(float).copy()
    hist = [p.copy()]
    lag = int(round(delay_s / DT))
    if method == "orca":
        sim = pyrvo.RVOSimulator()
        sim.set_time_step(DT)
        # neighborDist, maxNeighbors, timeHorizon, timeHorizonObst, radius, maxSpeed
        sim.set_agent_defaults(40.0, 10, 3.0, 3.0, R_SAFE / 2, VMAX)
        for s in p:
            sim.add_agent((float(s[0]), float(s[1])))
    steps = int(T_END / DT)
    for k in range(steps):
        seen = hist[max(0, len(hist) - 1 - lag)].copy()          # stale neighbour info
        if noise and rng is not None:
            seen = seen + rng.normal(0, noise, seen.shape)
        seen_self = seen.copy(); seen_self[:] = seen
        vd = nominal_vel(p, goals)
        if method == "none":
            v = vd
        elif method == "cbf":
            # own position is known exactly, others are stale/noisy
            v = np.zeros_like(vd)
            for i in range(n):
                s = seen.copy(); s[i] = p[i]
                v[i] = cbf_filter(s, vd)[i]
        elif method == "orca":
            for i in range(n):
                sim.set_agent_position(i, (float(seen[i][0]), float(seen[i][1])) if lag or noise else (float(p[i][0]), float(p[i][1])))
                sim.set_agent_pref_velocity(i, (float(vd[i][0]), float(vd[i][1])))
            # ORCA computes all agents' new velocities from the (possibly stale) positions
            sim.do_step()
            v = np.array([sim.get_agent_velocity(i).to_tuple() for i in range(n)])
        p = p + v * DT
        hist.append(p.copy())
        if np.all(np.linalg.norm(p - goals, axis=1) < 0.5):
            break
    H = np.array(hist)
    dmin = min(np.linalg.norm(H[:, i] - H[:, j], axis=1).min() for i in range(n) for j in range(i + 1, n))
    arrived = bool(np.all(np.linalg.norm(H[-1] - goals, axis=1) < 1.0))
    return H, dmin - D_MIN, arrived, len(H) * DT


def antipodal(n, r=40.0):
    ang = np.arange(n) * 2 * np.pi / n + 0.1
    s = np.c_[r * np.cos(ang), r * np.sin(ang)]
    return s, -s


def main():
    out = {"D_MIN": D_MIN, "R_SAFE": R_SAFE, "VMAX": VMAX, "DT": DT, "pyrvo_version": "0.4.3"}
    # 1) worst case: 4 drones swap antipodal positions through the centre
    s, g = antipodal(4)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, m in zip(axes, ("none", "orca", "cbf")):
        t0 = time.perf_counter()
        H, rho, arr, T = run(s, g, m)
        out[f"antipodal4_{m}"] = {"robustness_m": round(float(rho), 3), "arrived": arr, "mission_s": round(T, 1),
                                  "wall_s": round(time.perf_counter() - t0, 2)}
        for i in range(4):
            ax.plot(H[:, i, 0], H[:, i, 1], lw=1)
            ax.plot(*H[0, i], "o", ms=4)
        ax.set_title(f"{m}: rho = min d - {D_MIN} m = {rho:.2f} m", fontsize=9)
        ax.set_aspect("equal")
    fig.suptitle("4 drones swap antipodal positions at one altitude")
    fig.tight_layout(); fig.savefig(OUT / "separation_antipodal.png", dpi=120); plt.close(fig)

    # 2) Monte Carlo: random crossings, with stale neighbour info and position noise
    rng = np.random.default_rng(0)
    cases = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 0.5)]
    mc = {}
    for m in ("none", "orca", "cbf"):
        for delay, noise in cases:
            rhos, arrs = [], []
            r2 = np.random.default_rng(1)
            for trial in range(60):
                n = 4
                while True:
                    st = rng.uniform(-50, 50, (n, 2)); go = rng.uniform(-50, 50, (n, 2))
                    ok = all(np.linalg.norm(st[i] - st[j]) > 2 * R_SAFE and np.linalg.norm(go[i] - go[j]) > 2 * R_SAFE
                             for i in range(n) for j in range(i + 1, n))
                    if ok:
                        break
                _, rho, arr, _ = run(st, go, m, delay_s=delay, noise=noise, rng=r2)
                rhos.append(rho); arrs.append(arr)
            rhos = np.array(rhos)
            mc[f"{m}_delay{delay}_noise{noise}"] = {"trials": len(rhos), "frac_rho>0": round(float((rhos > 0).mean()), 3),
                                                    "min_rho": round(float(rhos.min()), 3), "frac_arrived": round(float(np.mean(arrs)), 3)}
        rng = np.random.default_rng(0)  # same scenarios for each method
    out["monte_carlo_4agents_100x100m"] = mc
    (OUT / "separation_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
