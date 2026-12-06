"""Toy 4-drone model for the falsification spike (NOT the project simulator).

Three scouts transit across a 150 m square to their sectors while the coordinator holds station
at the centre. All drones run the same reactive separation controller using neighbours' positions
received over a delayed channel. At t_fail scout s2 loses comms (keeps flying, drifts with wind)
and the others keep avoiding its last broadcast position; after a 3 s heartbeat timeout the
coordinator reassigns s2's goal to s1.

Search parameters (7-D):  v0, v1, v2 [m/s], tau [s] comms delay, wind_x, wind_y [m/s], t_fail [s]
Output: 10 Hz trace with pairwise distances sep_ij [m] (pairs over s0,s1,s2,c).
"""
import numpy as np

DT, T_END = 0.1, 60.0
R_AVOID, K_AVOID, V_MAX = 12.0, 10.0, 10.0
HB_TIMEOUT = 3.0
DRIFT = 0.3
BOUNDS = {
    "v0": (3.0, 8.0), "v1": (3.0, 8.0), "v2": (3.0, 8.0),
    "tau": (0.0, 1.0), "wind_x": (-1.5, 1.5), "wind_y": (-1.5, 1.5), "t_fail": (5.0, 40.0),
}
START = np.array([[0.0, 0.0], [150.0, 0.0], [75.0, -20.0], [75.0, 75.0]])
GOAL = np.array([[150.0, 150.0], [0.0, 150.0], [75.0, 180.0], [75.0, 75.0]])
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def simulate(v0, v1, v2, tau, wind_x, wind_y, t_fail):
    n = int(round(T_END / DT)) + 1
    t = np.arange(n) * DT
    lag = int(round(tau / DT))
    speed = np.array([v0, v1, v2, 0.0])
    wind = np.array([wind_x, wind_y])
    goal = GOAL.copy()
    P = np.zeros((n, 4, 2)); P[0] = START
    bcast = np.zeros((n, 4, 2)); bcast[0] = START      # last position each drone broadcast
    for k in range(n - 1):
        tk = t[k]
        failed = tk >= t_fail
        if tk >= t_fail + HB_TIMEOUT:
            goal[1] = GOAL[2]                            # coordinator reassigns s2's sector to s1
        seen = bcast[max(k - lag, 0)]                    # delayed neighbour information
        p = P[k]
        v = np.zeros((4, 2))
        for i in range(4):
            if i == 2 and failed:
                v[i] = DRIFT * wind                      # lost link: position hold degrades, drifts
                continue
            e = goal[i] - p[i]; d = np.linalg.norm(e)
            v[i] = speed[i] * e / d if d > 0.5 else np.zeros(2)
            for j in range(4):
                if j == i:
                    continue
                r = p[i] - seen[j]; dist = np.linalg.norm(r)
                if 1e-6 < dist < R_AVOID:
                    v[i] += K_AVOID * (R_AVOID - dist) / R_AVOID * r / dist
            sp = np.linalg.norm(v[i])
            if sp > V_MAX:
                v[i] *= V_MAX / sp
            v[i] += 0.5 * wind                          # imperfect wind rejection
        P[k + 1] = p + DT * v
        bcast[k + 1] = P[k + 1]
        if failed:
            bcast[k + 1, 2] = bcast[k, 2]                # s2 stops broadcasting
    sep = {f"sep_{i}{j}": np.linalg.norm(P[:, i] - P[:, j], axis=1) for i, j in PAIRS}
    return t, P, sep
