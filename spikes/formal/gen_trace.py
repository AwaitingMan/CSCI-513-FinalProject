"""Synthetic 4-drone SAR trace generator (spike, numpy only).

Produces 10 Hz CSV traces with the signal schema proposed in docs/research/05-formal.md:
  t, {x,y,z}_{s0,s1,s2,c}, alive_*, sep_<i><j>, nfz_sd_<i>, cov, fault_det, orphans,
  since_det, blackout, link_age_max, since_blk_end
Scenarios:
  nominal_nearmiss : no fault, s1/s2 pass 2.6 m apart (d_min = 2.0 m -> should SATISFY, small margin)
  nominal_violation: same but 1.4 m apart, plus s0 grazes NFZ-0 by 0.5 m (should VIOLATE)
  fault            : s2 dies at t=120 s, heartbeat timeout 3 s, reassignment 5 s after detection
  comms            : coordinator blackout 200-215 s
"""
import sys, json
import numpy as np

DT = 0.1
SPEED = 5.0          # m/s cruise
ALT = 30.0           # m
MAP = 200.0          # m square
LANE = 10.0          # m lane spacing
CELL = 5.0           # m coverage grid
FOOT = 8.0           # m sensor footprint radius (ground)
HB_TIMEOUT = 3.0     # s
DRONES = ["s0", "s1", "s2", "c"]
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]

# K = 2 no-fly zones (polygons, CCW), placed between lanes
NFZ = [
    np.array([[47.0, 80.0], [53.0, 80.0], [53.0, 120.0], [47.0, 120.0]]),     # rectangle
    np.array([[147.0, 150.0], [153.0, 150.0], [150.0, 170.0]]),               # triangle
]


def signed_dist_poly(p, poly):
    """Euclidean signed distance from points p (N,2) to polygon boundary; >0 outside, <0 inside."""
    p = np.atleast_2d(p)
    a = poly
    b = np.roll(poly, -1, axis=0)
    d = np.full(len(p), np.inf)
    for (ax, ay), (bx, by) in zip(a, b):
        ab = np.array([bx - ax, by - ay])
        ap = p - np.array([ax, ay])
        tt = np.clip((ap @ ab) / (ab @ ab), 0, 1)
        proj = np.array([ax, ay]) + tt[:, None] * ab
        d = np.minimum(d, np.linalg.norm(p - proj, axis=1))
    # point in polygon (ray casting)
    inside = np.zeros(len(p), bool)
    for (ax, ay), (bx, by) in zip(a, b):
        cond = ((ay > p[:, 1]) != (by > p[:, 1]))
        xint = (bx - ax) * (p[:, 1] - ay) / (by - ay + 1e-300) + ax
        inside ^= cond & (p[:, 0] < xint)
    return np.where(inside, -d, d)


def lawnmower(x0, x1, start_up=True):
    xs = np.arange(x0 + LANE / 2, x1, LANE)
    wps = []
    up = start_up
    for x in xs:
        ys = (5.0, MAP - 5.0) if up else (MAP - 5.0, 5.0)
        wps += [(x, ys[0]), (x, ys[1])]
        up = not up
    return wps


def follow(wps, t_grid, start_pos, t_start=0.0, stop_at=None):
    """Constant-speed polyline follower. Returns (N,2) positions; hovers at last wp."""
    pts = np.vstack([start_pos] + list(wps))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.clip((t_grid - t_start) * SPEED, 0, cum[-1])
    if stop_at is not None:
        s = np.where(t_grid >= stop_at, np.clip((stop_at - t_start) * SPEED, 0, cum[-1]), s)
    x = np.interp(s, cum, pts[:, 0])
    y = np.interp(s, cum, pts[:, 1])
    return np.stack([x, y], 1), cum[-1]


def coverage_series(pos_list, alive_list, t):
    gx, gy = np.meshgrid(np.arange(CELL / 2, MAP, CELL), np.arange(CELL / 2, MAP, CELL))
    cells = np.stack([gx.ravel(), gy.ravel()], 1)
    reach = np.ones(len(cells), bool)
    for poly in NFZ:
        reach &= signed_dist_poly(cells, poly) > 0
    cells = cells[reach]
    seen = np.zeros(len(cells), bool)
    cov = np.zeros(len(t))
    for k in range(len(t)):
        for pos, alive in zip(pos_list, alive_list):
            if alive[k]:
                seen |= np.sum((cells - pos[k]) ** 2, 1) <= FOOT ** 2
        cov[k] = seen.mean()
    return cov, int(reach.sum())


def make(scenario, T=500.0):
    t = np.round(np.arange(0, T + 1e-9, DT), 3)
    n = len(t)
    strips = [(0, 70), (70, 140), (140, 200)]
    plans = [lawnmower(*strips[0]), lawnmower(*strips[1]), lawnmower(*strips[2])]
    starts = [np.array([90.0, 0.0]), np.array([100.0, 0.0]), np.array([110.0, 0.0])]
    alive = [np.ones(n, bool) for _ in range(3)]
    fault_det = np.zeros(n); orphans = np.zeros(n); since_det = np.full(n, -1.0)
    blackout = np.zeros(n); link_age = np.zeros(n); since_blk_end = np.full(n, -1.0)
    events = []

    if scenario == "fault":
        t_fail, t_det = 120.0, 120.0 + HB_TIMEOUT
        t_reassign = t_det + 5.0
        p2_pre, _ = follow(plans[2], t, starts[2], stop_at=t_fail)
        alive[2] = t < t_fail
        # remaining lanes of s2 after failure, split between s0 and s1 (appended to their plans)
        done_len = (t_fail) * SPEED
        pts = np.vstack([starts[2]] + plans[2]); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.cumsum(seg)
        remaining = [tuple(p) for p, c in zip(plans[2], cum) if c > done_len]
        half = len(remaining) // 2 // 2 * 2
        plans[0] = plans[0] + remaining[half:]
        plans[1] = plans[1] + remaining[:half]
        pos = [follow(plans[0], t, starts[0])[0], follow(plans[1], t, starts[1])[0], p2_pre]
        fault_det[t >= t_det] = 1
        orphans[(t >= t_det) & (t < t_reassign)] = len(remaining) // 2
        since_det = np.where(t >= t_det, t - t_det, -1.0)
        events += [("scout_fail", "s2", t_fail), ("hb_timeout", "s2", t_det), ("reassigned", "s2", t_reassign)]
    else:
        pos = [follow(plans[i], t, starts[i])[0] for i in range(3)]

    if scenario.startswith("nominal"):
        # inject a near-miss between s1 and s2 around t=150 s by bending s2 toward s1
        gap = 2.6 if scenario == "nominal_nearmiss" else 1.4
        k = np.argmin(np.abs(t - 150.0))
        w = np.exp(-0.5 * ((t - 150.0) / 2.0) ** 2)[:, None]
        target = pos[1][k] + np.array([gap, 0.0])
        pos[2] = pos[2] * (1 - w) + (target + (pos[1] - pos[1][k])) * w
        if scenario == "nominal_violation":
            # s0 drifts 2.5 m east around t=? while on lane x=45 next to NFZ-0 (x in [47,53])
            on_lane = (np.abs(pos[0][:, 0] - 45.0) < 1e-6) & (pos[0][:, 1] > 90) & (pos[0][:, 1] < 110)
            idx = np.where(on_lane)[0]
            if len(idx):
                mid = idx[len(idx) // 2]
                bump = 2.5 * np.exp(-0.5 * ((np.arange(n) - mid) / 15.0) ** 2)
                pos[0] = pos[0] + np.stack([bump, np.zeros(n)], 1)
    if scenario == "comms":
        blackout[(t >= 200) & (t < 215)] = 1
        events += [("blackout_start", "c", 200.0), ("blackout_end", "c", 215.0)]
    # link age: heartbeats at 1 Hz; during blackout nothing received; after blackout,
    # resync takes 1.5 s (first heartbeat after link restored)
    last_rx = 0.0
    for k_, tk in enumerate(t):
        if blackout[k_] == 0 and (tk - np.floor(tk)) < 1e-6 and not (215 <= tk < 216.5 and scenario == "comms"):
            last_rx = tk
        link_age[k_] = tk - last_rx
    if scenario == "comms":
        since_blk_end = np.where(t >= 215, t - 215, -1.0)

    # coordinator: orbit radius 20 m around map centre (same altitude: worst case for separation)
    th = 2 * np.pi * t / 120.0
    pc = np.stack([100 + 20 * np.cos(th), 100 + 20 * np.sin(th)], 1)
    P = pos + [pc]
    Z = [ALT + 0.2 * np.sin(0.3 * t + i) for i in range(4)]
    cov, nreach = coverage_series(pos, alive, t)

    cols = {"t": t}
    for i, d in enumerate(DRONES):
        cols[f"x_{d}"], cols[f"y_{d}"], cols[f"z_{d}"] = P[i][:, 0], P[i][:, 1], Z[i]
        cols[f"alive_{d}"] = (alive[i] if i < 3 else np.ones(n, bool)).astype(float)
    for i, j in PAIRS:
        a, b = np.c_[P[i], Z[i]], np.c_[P[j], Z[j]]
        sep = np.linalg.norm(a - b, axis=1)
        # a dead (landed/crashed) drone is excluded from separation: report +inf-like large value
        both = cols[f"alive_{DRONES[i]}"] * cols[f"alive_{DRONES[j]}"]
        cols[f"sep_{i}{j}"] = np.where(both > 0, sep, 1e3)
    for i, d in enumerate(DRONES):
        sd = np.min([signed_dist_poly(P[i], poly) for poly in NFZ], axis=0)
        cols[f"nfz_sd_{d}"] = sd
    orphan_age = np.where(orphans > 0, since_det, 0.0)   # s that orphaned tasks have waited since hb timeout
    cols.update(cov=cov, fault_det=fault_det, orphans=orphans, since_det=since_det, orphan_age=orphan_age,
                blackout=blackout, link_age_max=link_age, since_blk_end=since_blk_end)
    meta = {"scenario": scenario, "dt": DT, "T_max": 300.0, "d_min": 2.0, "n_reachable_cells": nreach,
            "nfz": [p.tolist() for p in NFZ], "events": events}
    return cols, meta


if __name__ == "__main__":
    out = sys.argv[1]
    for sc in ["nominal_nearmiss", "nominal_violation", "fault", "comms"]:
        cols, meta = make(sc)
        names = list(cols)
        arr = np.column_stack([cols[k] for k in names])
        np.savetxt(f"{out}/trace_{sc}.csv", arr, delimiter=",", header=",".join(names), comments="", fmt="%.4f")
        json.dump(meta, open(f"{out}/trace_{sc}.meta.json", "w"), indent=1)
        print(sc, "rows", len(arr), "min_sep", round(min(cols[f'sep_{i}{j}'].min() for i, j in PAIRS), 3),
              "min_nfz_sd", round(min(cols[f'nfz_sd_{d}'].min() for d in DRONES), 3),
              "cov_end", round(cols['cov'][-1], 4),
              "t_cov95", (cols['t'][np.argmax(cols['cov'] >= 0.95)] if (cols['cov'] >= 0.95).any() else None))
