"""Synthetic 4-drone SAR trace generator (spike only, NOT the real simulator).

Writes trace.json with a schema close to what the real sim could log:
  meta, victims (ground truth), nfz, times, drones[id] -> x,y,z,alive per tick,
  coverage_frac per tick, coverage_grid snapshots (first-visit time per cell),
  tags (t, drone, x, y, conf, victim_id or null), robustness[spec] per tick, events.
Deterministic for a given seed.
"""
import json, sys
import numpy as np

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = sys.argv[2] if len(sys.argv) > 2 else "trace.json"
rng = np.random.default_rng(seed)

W = H = 200.0          # map metres
CELL = 5.0
NX, NY = int(W / CELL), int(H / CELL)
DT = 1.0
T_END = 360.0
times = np.arange(0, T_END + DT, DT)
SPEED = 3.0            # m/s
FOOT = 10.0            # camera footprint half-width (m)
FAIL_ID, FAIL_T = "scout2", 100.0
BLACKOUT = (200.0, 230.0)
NFZ = {"x0": 120, "y0": 20, "x1": 150, "y1": 50}

victims = [{"id": i, "x": float(x), "y": float(y)} for i, (x, y) in
           enumerate(rng.uniform(10, 190, size=(10, 2)))]


def lawnmower(x0, x1, y0, y1, spacing=2 * FOOT):
    pts, y, flip = [], y0 + FOOT, False
    while y <= y1:
        a, b = (x0 + FOOT, x1 - FOOT)
        pts += [(b, y), (a, y)] if flip else [(a, y), (b, y)]
        y += spacing
        flip = not flip
    return pts


def in_nfz(x, y, m=0.0):
    return NFZ["x0"] - m <= x <= NFZ["x1"] + m and NFZ["y0"] - m <= y <= NFZ["y1"] + m


def follow(start, wps, speed, n):
    """Positions along waypoint list at constant speed, skipping NFZ waypoints."""
    wps = [w for w in wps if not in_nfz(*w, m=FOOT)]
    pos = np.array(start, float)
    out, k = [], 0
    for _ in range(n):
        step = speed * DT
        while k < len(wps) and step > 0:
            d = np.array(wps[k]) - pos
            dist = np.linalg.norm(d)
            if dist <= step:
                pos, step, k = np.array(wps[k], float), step - dist, k + 1
            else:
                pos, step = pos + d / dist * step, 0
        out.append(pos.copy())
    return np.array(out)


n = len(times)
base = (100.0, 5.0)
sectors = {"scout0": (0, 70), "scout1": (65, 135), "scout2": (130, 200)}
drones = {}
for i, (sid, (a, b)) in enumerate(sectors.items()):
    path = follow((85.0 + 15 * i, 5.0), [((a + b) / 2, 15)] + lawnmower(a, b, 0, H), SPEED, n)
    drones[sid] = path
# scout2 fails at FAIL_T; its remaining sector (upper part) is reassigned to scout0/1 halves
k_fail = int(FAIL_T / DT)
fail_pos = drones["scout2"][k_fail].copy()
drones["scout2"][k_fail:] = fail_pos  # crashed, frozen
rest_y = fail_pos[1]
for sid, (xa, xb) in (("scout0", (130, 165)), ("scout1", (165, 200))):
    k_re = k_fail + 8  # reassigned 8 s after heartbeat timeout
    p = drones[sid]
    # continue own sector until it would finish, then go to reassigned area: simple splice
    own_done = np.argmax(np.all(np.isclose(p[1:], p[:-1]), axis=1)) or n - 1
    k0 = max(k_re, own_done)
    extra = follow(p[k0], lawnmower(xa, xb, rest_y - FOOT, H), SPEED, n - k0)
    p[k0:] = extra
drones["coord"] = np.column_stack([100 + 30 * np.cos(times / 40), 100 + 30 * np.sin(times / 40)])
alive = {d: np.ones(n, bool) for d in drones}
alive["scout2"][k_fail:] = False
for d in drones:  # pose noise
    drones[d] = drones[d] + rng.normal(0, 0.3, drones[d].shape)
z = {d: np.full(n, 30.0) for d in drones}
z["coord"][:] = 45.0
z["scout2"][k_fail:] = np.maximum(0, 30 - 6 * (times[k_fail:] - FAIL_T))

# coverage: first visit time per reachable cell (scouts only)
first = np.full((NY, NX), np.nan)
cx = (np.arange(NX) + 0.5) * CELL
cy = (np.arange(NY) + 0.5) * CELL
CX, CY = np.meshgrid(cx, cy)
reach = ~((CX >= NFZ["x0"]) & (CX <= NFZ["x1"]) & (CY >= NFZ["y0"]) & (CY <= NFZ["y1"]))
cov = np.zeros(n)
tags = []
seen = set()
for k, t in enumerate(times):
    for sid in ("scout0", "scout1", "scout2"):
        if not alive[sid][k]:
            continue
        x, y = drones[sid][k]
        m = (np.abs(CX - x) <= FOOT) & (np.abs(CY - y) <= FOOT) & np.isnan(first)
        first[m] = t
        for v in victims:
            if (v["id"], sid) in seen:
                continue
            if abs(v["x"] - x) <= FOOT and abs(v["y"] - y) <= FOOT and rng.random() < 0.5:
                seen.add((v["id"], sid))
                tags.append({"t": float(t), "drone": sid, "victim_id": v["id"],
                             "x": float(v["x"] + rng.normal(0, 1.5)),
                             "y": float(v["y"] + rng.normal(0, 1.5)),
                             "conf": float(np.clip(rng.normal(0.75, 0.15), 0, 1))})
    cov[k] = np.sum(~np.isnan(first) & reach) / reach.sum()
# 2 false positives
for _ in range(2):
    k = int(rng.integers(20, n - 20))
    sid = "scout0"
    x, y = drones[sid][k]
    tags.append({"t": float(times[k]), "drone": sid, "victim_id": None,
                 "x": float(x + rng.normal(0, 4)), "y": float(y + rng.normal(0, 4)),
                 "conf": float(rng.uniform(0.3, 0.5))})
tags.sort(key=lambda d: d["t"])

# robustness signals (illustrative, not a real STL monitor)
ids = list(drones)
P = np.stack([drones[d] for d in ids])  # (4, n, 2)
mind = np.full(n, np.inf)
for i in range(4):
    for j in range(i + 1, 4):
        dd = np.sqrt(np.sum((P[i] - P[j]) ** 2, axis=1) + (z[ids[i]] - z[ids[j]]) ** 2)  # 3D
        mind = np.minimum(mind, dd)
rob_sep = mind - 5.0


def sd_box(x, y):
    dx = np.maximum(NFZ["x0"] - x, x - NFZ["x1"])
    dy = np.maximum(NFZ["y0"] - y, y - NFZ["y1"])
    return np.where((dx < 0) & (dy < 0), np.maximum(dx, dy), np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)))


rob_nfz = np.min(np.stack([sd_box(P[i, :, 0], P[i, :, 1]) for i in range(4)]), axis=0)
rob_cov = cov - 0.95 * np.clip(times / T_END, 0, 1)  # running "coverage on schedule" margin
rob_fault = np.where(times < FAIL_T, 10.0, np.where(times < FAIL_T + 10, (FAIL_T + 10) - times, 2.0))

events = [
    {"t": FAIL_T, "type": "scout_failure", "drone": FAIL_ID, "msg": "scout2 motor failure injected"},
    {"t": FAIL_T + 3, "type": "heartbeat_timeout", "drone": FAIL_ID, "msg": "coordinator: heartbeat timeout"},
    {"t": FAIL_T + 8, "type": "reassign", "drone": "coord", "msg": "sector C split to scout0/scout1"},
    {"t": BLACKOUT[0], "type": "comms_blackout_start", "drone": "coord", "msg": "comms blackout begins"},
    {"t": BLACKOUT[1], "type": "comms_blackout_end", "drone": "coord", "msg": "comms restored"},
]

trace = {
    "meta": {"seed": seed, "map_w": W, "map_h": H, "cell": CELL, "dt": DT, "t_end": T_END,
             "generator": "spike gen_trace.py (synthetic)"},
    "nfz": [NFZ],
    "victims": victims,
    "times": times.tolist(),
    "drones": {d: {"role": "coordinator" if d == "coord" else "scout",
                   "x": np.round(drones[d][:, 0], 2).tolist(),
                   "y": np.round(drones[d][:, 1], 2).tolist(),
                   "z": np.round(z[d], 2).tolist(),
                   "alive": alive[d].tolist()} for d in drones},
    "coverage_frac": np.round(cov, 4).tolist(),
    "coverage_first_visit": [[None if np.isnan(v) else float(v) for v in row] for row in first],
    "reachable": reach.tolist(),
    "tags": tags,
    "robustness": {"min_separation": np.round(rob_sep, 3).tolist(),
                   "nfz_compliance": np.round(rob_nfz, 3).tolist(),
                   "coverage_by_deadline": np.round(rob_cov, 4).tolist(),
                   "fault_recovery": np.round(rob_fault, 3).tolist()},
    "events": events,
}
with open(out, "w") as f:
    json.dump(trace, f)
print(f"wrote {out}: {n} ticks, {len(tags)} tags, final coverage {cov[-1]:.3f}, "
      f"min sep rob {rob_sep.min():.2f}, nfz rob {rob_nfz.min():.2f}")
