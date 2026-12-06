"""Synthetic traces with the exact trace_columns() schema, for testing monitors before the simulator exists.

Not simulation results. Motion is scripted: three scouts fly vertical lawnmower strips at 40 m on a 200 x 200 m
map, the coordinator orbits the centre at 60 m, and one rectangular no-fly zone sits between two of s0's lanes
(2 m clearance). Coverage is an analytic ramp. Knobs inject one defect at a time (near miss, NFZ incursion, late
coverage, slow detection, slow reassignment, slow comms recovery, false failure declaration).

    .venv/bin/python -m swarm.formal.synth runs/synth            # writes every catalogue scenario
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from swarm.formal import trace_io
from swarm.interfaces import (DRONE_IDS, SCOUT_IDS, SEP_PAIRS, TRACE_DT_S, FaultConfig, ScenarioConfig,
                              trace_columns)

MAP_M = 200.0
SPEED = 5.0
LANE = 10.0
SCOUT_ALT, COORD_ALT = 40.0, 60.0
STRIPS = ((0.0, 70.0), (70.0, 140.0), (140.0, 200.0))
NFZ = np.array([[37.0, 80.0], [43.0, 80.0], [43.0, 120.0], [37.0, 120.0]])   # CCW, between s0 lanes 35 and 45
T_MAX_SYNTH = 150.0
NOT_AIRBORNE = 1000.0


# ----------------------------------------------------------------- geometry helpers (shared with toy_sim)

def closest_approach(pi: np.ndarray, pj: np.ndarray, alive_i: np.ndarray, alive_j: np.ndarray) -> np.ndarray:
    """sep[k] = min distance over [t_k, t_{k+1}] with both drones moving linearly; NOT_AIRBORNE if either is down.

    The last sample uses the point distance. pi, pj: (N, 3).
    """
    r0 = pi[:-1] - pj[:-1]
    dr = (pi[1:] - pj[1:]) - r0
    dd = np.einsum("ij,ij->i", dr, dr)
    s = np.where(dd > 0, np.clip(-np.einsum("ij,ij->i", r0, dr) / np.where(dd > 0, dd, 1.0), 0.0, 1.0), 0.0)
    seg = np.linalg.norm(r0 + s[:, None] * dr, axis=1)
    sep = np.append(seg, np.linalg.norm(pi[-1] - pj[-1]))
    up = (alive_i >= 0.5) & (alive_j >= 0.5)
    up_seg = up.copy()
    up_seg[:-1] = up[:-1] & up[1:]
    return np.where(up_seg, sep, NOT_AIRBORNE)


def signed_dist_poly(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Euclidean signed distance from points (N,2) to a polygon boundary; > 0 outside, < 0 inside."""
    p = np.atleast_2d(p)
    d = np.full(len(p), np.inf)
    inside = np.zeros(len(p), bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab = b - a
        tt = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(p - (a + tt[:, None] * ab), axis=1))
        cond = (a[1] > p[:, 1]) != (b[1] > p[:, 1])
        xint = (b[0] - a[0]) * (p[:, 1] - a[1]) / (b[1] - a[1] + 1e-300) + a[0]
        inside ^= cond & (p[:, 0] < xint)
    return np.where(inside, -d, d)


def follow(wps: np.ndarray, t: np.ndarray, speed: float = SPEED) -> np.ndarray:
    seg = np.linalg.norm(np.diff(wps, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.clip(t * speed, 0.0, cum[-1])
    return np.stack([np.interp(s, cum, wps[:, 0]), np.interp(s, cum, wps[:, 1])], 1)


def lawnmower(x0: float, x1: float) -> np.ndarray:
    wps, up = [], True
    for x in np.arange(x0 + LANE / 2, x1, LANE):
        ys = (5.0, MAP_M - 5.0) if up else (MAP_M - 5.0, 5.0)
        wps += [(x, ys[0]), (x, ys[1])]
        up = not up
    return np.array(wps)


def raised_cosine(t: np.ndarray, center: float, hold: float, ramp: float) -> np.ndarray:
    """0 -> 1 over `ramp` s, 1 for +-hold around center, back to 0."""
    a = np.abs(t - center) - hold
    w = np.where(a <= 0, 1.0, np.where(a >= ramp, 0.0, 0.5 * (1 + np.cos(np.pi * a / ramp))))
    return w


# ----------------------------------------------------------------- scenario knobs

@dataclass(frozen=True)
class Knobs:
    t_end: float = 240.0
    fault_level: str = "none"
    t_max: float = T_MAX_SYNTH
    # separation: s2 detours toward s1 and passes `sep_pass_m` from it at t_enc
    sep_pass_m: float | None = 2.6
    t_enc: float = 50.0
    # NFZ: s0's lane next to the zone shifts toward it by this much (2.0 = touching)
    nfz_shift_m: float = 0.0
    # coverage ramp: cov = cov_final * min(1, t / t_full)
    cov_final: float = 0.99
    t_full: float = 120.0
    # scout kill (lands and leaves the airspace, decision 2)
    kill_scout: str | None = None
    t_fail: float = 60.0
    detect_delay_s: float = 3.0
    reassign_delay_s: float = 5.0
    # comms blackout
    blackout_start: float | None = None
    blackout_len: float = 0.0
    recover_delay_s: float = 0.5       # link age back to nominal this long after the blackout ends
    pkt_loss: float = 0.0
    # false failure declaration of a healthy scout
    false_declare: str | None = None
    t_false: float = 95.0


def make_trace(k: Knobs) -> dict[str, np.ndarray]:
    t = np.round(np.arange(0.0, k.t_end + 1e-9, TRACE_DT_S), 6)
    n = len(t)
    xy = [follow(lawnmower(*STRIPS[i]), t) for i in range(3)]

    # NFZ incursion: shift s0's x=35 lane toward the zone while it is beside it
    if k.nfz_shift_m:
        on_lane = np.abs(xy[0][:, 0] - 35.0) < 1e-6
        wy = np.clip((xy[0][:, 1] - 60.0) / 20.0, 0, 1) * np.clip((140.0 - xy[0][:, 1]) / 20.0, 0, 1)
        xy[0][:, 0] = xy[0][:, 0] + np.where(on_lane, k.nfz_shift_m * wy, 0.0)

    # separation encounter: s2 detours to a point sep_pass_m east of s1's position at t_enc
    if k.sep_pass_m is not None:
        i_enc = int(round(k.t_enc / TRACE_DT_S))
        target = xy[1][i_enc] + np.array([k.sep_pass_m, 0.0])
        w = raised_cosine(t, k.t_enc, hold=0.0, ramp=8.0)[:, None]
        # during the detour s2 shadows s1's along-lane motion so the closest approach is at t_enc
        shadow = target + (xy[1] - xy[1][i_enc]) * np.array([0.0, 1.0])
        xy[2] = (1 - w) * xy[2] + w * shadow

    coord = np.stack([100 + 30 * np.cos(2 * np.pi * t / 60.0), 100 + 30 * np.sin(2 * np.pi * t / 60.0)], 1)
    P = {d: np.column_stack([p, np.full(n, SCOUT_ALT)]) for d, p in zip(SCOUT_IDS, xy)}
    P["c"] = np.column_stack([coord, np.full(n, COORD_ALT)])
    alive = {d: np.ones(n) for d in DRONE_IDS}
    truly = {s: np.zeros(n) for s in SCOUT_IDS}
    declared = {s: np.zeros(n) for s in SCOUT_IDS}
    orphans = np.zeros(n)
    orphan_age = np.zeros(n)

    if k.kill_scout:
        dead = t >= k.t_fail
        alive[k.kill_scout][dead] = 0.0
        truly[k.kill_scout][dead] = 1.0
        # landed: hold xy, descend at 2 m/s (not airborne, so it no longer counts for separation)
        i0 = int(np.argmax(dead))
        P[k.kill_scout][dead, :2] = P[k.kill_scout][i0, :2]
        P[k.kill_scout][dead, 2] = np.maximum(0.0, SCOUT_ALT - 2.0 * (t[dead] - k.t_fail))
        t_det = k.t_fail + k.detect_delay_s
        declared[k.kill_scout][t >= t_det - 1e-9] = 1.0
        pending = (t >= t_det - 1e-9) & (t < t_det + k.reassign_delay_s - 1e-9)
        orphans[pending] = 1.0
        orphan_age[pending] = t[pending] - t_det
    if k.false_declare:
        declared[k.false_declare][t >= k.t_false - 1e-9] = 1.0

    fault_det = np.zeros(n)
    any_decl = np.max(np.stack(list(declared.values())), axis=0)
    if any_decl.max() > 0:
        fault_det[np.argmax(any_decl >= 0.5):] = 1.0

    blackout = np.zeros(n)
    since_blk_end = np.full(n, -1.0)
    link_age = np.mod(t, 0.2)                      # 5 Hz heartbeats, nominal age 0..0.2 s
    if k.blackout_start is not None and k.blackout_len > 0:
        b0, b1 = k.blackout_start, k.blackout_start + k.blackout_len
        blackout[(t >= b0 - 1e-9) & (t < b1 - 1e-9)] = 1.0
        stale = (t >= b0 - 1e-9) & (t < b1 + k.recover_delay_s - 1e-9)
        link_age = np.where(stale, t - b0 + 0.2, link_age)
        since_blk_end = np.where(t >= b1 - 1e-9, t - b1, -1.0)

    cov = k.cov_final * np.minimum(1.0, t / k.t_full)

    tr = {"t": t}
    for d in DRONE_IDS:
        v = np.gradient(P[d], TRACE_DT_S, axis=0)
        tr.update({f"x_{d}": P[d][:, 0], f"y_{d}": P[d][:, 1], f"z_{d}": P[d][:, 2],
                   f"vx_{d}": v[:, 0], f"vy_{d}": v[:, 1], f"vz_{d}": v[:, 2], f"alive_{d}": alive[d],
                   f"nfz_sd_{d}": signed_dist_poly(P[d][:, :2], NFZ)})
    ids = {p: (p[:2], p[2:]) for p in SEP_PAIRS}
    for p, (a, b) in ids.items():
        tr[f"sep_{p}"] = closest_approach(P[a], P[b], alive[a], alive[b])
    tr.update(cov=cov, fault_det=fault_det, orphans=orphans, orphan_age=orphan_age, blackout=blackout,
              pkt_loss=np.full(n, k.pkt_loss), link_age_max=link_age, since_blk_end=since_blk_end)
    for s in SCOUT_IDS:
        tr[f"declared_failed_{s}"] = declared[s]
        tr[f"truly_failed_{s}"] = truly[s]
    return {c: np.asarray(tr[c], dtype=float) for c in trace_columns()}


def scenario_config(k: Knobs, seed: int = 0) -> ScenarioConfig:
    faults = FaultConfig(level=k.fault_level, kill_scout=k.kill_scout,
                         kill_time_s=k.t_fail if k.kill_scout else None,
                         blackout_start_s=k.blackout_start, blackout_len_s=k.blackout_len)
    return ScenarioConfig(seed=seed, t_max_s=k.t_max, faults=faults, frames=False)


def write_scenario(k: Knobs, out_dir: str | Path, name: str = "synthetic", seed: int = 0) -> Path:
    """Simulator-style run directory: trace.csv, meta.json, events.jsonl."""
    out_dir = Path(out_dir)
    tr = make_trace(k)
    p = trace_io.write_trace(tr, out_dir / "trace.csv")
    meta = {"source": "swarm.formal.synth (synthetic, NOT a simulation result)", "scenario": name,
            "knobs": k.__dict__, "config": trace_io.scenario_dict(scenario_config(k, seed)),
            "nfz_polygons": [NFZ.tolist()]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    ev = []
    if k.kill_scout:
        ev += [{"t": k.t_fail, "type": "scout_fail", "actor": k.kill_scout, "details": {}},
               {"t": k.t_fail + k.detect_delay_s, "type": "hb_timeout", "actor": "c", "details": {"scout": k.kill_scout}},
               {"t": k.t_fail + k.detect_delay_s + k.reassign_delay_s, "type": "reassigned", "actor": "c", "details": {}}]
    if k.blackout_start is not None and k.blackout_len > 0:
        ev += [{"t": k.blackout_start, "type": "blackout_start", "actor": "c", "details": {}},
               {"t": k.blackout_start + k.blackout_len, "type": "blackout_end", "actor": "c", "details": {}}]
    (out_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in sorted(ev, key=lambda e: e["t"])))
    return p


# ----------------------------------------------------------------- catalogue: one satisfying + one violating per spec

BASE = Knobs()
FAULT = replace(BASE, fault_level="high", kill_scout="s2", t_fail=60.0, blackout_start=150.0, blackout_len=30.0,
                recover_delay_s=0.5, pkt_loss=0.3, t_full=150.0)
COMMS = replace(BASE, fault_level="low", blackout_start=80.0, blackout_len=10.0, recover_delay_s=0.5, pkt_loss=0.1)

CATALOGUE: dict[str, tuple[Knobs, dict[str, str]]] = {
    # name: (knobs, expected status per spec; specs not listed are not asserted)
    "nominal": (BASE, {"separation": "pass", "nfz": "pass", "coverage_tmax": "pass", "reassign": "vacuous",
                       "reassign_event": "vacuous", "detection": "vacuous", "comms_recovery": "vacuous",
                       "no_false_failure": "vacuous"}),
    "separation_violation": (replace(BASE, sep_pass_m=1.4), {"separation": "fail", "nfz": "pass"}),
    "nfz_violation": (replace(BASE, nfz_shift_m=2.5), {"nfz": "fail", "separation": "pass"}),
    "coverage_tmax_violation": (replace(BASE, t_full=200.0), {"coverage_tmax": "fail"}),
    "fault_ok": (FAULT, {"separation": "pass", "nfz": "pass", "coverage_fault": "pass", "reassign": "pass",
                         "reassign_event": "pass", "detection": "pass", "comms_recovery": "pass",
                         "no_false_failure": "pass"}),
    "reassign_violation": (replace(FAULT, reassign_delay_s=14.0), {"reassign": "fail", "reassign_event": "fail"}),
    "detection_violation": (replace(FAULT, detect_delay_s=6.0), {"detection": "fail", "reassign": "pass"}),
    "coverage_fault_violation": (replace(FAULT, t_full=260.0), {"coverage_fault": "fail"}),
    "comms_ok": (COMMS, {"comms_recovery": "pass", "no_false_failure": "vacuous", "coverage_fault": "pass"}),
    "comms_violation": (replace(COMMS, recover_delay_s=8.0), {"comms_recovery": "fail"}),
    "false_failure_violation": (replace(COMMS, false_declare="s1", t_false=85.0),
                                {"no_false_failure": "fail", "detection": "vacuous"}),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output directory; one sub-directory per scenario")
    ap.add_argument("--only", nargs="*", help="scenario names (default: all)")
    a = ap.parse_args(argv)
    for name, (k, _) in CATALOGUE.items():
        if a.only and name not in a.only:
            continue
        p = write_scenario(k, Path(a.out) / name, name)
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
