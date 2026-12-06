"""End-to-end coordination harness: a tiny point-mass simulator (NOT swarm/sim) that runs a full mission
with 3 scouts + 1 coordinator, synthetic noisy tags, a lossy delayed channel, one scout killed mid-mission
and a 10 s coordinator blackout.

Map and coverage use the simulator's definitions (PLAN section 5): the public map comes from
swarm.sim.scenario.generate_public (10 m cells, NFZ polygons, obstacles, launch pads; no ground truth), the
denominator is swarm.sim.scenario.reachable_cells (via GridMap.reach), and a cell counts as covered when its
centre falls inside the true ground footprint (swarm.sim.camera.footprint) of a 1 Hz frame from a live
airborne scout, with the same point-in-quad rule as swarm/sim/engine.py. Victims and decoys are drawn by the
harness itself (swarm.sim.truth is never imported).

Every number this produces is a HARNESS number (simplified dynamics, synthetic detector model), not a
final result. Final numbers come from the real simulator and held-out seeds.

Synthetic detector / geotag model: placeholders copied from spikes/geotag/fusion_sim.py (P_D 0.87 at 40 m,
0.93 at 25 m; decoys P_D 0.35; clutter 0.05 per frame; Beta score models) and the consumer-GNSS profile
(2.12 m per axis, Gauss-Markov tau 60 s; interfaces.NoiseProfile). Tag confidences are calibrated by a
logistic fit on harness TUNING seeds (0-2); the reported mission uses held-out harness seed 100.

Run the full mission and write artifacts:
    .venv/bin/python -m swarm.tests.test_coord_mission --out swarm/coordination/harness_out
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from swarm.coordination import (CoordinatorController, CoordParams, GridMap, ScoutController, footprint_half_short_m,
                                nfz_signed_distance, score_victims)
from swarm.interfaces import COORD_ID, SCOUT_IDS, CameraSpec, ScenarioConfig, Tag, to_json
from swarm.sim.camera import footprint as sim_footprint
from swarm.sim.scenario import generate_public

F_PX = (1280 / 2) / math.tan(math.radians(62.4 / 2))     # 1057 px (CameraSpec)
SIGMA_GPS = 2.5 / 1.1774                                # NoiseProfile.gnss_sigma_xy_m
TAU_GPS = 60.0
SIGMA_REST = 1.0                                        # m per frame at 40 m (ASSUMED, attitude + pixel)
P_DECOY, CLUTTER_RATE = 0.35, 0.05                      # fusion_sim placeholders
SCORE_TP, SCORE_DECOY, SCORE_CLUTTER = (6, 2), (3, 3), (2, 5)
TAU_V = 0.6                                             # velocity time constant, as swarm/sim/kinematics.py
MAX_LOOK_S = 10.0                                       # harness stage A: longest look before a tag is emitted
TUNING_SEEDS = (0, 1, 2)
EVAL_SEED = 100


def p_detect(h):
    return float(np.clip(0.95 - 0.004 * (h - 20.0), 0.5, 0.95))


# ====================================================================== configuration
@dataclass
class HarnessConfig:
    seed: int = EVAL_SEED
    map_size: str = "medium"                  # simulator public map (480 x 720 m)
    n_victims: int = 12
    n_decoys: int = 6
    loss: float = 0.10
    delay_mean_s: float = 0.05
    jitter_s: float = 0.02
    range_m: float = 1500.0
    kill: Optional[tuple] = ("s1", 150.0)
    blackout: Optional[tuple] = (250.0, 10.0)
    suppress: Optional[tuple] = None          # (scout, t0, t1): only this scout's link down (rejoin test)
    t_end: float = 1800.0                   # medium map with one scout lost needs ~1100-1400 s (tuning seeds)
    dt: float = 0.1
    sense_noise_m: float = 0.3
    use_cbf: bool = True
    calib: Optional[dict] = None
    stop_when_done: bool = True


# ====================================================================== world
def make_world(hc: HarnessConfig, rng):
    """Public map from the simulator's generator (same seed), plus harness-drawn victims and decoys."""
    pub = generate_public(ScenarioConfig(seed=hc.seed, map_size=hc.map_size))
    grid = GridMap.from_public(pub)
    cells = np.argwhere(grid.reach)
    cm = grid.cell_m

    def sample(n, others, sep):
        pts = []
        while len(pts) < n:
            r, c = cells[rng.integers(len(cells))]
            p = np.array([(c + rng.uniform(0.05, 0.95)) * cm, (r + rng.uniform(0.05, 0.95)) * cm])
            if all(np.linalg.norm(p - q) > sep[0] for q in pts) and all(np.linalg.norm(p - q) > sep[1] for q in others):
                pts.append(p)
        return np.array(pts)

    victims = sample(hc.n_victims, [], (3.0, 0.0))
    decoys = sample(hc.n_decoys, list(victims), (10.0, 10.0))
    pads = {d: tuple(float(v) for v in xyz) for d, xyz in pub.launch.items()}
    return grid, victims, decoys, pads


def mark_footprint(observed: np.ndarray, fp: np.ndarray, cell: float) -> None:
    """Cells whose centre lies inside the footprint quad fp (4 x 2): same rule as swarm/sim/engine.py."""
    ny, nx = observed.shape
    c0, r0 = np.floor(fp.min(0) / cell - 0.5).astype(int)
    c1, r1 = np.ceil(fp.max(0) / cell - 0.5).astype(int)
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, nx - 1), min(r1, ny - 1)
    if c1 < c0 or r1 < r0:
        return
    cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
    X = np.c_[(cc.ravel() + 0.5) * cell, (rr.ravel() + 0.5) * cell]
    e = np.roll(fp, -1, axis=0) - fp
    cr = e[None, :, 0] * (X[:, None, 1] - fp[None, :, 1]) - e[None, :, 1] * (X[:, None, 0] - fp[None, :, 0])
    inside = np.all(cr >= 0, axis=1) | np.all(cr <= 0, axis=1)
    observed[rr.ravel()[inside], cc.ravel()[inside]] = True


# ====================================================================== channel
class Channel:
    """Per-message Bernoulli loss + delay jitter + range gate + scheduled blackout (all scout<->coord links)."""

    def __init__(self, hc: HarnessConfig, rng):
        self.hc, self.rng = hc, rng
        self.q: list = []
        self.n_sent = self.n_dropped = 0
        self._k = 0

    def blackout(self, t):
        b = self.hc.blackout
        return b is not None and b[0] <= t < b[0] + b[1]

    def send(self, t, src, dst, msg, pos):
        self.n_sent += 1
        s = self.hc.suppress
        if self.blackout(t) or (s is not None and s[0] in (src, dst) and s[1] <= t < s[2]) \
                or np.linalg.norm(np.subtract(pos[src], pos[dst])) > self.hc.range_m or self.rng.random() < self.hc.loss:
            self.n_dropped += 1
            return
        d = max(1e-3, self.hc.delay_mean_s + self.rng.uniform(-self.hc.jitter_s, self.hc.jitter_s))
        self.q.append((t + d, self._k, dst, msg))
        self._k += 1

    def deliver(self, t):
        due = sorted((m for m in self.q if m[0] <= t + 1e-9), key=lambda m: (m[0], m[1]))
        self.q = [m for m in self.q if m[0] > t + 1e-9]
        box: dict = {}
        for _, _, dst, msg in due:
            box.setdefault(dst, []).append(msg)
        return box


# ====================================================================== synthetic perception (stage A)
def features(mean_score, n_hits, n_view):
    s = float(np.clip(mean_score, 1e-3, 1 - 1e-3))
    return [math.log(s / (1 - s)), n_hits / max(n_view, n_hits), math.log(n_hits)]


class Perception:
    """Per-scout look tracker producing interfaces.Tag. Truth labels kept on the side (harness only)."""

    def __init__(self, sid, rng, calib):
        self.sid, self.rng, self.calib = sid, rng, calib
        self.looks: dict = {}
        self.pending: list = []          # clutter tags waiting for their close delay
        self.seq = 0
        self.labels: dict = {}           # tag_id -> ("victim"|"decoy"|"clutter", idx)
        self.closed_looks: list = []     # (source_key, t_first, t_last) for neg-evidence calibration

    def confidence(self, f):
        if self.calib is None:
            return 0.5
        w = np.asarray(self.calib["w"])
        return float(1 / (1 + math.exp(-(w[0] + np.dot(w[1:], f)))))

    def _tag(self, t_first, t_last, zs, scores, n_view, label):
        n = len(zs)
        est = np.mean(zs, axis=0)
        var = SIGMA_REST ** 2 / n + SIGMA_GPS ** 2
        f = features(float(np.mean(scores)), n, n_view)
        tag = Tag(tag_id=f"{self.sid}-{self.seq}", scout_id=self.sid, t_first=t_first, t_last=t_last,
                  est_x=float(est[0]), est_y=float(est[1]), cov_xx=var, cov_xy=0.0, cov_yy=var,
                  confidence=self.confidence(f), n_hits=n, n_frames_in_view=max(n_view, n))
        self.seq += 1
        self.labels[tag.tag_id] = (label, f)
        return tag

    def frame(self, t, p_true, bias, victims, decoys, yaw=0.0):
        out = [g for (tt, g) in self.pending if tt <= t]
        self.pending = [(tt, g) for (tt, g) in self.pending if tt > t]
        h = p_true[2]
        if h > 15.0:
            # body frame: along-track (heading yaw) half extent from the 960 px side, across-track from 1280 px
            # (matches swarm.sim.camera: at yaw 0 the footprint is +-18.2 m in x, +-24.2 m in y at 40 m)
            hal, hac = h * (480 - 20) / F_PX, h * (640 - 20) / F_PX
            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            sig = SIGMA_REST * h / 40.0
            for kind, pts, pd, sc in (("victim", victims, p_detect(h), SCORE_TP), ("decoy", decoys, P_DECOY, SCORE_DECOY)):
                for i, q in enumerate(pts):
                    dx, dy = q[0] - p_true[0], q[1] - p_true[1]
                    if abs(cy_ * dx + sy_ * dy) <= hal and abs(-sy_ * dx + cy_ * dy) <= hac:
                        key = (kind, i)
                        lk = self.looks.setdefault(key, {"t_first": t, "t_last": None, "t_view": t, "n_view": 0,
                                                         "zs": [], "scores": []})
                        lk["n_view"] += 1
                        lk["t_view"] = t
                        if self.rng.random() < pd:
                            lk["zs"].append(q + bias + self.rng.normal(0, sig, 2))
                            lk["scores"].append(self.rng.beta(*sc))
                            lk["t_last"] = t
            for _ in range(self.rng.poisson(CLUTTER_RATE)):
                u, w = self.rng.uniform(-hal, hal), self.rng.uniform(-hac, hac)
                z = p_true[:2] + bias + np.array([cy_ * u - sy_ * w, sy_ * u + cy_ * w])
                g = self._tag(t, t, [z], [self.rng.beta(*SCORE_CLUTTER)], 4, ("clutter", -1))
                self.pending.append((t + 3.0, g))
        for key in sorted(self.looks):
            lk = self.looks[key]
            # close after 3 s out of view, or after MAX_LOOK_S so a hovering scout still reports
            if t - lk["t_view"] > 3.0 or t - lk["t_first"] >= MAX_LOOK_S:
                del self.looks[key]
                if lk["zs"]:
                    out.append(self._tag(lk["t_first"], lk["t_last"], lk["zs"], lk["scores"], lk["n_view"], key))
                    self.closed_looks.append((key, lk["t_first"], lk["t_last"]))
        return out


# ====================================================================== mission
def _closest_approach(a0, a1, b0, b1):
    d0, d1 = a0 - b0, a1 - b1
    dd = d1 - d0
    den = dd @ dd
    s = 0.0 if den < 1e-12 else float(np.clip(-(d0 @ dd) / den, 0.0, 1.0))
    return float(np.linalg.norm(d0 + s * dd))


def run_mission(hc: HarnessConfig) -> dict:
    ss = np.random.SeedSequence(hc.seed)
    r_world, r_chan, r_nav, r_sense, *r_perc = [np.random.default_rng(s) for s in ss.spawn(4 + len(SCOUT_IDS))]
    grid, victims, decoys, pads = make_world(hc, r_world)
    cfg = ScenarioConfig(seed=hc.seed, n_victims=hc.n_victims, map_size=hc.map_size)
    over = {}
    if hc.calib is not None:
        over.update(base_rate_pi=hc.calib["pi"], neg_llr=hc.calib["neg_llr"])
    params = CoordParams.from_scenario(cfg, **over)
    if not hc.use_cbf:
        params = CoordParams.from_scenario(cfg, **over, cbf_activate_m=0.0)
    ids = list(SCOUT_IDS)
    coord = CoordinatorController(cfg, grid, {s: pads[s][:2] for s in ids}, pads[COORD_ID], params)
    scouts = {s: ScoutController(s, grid, params, pads[s]) for s in ids}
    percs = {s: Perception(s, r_perc[k], hc.calib) for k, s in enumerate(ids)}
    chan = Channel(hc, r_chan)
    drones = ids + [COORD_ID]
    P = {d: np.array(pads[d], float) for d in drones}
    V = {d: np.zeros(3) for d in drones}
    bias = {d: r_nav.normal(0, SIGMA_GPS, 2) for d in drones}
    alive = {d: True for d in drones}
    landed = {d: False for d in drones}
    a_gm = math.exp(-hc.dt / TAU_GPS)
    true_cov = np.zeros(grid.shape, bool)
    cam = CameraSpec()
    yaw = {d: math.pi / 2 for d in drones}         # sim convention: yaw follows the horizontal velocity heading
    curve_t, curve_true, curve_coord = [], [], []
    min_sep = {f"{a}{b}": 1e9 for i, a in enumerate(drones) for b in drones[i + 1:]}
    min_sep_t = {}
    min_nfz = {d: 1e9 for d in drones}
    nfz_polys = [Polygon(p) for p in grid.nfz_polys]
    trails = {d: [] for d in drones}
    status_log = {s: [] for s in ids}
    cbf_active = 0
    r_view = footprint_half_short_m(params.survey_alt_m) - params.view_margin_m
    pass_win: dict = {}
    passes: list = []                      # (scout, key, t0, t1) true in-view passes (calibration only)
    n_ticks = int(round(hc.t_end / hc.dt))
    t_done = None
    wall0 = time.perf_counter()
    for k in range(n_ticks + 1):
        t = round(k * hc.dt, 6)
        box = chan.deliver(t)
        prevP = {d: P[d].copy() for d in drones}
        prevV = {d: V[d].copy() for d in drones}
        cmds = {}
        if hc.kill is not None and alive.get(hc.kill[0]) and t >= hc.kill[1]:
            alive[hc.kill[0]] = False
            scouts[hc.kill[0]].kill(t)

        def neighbours(i):
            out = []
            for j in drones:
                if j == i or landed[j] or prevP[j][2] < 0.3:
                    continue
                rel = prevP[j] - prevP[i] + r_sense.normal(0, hc.sense_noise_m, 3)
                out.append((rel, prevV[j]))
            return out if hc.use_cbf else []

        for s in ids:
            est = np.r_[P[s][:2] + bias[s], P[s][2]]
            new_tags = []
            if alive[s] and abs((t + 0.3 * ids.index(s)) % 1.0) < hc.dt / 2:   # 1 Hz camera, staggered
                new_tags = percs[s].frame(t, P[s], bias[s], victims, decoys, yaw[s])
                if P[s][2] > 0.3:                                                # scorer: true footprint
                    mark_footprint(true_cov, sim_footprint(cam, P[s], 0.0, 0.0, yaw[s]), grid.cell_m)
            out = scouts[s].step(t, est, V[s], box.get(s, []), new_tags, neighbours(s))
            cmds[s] = np.asarray(out.velocity, float)
            if alive[s]:
                for m in out.messages:
                    chan.send(t, s, m.dst, m.msg, P)
            status_log[s].append(out.status.value)
        est_c = np.r_[P[COORD_ID][:2] + bias[COORD_ID], P[COORD_ID][2]]
        out = coord.step(t, box.get(COORD_ID, []), est_c, neighbours(COORD_ID))
        cmds[COORD_ID] = np.asarray(out.velocity, float)
        for m in out.messages:
            chan.send(t, COORD_ID, m.dst, m.msg, P)
        # dynamics: point mass tracking the commanded velocity with the simulator's first-order lag
        # (tau 0.6 s, swarm/sim/kinematics.py) and |a| <= a_max; no wind
        for d in drones:
            if landed[d]:
                V[d] = np.zeros(3)
                continue
            acc = (cmds[d] - V[d]) / TAU_V
            n = np.linalg.norm(acc)
            if n > cfg.a_max_mps2:
                acc *= cfg.a_max_mps2 / n
            V[d] = V[d] + acc * hc.dt
            P[d] = P[d] + V[d] * hc.dt
            if P[d][2] <= 0.0:
                P[d][2] = 0.0
                V[d][2] = max(V[d][2], 0.0)
                if not alive.get(d, True) and k > 0:
                    landed[d] = True
            if np.hypot(V[d][0], V[d][1]) > 0.5:
                yaw[d] = math.atan2(V[d][1], V[d][0])
            bias[d] = a_gm * bias[d] + math.sqrt(1 - a_gm ** 2) * SIGMA_GPS * r_nav.normal(size=2)
            trails[d].append(P[d].copy())
        # metrics: separation (closest approach in the step), NFZ distance, true coverage
        for i, a in enumerate(drones):
            for b in drones[i + 1:]:
                if landed[a] or landed[b] or min(P[a][2], P[b][2]) < 0.5:
                    continue
                dmin = _closest_approach(prevP[a], P[a], prevP[b], P[b])
                key = f"{a}{b}"
                if dmin < min_sep[key]:
                    min_sep[key], min_sep_t[key] = dmin, t
        if k % 5 == 0:
            for d in drones:
                if P[d][2] > 0.5:
                    pt = Point(P[d][0], P[d][1])
                    for Q in nfz_polys:
                        sd = -Q.exterior.distance(pt) if Q.contains(pt) else Q.distance(pt)
                        min_nfz[d] = min(min_nfz[d], sd)
        for s in ids:
            # true in-view passes (only used to calibrate the negative-evidence LLR on tuning seeds)
            if hc.calib is None:
                for kind, pts in (("victim", victims), ("decoy", decoys)):
                    for i_src, q in enumerate(pts):
                        key = (s, kind, i_src)
                        inside = alive[s] and abs(P[s][2] - params.survey_alt_m) <= params.alt_tol_m \
                            and np.linalg.norm(P[s][:2] - q) <= r_view
                        w = pass_win.get(key)
                        if inside:
                            pass_win[key] = (w[0] if w else t, t)
                        elif w:
                            del pass_win[key]
                            passes.append((s, (kind, i_src), w[0], w[1]))
        if k % 10 == 0:
            curve_t.append(t)
            curve_true.append(float((true_cov & grid.reach).sum() / grid.reach.sum()))
            curve_coord.append(coord.coverage_fraction())
        if hc.stop_when_done and t_done is None and curve_true and curve_true[-1] >= 1.0 and coord.mission_complete:
            t_done = t
        if t_done is not None and t >= t_done + 15.0:
            break
    wall = time.perf_counter() - wall0
    return dict(true_cov=true_cov, hc=hc, grid=grid, victims=victims, decoys=decoys, pads=pads, coord=coord, scouts=scouts, percs=percs,
                chan=chan, curve_t=np.array(curve_t), curve_true=np.array(curve_true), curve_coord=np.array(curve_coord),
                min_sep=min_sep, min_sep_t=min_sep_t, min_nfz=min_nfz, trails={d: np.array(v) for d, v in trails.items()},
                params=params, wall_s=wall, t_last=t, passes=passes, status_log=status_log)


# ====================================================================== calibration on tuning seeds
def fit_logistic(X, y, iters=50, l2=1e-3):
    X = np.c_[np.ones(len(X)), np.asarray(X, float)]
    y = np.asarray(y, float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + l2 * np.eye(len(w))
        g = X.T @ (p - y) + l2 * w
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def calibrate(seeds=TUNING_SEEDS, **kw) -> dict:
    X, y = [], []
    nv = hv = nd = hd = 0
    for sd in seeds:
        r = run_mission(HarnessConfig(seed=sd, kill=None, blackout=None, calib=None, **kw))
        for perc in r["percs"].values():
            for tid, (lab, f) in perc.labels.items():
                X.append(f)
                y.append(int(lab[0] == "victim"))
        looks = {}
        for s, perc in r["percs"].items():
            for key, a, b in perc.closed_looks:
                looks.setdefault((s, key), []).append((a, b))
        for s, key, t0, t1 in r["passes"]:
            if t1 - t0 < 2.0:
                continue
            hit = any(b >= t0 - 1 and a <= t1 + 1 for a, b in looks.get((s, key), []))
            if key[0] == "victim":
                nv += 1
                hv += int(hit)
            else:
                nd += 1
                hd += int(hit)
    w = fit_logistic(X, y)
    pd_look, q_look = (hv + 1) / (nv + 2), (hd + 1) / (nd + 2)
    return {"w": w.tolist(), "pi": float(np.mean(y)), "n_tags": len(y), "pd_look": pd_look, "q_look": q_look,
            "neg_llr": float(math.log(1 - pd_look) - math.log(1 - q_look)), "n_victim_passes": nv,
            "n_decoy_passes": nd, "seeds": list(seeds)}


# ====================================================================== metrics
def summarize(r: dict) -> dict:
    hc, coord = r["hc"], r["coord"]
    evs = coord.events
    rep = coord.victim_list()
    sc = score_victims([(v["x"], v["y"]) for v in rep], r["victims"], 5.0)
    out = {"label": "HARNESS numbers (point-mass sim, synthetic detector); not final results",
           "seed": hc.seed, "loss": hc.loss, "kill": hc.kill, "blackout": hc.blackout, "t_end_s": r["t_last"],
           "wall_s": round(r["wall_s"], 2), "n_reachable_cells": int(r["grid"].reach.sum()),
           "victims": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items()}}
    ct, cv = r["curve_t"], r["curve_true"]

    def t_at(frac, curve):
        idx = np.nonzero(curve >= frac)[0]
        return float(ct[idx[0]]) if len(idx) else None

    out["coverage"] = {"final_true": round(float(cv[-1]), 4), "final_coordinator_view": round(float(r["curve_coord"][-1]), 4),
                       "t95_true_s": t_at(0.95, cv), "t100_true_s": t_at(1.0, cv)}
    # T-FAULT-1 timing
    fault = {}
    if hc.kill is not None:
        s, tk = hc.kill
        decl = [e for e in evs if e.type == "hb_timeout" and e.details["scout"] == s]
        reas = [e for e in evs if e.type == "reassigned" and s in e.details.get("failed", [])]
        fault = {"scout": s, "t_kill": tk, "t_declared": decl[0].t if decl else None,
                 "t_reassigned": reas[0].t if reas else None}
        if decl and reas:
            ep = reas[0].details["epoch"]
            acks = [coord.acks.get(f"S{ep}-{x}") for x in reas[0].details["scouts"]]
            fault["t_all_survivors_acked"] = max(acks) if all(a is not None for a in acks) else None
            fault["detect_latency_s"] = round(decl[0].t - tk, 3)
            fault["reassign_after_timeout_s"] = round(reas[0].t - decl[0].t, 3)
            if fault["t_all_survivors_acked"] is not None:
                fault["acked_after_timeout_s"] = round(fault["t_all_survivors_acked"] - decl[0].t, 3)
            fault["T-FAULT-1_pass(<=10s after timeout, ack-based)"] = fault.get("acked_after_timeout_s", 1e9) <= 10.0
    out["fault"] = fault
    killed = hc.kill[0] if hc.kill else None
    out["false_failure_declarations"] = sum(1 for e in evs if e.type == "scout_declared_failed" and e.details["scout"] != killed)
    out["link_outages"] = [(e.t, e.type) for e in evs if e.type.startswith("link_outage")]
    out["replans"] = [{"t": e.t, **{k: e.details[k] for k in ("reason", "failed", "epoch", "n_todo")}}
                      for e in evs if e.type == "reassigned"]
    conf_tasks = [e for e in evs if e.type == "task_assigned" and e.details["kind"] == "confirm"]
    conf_res = [e for e in evs if e.type == "confirm_result"]
    out["confirm"] = {"issued": len(conf_tasks), "results": len(conf_res),
                      "positive": sum(e.details["positive"] for e in conf_res),
                      "state_changed": sum(e.details["old_state"] != e.details["new_state"] for e in conf_res),
                      "timeouts": sum(1 for e in evs if e.type == "confirm_timeout"),
                      "examples": [e.details for e in conf_res if e.details["old_state"] != e.details["new_state"]][:5]}
    out["tracks"] = {"n_tracks": len(coord.tags.tracks), "n_reported": len(rep),
                     "tags_received": coord.tags.n_tags_in, "duplicates_dropped": coord.tags.n_duplicates,
                     "unique_tags": len(coord.tags.seen_tag_ids),
                     "tags_emitted": sum(len(p.labels) for p in r["percs"].values())}
    seps = {k: round(v, 3) for k, v in r["min_sep"].items() if v < 1e8}
    out["separation"] = {"cbf": hc.use_cbf, "d_min_m": r["params"].d_min_m, "r_safe_m": r["params"].r_safe_m,
                         "min_pairwise_m": round(min(seps.values()), 3), "per_pair_m": seps,
                         "per_pair_t": {k: r["min_sep_t"].get(k) for k in seps},
                         "scout_scout_min_m": round(min(v for k, v in seps.items() if "c" not in k), 3)}
    out["nfz_min_signed_distance_m"] = {d: round(v, 2) for d, v in r["min_nfz"].items()}
    out["channel"] = {"sent": r["chan"].n_sent, "dropped": r["chan"].n_dropped}
    return out


# ====================================================================== plots
def plot_coverage(r, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hc = r["hc"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(r["curve_t"], 100 * r["curve_true"], lw=2, label="true coverage (sim definition: true footprints, 1 Hz)")
    ax.plot(r["curve_t"], 100 * r["curve_coord"], lw=1.2, ls="--", label="coordinator coverage map (telemetry)")
    ax.axhline(95, color="k", ls=":", lw=1, label="95 %")
    if hc.blackout:
        ax.axvspan(hc.blackout[0], hc.blackout[0] + hc.blackout[1], color="grey", alpha=0.25, label="coordinator blackout")
    f = s["fault"]
    if f:
        ax.axvline(f["t_kill"], color="C3", lw=1.2, label=f"{f['scout']} killed t={f['t_kill']:.0f} s")
        if f.get("t_declared") is not None:
            ax.axvline(f["t_declared"], color="C3", ls="--", lw=1.2,
                       label=f"declared failed + reassigned t={f['t_declared']:.1f} s")
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("reachable cells covered (%)")
    ax.set_ylim(0, 102)
    ax.set_title(f"HARNESS coverage, seed {hc.seed}, loss {hc.loss:.0%} (point-mass sim, not final results)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_map(r, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    g = r["grid"]
    img = np.zeros(g.shape)
    img[g.blocked] = 1
    img[g.nfz] = 2
    img[~g.reach & ~g.blocked & ~g.nfz] = 3
    img[g.reach & ~g.fly] = 4
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    ax.imshow(img, origin="lower", extent=(0, g.n_cols * g.cell_m, 0, g.n_rows * g.cell_m),
              cmap=ListedColormap(["#ffffff", "#555555", "#f4a6a6", "#dddddd", "#fbe3e3"]), vmin=0, vmax=4)
    for poly in g.nfz_polys:
        xs, ys = zip(*(list(poly) + [poly[0]]))
        ax.plot(xs, ys, color="C3", lw=1)
    cols = {"s0": "C0", "s1": "C1", "s2": "C2", COORD_ID: "k"}
    for d, tr in r["trails"].items():
        if len(tr):
            ax.plot(tr[:, 0], tr[:, 1], color=cols[d], lw=0.8 if d != COORD_ID else 1.4,
                    alpha=0.9, label=f"{d} trail" + (" (coordinator, 60 m)" if d == COORD_ID else ""))
    hc = r["hc"]
    if hc.kill:
        tr = r["trails"][hc.kill[0]]
        k = int(hc.kill[1] / hc.dt)
        ax.plot(tr[min(k, len(tr) - 1), 0], tr[min(k, len(tr) - 1), 1], "x", color="C3", ms=12, mew=3, label="kill")
    ax.scatter(r["victims"][:, 0], r["victims"][:, 1], marker="*", s=140, c="gold", edgecolors="k", zorder=5, label="true victims")
    ax.scatter(r["decoys"][:, 0], r["decoys"][:, 1], marker="X", s=60, c="grey", zorder=5, label="decoys")
    for tr in r["coord"].tags.tracks:
        rep = tr.conf >= 0.5
        ax.scatter(*tr.x, s=110, facecolors="none", edgecolors="r" if rep else "m", lw=1.4 if rep else 0.7, zorder=6)
    ax.scatter([], [], s=110, facecolors="none", edgecolors="r", label="fused track, reported (conf >= 0.5)")
    ax.scatter([], [], s=110, facecolors="none", edgecolors="m", label="fused track, not reported")
    v = s["victims"]
    ax.set_title(f"HARNESS mission seed {hc.seed}: recall {v['recall']:.2f}, precision {v['precision']:.2f}, "
                 f"duplicates {v['duplicates']}; grey = obstacle, pink = NFZ cells, pale pink = 15 m NFZ margin",
                 fontsize=8)
    ax.set_xlabel("E (m)")
    ax.set_ylabel("N (m)")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ====================================================================== tests
@pytest.fixture(scope="module")
def calib():
    return calibrate()


@pytest.fixture(scope="module")
def fault_run(calib):
    r = run_mission(HarnessConfig(seed=EVAL_SEED, calib=calib))
    return r, summarize(r)


def test_fault_detected_and_reassigned_within_budget(fault_run):
    r, s = fault_run
    f = s["fault"]
    assert f["t_declared"] is not None, "killed scout never declared failed"
    decl = [e for e in r["coord"].events if e.type == "hb_timeout" and e.details["scout"] == f["scout"]][0]
    assert 3.0 < decl.details["silent_s"] <= 3.0 + 0.1 + 1e-6     # declared on the first tick after 3 s of silence
    # kill -> declaration: 3 s minus the age of the last delivered message at the kill (telemetry period 0.2 s,
    # 10 % loss can drop a few in a row) plus delivery delay; seed 102 showed 2.9 s
    assert 2.0 <= f["detect_latency_s"] <= 3.6
    assert f["reassign_after_timeout_s"] <= 0.11                 # same tick as the declaration
    assert f["acked_after_timeout_s"] <= 10.0                    # T-FAULT-1 bound (harness)
    assert s["false_failure_declarations"] == 0
    # the 10 s blackout is recognised as a link outage, not as three failures
    types = [t for _, t in s["link_outages"]]
    assert "link_outage_start" in types and "link_outage_end" in types


def test_fault_mission_coverage_separation_nfz(fault_run):
    r, s = fault_run
    assert s["coverage"]["final_true"] >= 0.95
    assert s["separation"]["min_pairwise_m"] >= r["params"].d_min_m
    assert all(v > 0 for v in s["nfz_min_signed_distance_m"].values())


def test_fault_mission_victims_and_confirms(fault_run):
    r, s = fault_run
    assert s["tracks"]["duplicates_dropped"] > 0                  # tags are resent; dedup by tag_id works
    assert s["confirm"]["issued"] > 0 and s["confirm"]["state_changed"] > 0   # T-COORD-3 mechanism
    assert s["victims"]["recall"] >= 0.75                          # harness sanity, not the target check


def test_blackout_only_declares_nobody(calib):
    r = run_mission(HarnessConfig(seed=101, kill=None, blackout=(120.0, 10.0), calib=calib, t_end=400.0))
    evs = r["coord"].events
    assert not [e for e in evs if e.type == "scout_declared_failed"]
    assert [e for e in evs if e.type == "link_outage_start"]
    # scouts kept sweeping through the blackout: true coverage grew during it
    ct, cv = r["curve_t"], r["curve_true"]
    assert cv[np.searchsorted(ct, 130.0)] > cv[np.searchsorted(ct, 120.0)]


def test_false_declaration_rejoins(calib):
    """Only s2's link drops for 4 s: it is declared failed (others are heard), then rejoins with a replan."""
    r = run_mission(HarnessConfig(seed=102, kill=None, blackout=None, suppress=("s2", 80.0, 84.5), calib=calib,
                                  t_end=300.0, stop_when_done=False))
    evs = r["coord"].events
    fail = [e for e in evs if e.type == "scout_declared_failed"]
    rej = [e for e in evs if e.type == "scout_rejoin"]
    assert fail and fail[0].details["scout"] == "s2"
    assert rej and rej[0].t > fail[0].t
    reasons = [e.details["reason"] for e in evs if e.type == "reassigned"]
    assert "failure" in reasons and "rejoin" in reasons
    assert "s2" in r["coord"].hb.alive()


def test_mission_is_deterministic(calib):
    """Same config + seed -> identical coordinator event log (T-SIM-2 spirit for this module)."""
    logs = []
    for _ in range(2):
        r = run_mission(HarnessConfig(seed=103, calib=calib, t_end=200.0, kill=("s0", 60.0), blackout=(100.0, 10.0)))
        logs.append("\n".join(to_json(e) for e in r["coord"].events))
    assert logs[0] == logs[1] and len(logs[0]) > 0


def heldout_table(cal, seeds, **kw):
    """Per-seed summary rows for no-fault and fault configs on held-out harness seeds."""
    rows = []
    for sd in seeds:
        for name, extra in (("no_fault", dict(kill=None, blackout=None)), ("fault_kill_blackout", dict())):
            s = summarize(run_mission(HarnessConfig(seed=sd, calib=cal, **extra, **kw)))
            f = s["fault"]
            rows.append({"seed": sd, "config": name, "recall": s["victims"]["recall"],
                         "precision": s["victims"]["precision"], "duplicates": s["victims"]["duplicates"],
                         "t95_true_s": s["coverage"]["t95_true_s"], "final_cov_true": s["coverage"]["final_true"],
                         "detect_latency_s": f.get("detect_latency_s"), "acked_after_timeout_s": f.get("acked_after_timeout_s"),
                         "false_declarations": s["false_failure_declarations"],
                         "min_sep_m": s["separation"]["min_pairwise_m"],
                         "min_nfz_sd_m": min(s["nfz_min_signed_distance_m"].values()),
                         "confirm_issued": s["confirm"]["issued"], "confirm_state_changed": s["confirm"]["state_changed"]})
    return rows


# ====================================================================== CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="swarm/coordination/harness_out")
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--extra", action="store_true", help="also run no-CBF, 30 %% loss and no-fault variants")
    ap.add_argument("--heldout", default="", help="e.g. 100-104: per-seed table on held-out harness seeds")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cal = calibrate()
    print("calibration (tuning seeds):", json.dumps({k: v for k, v in cal.items()}, indent=None))
    runs = {"fault_kill_blackout": HarnessConfig(seed=a.seed, calib=cal)}
    if a.extra:
        runs.update({
            "no_fault": HarnessConfig(seed=a.seed, kill=None, blackout=None, calib=cal),
            "fault_loss30": HarnessConfig(seed=a.seed, loss=0.30, calib=cal),
            "fault_no_cbf": HarnessConfig(seed=a.seed, calib=cal, use_cbf=False),
        })
    results = {"calibration": cal}
    for name, hc in runs.items():
        r = run_mission(hc)
        s = summarize(r)
        results[name] = s
        print(f"\n== {name}\n" + json.dumps(s, indent=1, default=str))
        if name == "fault_kill_blackout":
            plot_coverage(r, s, out / "coverage_curve.png")
            plot_map(r, s, out / "mission_map.png")
            with open(out / "events.jsonl", "w") as fh:
                for e in r["coord"].events:
                    fh.write(to_json(e) + "\n")
            np.savetxt(out / "coverage_curve.csv", np.c_[r["curve_t"], r["curve_true"], r["curve_coord"]],
                       delimiter=",", header="t_s,coverage_true,coverage_coordinator", comments="", fmt="%.4f")
    if a.heldout:
        lo, hi = (int(x) for x in a.heldout.split("-"))
        rows = heldout_table(cal, range(lo, hi + 1))
        results["heldout_table"] = rows
        agg = {}
        for name in ("no_fault", "fault_kill_blackout"):
            sel = [r for r in rows if r["config"] == name]
            agg[name] = {"n_runs": len(sel), "recall_mean": round(float(np.mean([r["recall"] for r in sel])), 4),
                         "recall_min": min(r["recall"] for r in sel),
                         "precision_mean": round(float(np.mean([r["precision"] for r in sel])), 4),
                         "precision_min": min(r["precision"] for r in sel),
                         "runs_meeting_recall>=0.9_and_fvr<=0.1": sum(r["recall"] >= 0.9 and r["precision"] >= 0.9 for r in sel),
                         "t95_true_s": [r["t95_true_s"] for r in sel], "min_sep_m": min(r["min_sep_m"] for r in sel),
                         "min_nfz_sd_m": min(r["min_nfz_sd_m"] for r in sel),
                         "false_declarations": sum(r["false_declarations"] for r in sel)}
            if name != "no_fault":
                agg[name]["acked_after_timeout_s_max"] = max(r["acked_after_timeout_s"] or 1e9 for r in sel)
                agg[name]["detect_latency_s"] = [r["detect_latency_s"] for r in sel]
        results["heldout_summary"] = agg
        print("\n== held-out harness seeds\n" + json.dumps(agg, indent=1))
    results["total_wall_s"] = round(time.perf_counter() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"\nwrote {out.resolve()}")


if __name__ == "__main__":
    main()
