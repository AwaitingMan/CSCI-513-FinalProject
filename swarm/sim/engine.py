"""Simulation engine: scenario -> fly 3 scouts + 1 coordinator -> trace.csv, events.jsonl, meta.json, frames.

Time base: physics dt = 0.05 s; control / trace tick = 0.1 s (interfaces.TRACE_DT_S). Per physics step j:
  1. camera frames due at t_j are produced for live airborne scouts (fixed rate camera.rate_hz, every slot on
     schedule); coverage is updated from the TRUE footprint of every frame;
  2. on control ticks: faults fire, the radio delivers due messages, the controller gets Observations (est pose,
     inbox, new frames, local neighbours) and returns Commands; one trace row is recorded;
  3. sensors and kinematics advance by dt.
No wall-clock value enters the trace. Frames mode and --no-frames mode consume the same random streams for
everything that reaches the trace, so their traces are identical for a controller that ignores image content.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from swarm.interfaces import (COORD_ID, DRONE_IDS, SCOUT_IDS, TRACE_DT_S, Event, Frame, ScenarioConfig,
                              Task, to_json)
from swarm.sim import camera as camlib
from swarm.sim.brain import Command, Observation, neighbors_of
from swarm.sim.builtin_controller import LawnmowerController
from swarm.sim.comms import Channel
from swarm.sim.compositor import composite, crop_width_m, make_decal
from swarm.sim.crops import contact_sheet, load_pool
from swarm.sim.faults import NOMINAL_MISSION_S, make_fault_schedule
from swarm.sim.imagery import REPO, load_ground
from swarm.sim.kinematics import MODE_NAMES, Fleet
from swarm.sim.rng import stream
from swarm.sim.scenario import generate_public
from swarm.sim.sensors import NavSensors
from swarm.sim.trace import build_trace, write_trace_csv
from swarm.sim.truth import generate_truth, object_quad, objects_in_view

PHYS_DT = 0.05
SUB = int(round(TRACE_DT_S / PHYS_DT))          # physics steps per control/trace tick (2)
CAMERA_DECAL_RES_M = 0.02
SAMPLE_SPACING_S = 20.0


@dataclass
class SimOptions:
    out_dir: Optional[str] = None
    controller_factory: Callable = LawnmowerController
    sprite_mode: str = "baked"                 # "baked" (blur-matched, default) | "camera" (sharp, per frame)
    save_frames: object = 6                    # int: number of sample PNGs; "all": every frame as JPEG on disk
    crops_person: Optional[str] = None
    crops_distractor: Optional[str] = None
    tiles: Optional[list] = None
    t_cap_s: Optional[float] = None            # hard stop; default 3 x nominal mission (or 2 x 1.5 x t_max)
    t_end_s: Optional[float] = None            # stop exactly here (tests, short demos)
    write_truth: bool = True
    quiet: bool = False


@dataclass
class RunResult:
    trace: np.ndarray
    events: list
    meta: dict
    out_dir: Optional[Path] = None
    frames_seen: int = 0
    summary: dict = field(default_factory=dict)


def _git_info() -> dict:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                               text=True, timeout=5).stdout.strip() != ""
        return {"git_hash": h or None, "git_dirty_tracked": dirty}
    except Exception:
        return {"git_hash": None, "git_dirty_tracked": None}


def _versions() -> dict:
    import scipy
    import shapely
    import tifffile
    return {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
            "scipy": scipy.__version__, "shapely": shapely.__version__, "tifffile": tifffile.__version__,
            "platform": platform.platform(), "machine": platform.machine()}


def _mark_coverage(observed: np.ndarray, fp: np.ndarray, cell: float) -> None:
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


def _annotate(img: np.ndarray, gt: list) -> np.ndarray:
    out = img.copy()
    for g in gt:
        x0, y0, x1, y1 = (int(round(v)) for v in g["bbox"])
        col = (0, 0, 255) if g["kind"] == "victim" else (255, 200, 0)
        cv2.rectangle(out, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), col, 2)
        cv2.putText(out, g["id"], (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return out


def run_scenario(cfg: ScenarioConfig, opts: SimOptions = SimOptions()) -> RunResult:
    t_wall0 = time.perf_counter()
    if os_threads := __import__("os").environ.get("CV_THREADS"):
        cv2.setNumThreads(int(os_threads))
    out = Path(opts.out_dir) if opts.out_dir else None
    if out:
        (out / "frames").mkdir(parents=True, exist_ok=True)
        if opts.write_truth:
            (out / "truth" / "annotated").mkdir(parents=True, exist_ok=True)
    cam = cfg.camera
    pub = generate_public(cfg)
    truth = generate_truth(cfg, pub)
    sched = make_fault_schedule(cfg)
    person_crops, person_info = load_pool("person", opts.crops_person)
    dis_crops, dis_info = load_pool("distractor", opts.crops_distractor)

    def crop_of(o):
        pool = person_crops if o.kind == "victim" else dis_crops
        return pool[min(int(o.crop_u * len(pool)), len(pool) - 1)]

    widths = {o.obj_id: crop_width_m(crop_of(o), o.length_m) for o in truth.objects}
    if not opts.quiet and (person_info["placeholder"] or dis_info["placeholder"]):
        print("WARNING: using PLACEHOLDER crops (procedural cartoons) for "
              + ", ".join(k for k, i in (("person", person_info), ("distractor", dis_info)) if i["placeholder"])
              + "; no detector result may be reported on these frames.", file=sys.stderr)

    # ---------------------------------------------------------------- imagery (frames mode only)
    t_load0 = time.perf_counter()
    render_rng = stream(cfg.seed, "render")
    ground = ortho = None
    decals = []
    if cfg.frames:
        ground = load_ground(cfg.map_size, opts.tiles)
        if opts.sprite_mode == "baked":
            ortho = ground.bgr.copy()
            for o in truth.objects:
                d = make_decal(o, crop_of(o), ground.gsd_m, pub.sun_azimuth_rad, pub.sun_elevation_rad,
                               ground.bgr, ground.ortho_from_world, render_rng)
                composite(ortho, d, ground.ortho_from_world, ground.gsd_m)
        elif opts.sprite_mode == "camera":
            ortho = ground.bgr
            decals = [make_decal(o, crop_of(o), CAMERA_DECAL_RES_M, pub.sun_azimuth_rad, pub.sun_elevation_rad,
                                 ground.bgr, ground.ortho_from_world, render_rng) for o in truth.objects]
        else:
            raise ValueError(f"sprite_mode must be 'baked' or 'camera', got {opts.sprite_mode!r}")
    sensor = camlib.SensorModel(cam, render_rng) if cfg.frames else None
    t_load = time.perf_counter() - t_load0

    # ---------------------------------------------------------------- state
    ids = list(DRONE_IDS)
    scouts = list(SCOUT_IDS)
    idx = {d: i for i, d in enumerate(ids)}
    controller = opts.controller_factory(pub)
    fleet = Fleet(ids, pub.launch, cfg.v_max_mps, cfg.a_max_mps2, stream(cfg.seed, "wind"))
    sensors = NavSensors(cfg.noise, len(ids), stream(cfg.seed, "sensors"))
    frame_rng = stream(cfg.seed, "frame_noise")
    chan = Channel(cfg.comms, sched.loss, sched.blackout, ids, stream(cfg.seed, "comms"))
    observed = np.zeros(pub.grid.shape, bool)
    n_reach = int(pub.reachable.sum())
    period = 1.0 / cam.rate_hz
    k_next = {s: 0 for s in scouts}
    frame_idx = {s: 0 for s in scouts}
    pending = {d: [] for d in ids}
    last_sample = {s: -1e9 for s in scouts}
    n_samples = 0
    save_all = opts.save_frames == "all"
    n_sample_max = 0 if save_all else int(opts.save_frames or 0)
    truly_failed = {s: 0 for s in scouts}
    killed_done = False
    blk = sched.blackout
    blk_started = blk_ended = False
    events: list = []
    gt_lines: list = []
    samples: list = []
    rows: dict = {c: [] for c in ["t", "cov", "fault_det", "orphans", "orphan_age", "blackout", "pkt_loss",
                                  "link_age_max", "since_blk_end"]
                   + [f"alive_{d}" for d in ids] + [f"declared_failed_{s}" for s in scouts]
                   + [f"truly_failed_{s}" for s in scouts]}
    P_hist, V_hist, A_hist = [], [], []
    t_min_end = 1.5 * cfg.t_max_s if cfg.t_max_s else 0.0
    t_cap = opts.t_cap_s or (2.0 * t_min_end if t_min_end else 3.0 * NOMINAL_MISSION_S[cfg.map_size])
    has_signals = hasattr(controller, "trace_signals")
    has_done = hasattr(controller, "done")
    t_render = 0.0
    n_frames = 0
    t_loop0 = time.perf_counter()
    j = 0
    stop_reason = None
    while True:
        t = round(j * PHYS_DT, 6)
        airborne = fleet.airborne()
        est = sensors.est_pos(fleet.pos)
        # ------------------------------------------------ camera frames
        for s in scouts:
            i = idx[s]
            if t + 1e-9 < k_next[s] * period:
                continue
            k_next[s] = int(math.floor((t + 1e-9) / period)) + 1
            if not airborne[i] or truly_failed[s]:
                continue
            pos = fleet.pos[i].copy()
            r, p, y = float(fleet.roll[i]), float(fleet.pitch[i]), float(fleet.yaw[i])
            er, ep, ey = sensors.frame_attitude(i, r, p, y, frame_rng)
            H = camlib.ground_homography(cam, pos, r, p, y)
            fp = camlib.footprint(cam, pos, r, p, y)
            _mark_coverage(observed, fp, pub.cell_m)
            gt = objects_in_view(truth.objects, widths, H, cam.width_px, cam.height_px)
            fi = frame_idx[s]
            frame_idx[s] += 1
            n_frames += 1
            img = None
            path = None
            if cfg.frames:
                tr0 = time.perf_counter()
                img = camlib.render_ground(ortho, ground.ortho_from_world, H, cam)
                if decals:
                    for d in decals:
                        if (fp[:, 0].min() - d.radius_m <= d.center[0] <= fp[:, 0].max() + d.radius_m and
                                fp[:, 1].min() - d.radius_m <= d.center[1] <= fp[:, 1].max() + d.radius_m):
                            composite(img, d, H, pos[2] / camlib.focal_px(cam))
                img = sensor(img)
                t_render += time.perf_counter() - tr0
                if out and save_all:
                    path = str(out / "frames" / f"{s}_{fi:05d}.jpg")
                    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                n_vic = sum(1 for g in gt if g["kind"] == "victim")
                if (out and n_samples < n_sample_max and n_vic > 0 and t - last_sample[s] >= SAMPLE_SPACING_S
                        and pos[2] >= 0.9 * cam.survey_alt_m):
                    last_sample[s] = t
                    n_samples += 1
                    sp = out / "frames" / f"sample_{s}_{fi:05d}_t{t:07.1f}.png"
                    cv2.imwrite(str(sp), img)
                    samples.append(str(sp))
                    if opts.write_truth:
                        cv2.imwrite(str(out / "truth" / "annotated" / sp.name), _annotate(img, gt))
            fr = Frame(s, fi, t, path, float(est[i, 0]), float(est[i, 1]), float(est[i, 2]), er, ep, ey, cam)
            pending[s].append((fr, img))
            gt_lines.append({"scout_id": s, "frame_idx": fi, "t": t,
                             "true_pose": [round(float(v), 4) for v in (*pos, r, p, y)], "objects": gt})
        # ------------------------------------------------ control tick
        if j % SUB == 0:
            if sched.kill_scout and not killed_done and t + 1e-9 >= sched.kill_time_s:
                killed_done = True
                s = sched.kill_scout
                fleet.kill(idx[s], sched.silent_drift)
                chan.dead.add(s)
                truly_failed[s] = 1
                pending[s] = []
                events.append(Event(t, "scout_fail", s, {"silent_drift": sched.silent_drift,
                                                         "pos": [round(float(v), 3) for v in fleet.pos[idx[s]]]}))
            if blk and not blk_started and t + 1e-9 >= blk[0]:
                blk_started = True
                events.append(Event(t, "blackout_start", COORD_ID, {"end": blk[1]}))
            if blk and blk_started and not blk_ended and t + 1e-9 >= blk[1]:
                blk_ended = True
                events.append(Event(t, "blackout_end", COORD_ID, {}))
            inbox = chan.deliver(t)
            obs = {}
            for d in ids:
                if d in chan.dead:
                    continue
                i = idx[d]
                obs[d] = Observation(d, t, tuple(float(v) for v in est[i]), tuple(float(v) for v in fleet.vel[i]),
                                     float(fleet.yaw[i]), bool(airborne[i]), MODE_NAMES[fleet.mode[i]],
                                     int(fleet.wp_idx[i]), len(fleet.waypoints[i]), inbox[d], pending[d],
                                     neighbors_of(i, ids, fleet.pos, fleet.vel, airborne))
                pending[d] = []
            cmds = controller.step(t, obs) or {}
            posd = {d: fleet.pos[idx[d]] for d in ids}
            for d in sorted(cmds):
                c: Command = cmds[d]
                if d in chan.dead or d not in idx or c is None:
                    continue
                i = idx[d]
                if c.task is not None:
                    fleet.set_waypoints(i, c.task.waypoints)
                if c.waypoints is not None:
                    fleet.set_waypoints(i, c.waypoints)
                fleet.v_override[i] = None if c.velocity is None else tuple(float(v) for v in c.velocity)
                if c.land:
                    fleet.land(i)
                for dst, msg in c.outbox:
                    chan.send(t, d, dst, msg, posd)
                events.extend(c.events)
            sig = controller.trace_signals() if has_signals else {}
            rows["t"].append(t)
            rows["cov"].append(float((observed & pub.reachable).sum()) / max(n_reach, 1))
            for k in ("fault_det", "orphans", "orphan_age"):
                rows[k].append(float(sig.get(k, 0.0)))
            rows["blackout"].append(1.0 if chan.blackout_active(t) else 0.0)
            rows["pkt_loss"].append(sched.loss)
            live = [s for s in scouts if not truly_failed[s]]
            rows["link_age_max"].append(max((t - chan.last_rx.get((COORD_ID, s), 0.0) for s in live), default=0.0))
            rows["since_blk_end"].append(t - blk[1] if (blk and t + 1e-9 >= blk[1]) else -1.0)
            for d in ids:
                i = idx[d]
                alive = airborne[i] and not (d in truly_failed and truly_failed[d])
                rows[f"alive_{d}"].append(1.0 if alive else 0.0)
            for s in scouts:
                rows[f"declared_failed_{s}"].append(float(sig.get(f"declared_failed_{s}", 0.0)))
                rows[f"truly_failed_{s}"].append(float(truly_failed[s]))
        P_hist.append(fleet.pos.copy())
        V_hist.append(fleet.vel.copy())
        A_hist.append(airborne.copy())
        if j % SUB == 0:
            if opts.t_end_s is not None and t + 1e-9 >= opts.t_end_s:
                stop_reason = "t_end"
            elif opts.t_end_s is None and has_done and controller.done() and t + 1e-9 >= t_min_end:
                stop_reason = "controller_done"
            elif t + 1e-9 >= t_cap:
                stop_reason = "t_cap"
            if stop_reason:
                break
        # ------------------------------------------------ physics
        sensors.step(PHYS_DT)
        fleet.step(PHYS_DT, est)
        j += 1
    t_loop = time.perf_counter() - t_loop0

    # ---------------------------------------------------------------- trace + events
    P, V, A = np.array(P_hist), np.array(V_hist), np.array(A_hist)
    M = build_trace(ids, scouts, P, V, A, SUB, rows, [z.vertices for z in pub.nfz])
    from swarm.interfaces import trace_columns
    cols = trace_columns()
    for d in ids:
        sd = M[:, cols.index(f"nfz_sd_{d}")]
        inside = sd < 0
        starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
        for k in starts:
            events.append(Event(float(M[k, 0]), "nfz_violation", d, {"nfz_sd_m": round(float(sd[k]), 4)}))
    events = [e for _, e in sorted(enumerate(events), key=lambda p: (round(p[1].t, 6), p[0]))]

    t_end = float(M[-1, 0])
    summary = {
        "stop_reason": stop_reason, "sim_seconds": t_end, "trace_rows": int(M.shape[0]), "frames": n_frames,
        "final_cov": round(float(M[-1, cols.index("cov")]), 4),
        "min_sep_m": round(float(M[:, [cols.index(f"sep_{p}") for p in ("s0s1", "s0s2", "s0c", "s1s2", "s1c", "s2c")]].min()), 4),
        "min_nfz_sd_m": round(float(M[:, [cols.index(f"nfz_sd_{d}") for d in ids]].min()), 4),
        "wall_s": None, "loop_wall_s": round(t_loop, 3), "load_wall_s": round(t_load, 3),
        "render_ms_per_frame": round(1000 * t_render / n_frames, 2) if (cfg.frames and n_frames) else None,
        "comms": dict(sorted(chan.stats.items())), "sample_frames": samples,
    }
    meta = {
        "schema_version": 1, "config": json.loads(to_json(cfg)), "seed": cfg.seed,
        "T_MAX": cfg.t_max_s, "D_MIN": cfg.d_min_m, "trace_dt_s": TRACE_DT_S, "physics_dt_s": PHYS_DT,
        "frames_mode": cfg.frames, "sprite_mode": opts.sprite_mode if cfg.frames else None,
        "fault_schedule": sched.to_json(), "public_scenario": pub.to_json(),
        "imagery": ground.source if ground else {"loaded": False, "reason": "no-frames mode"},
        "crops": {"person": person_info, "distractor": dis_info},
        "controller": f"{getattr(opts.controller_factory, '__module__', '?')}.{getattr(opts.controller_factory, '__qualname__', '?')}",
        "ground_model": "flat ground z = 0 (no height data in the photo); obstacles are synthetic blocks",
        "victims_note": "positions are in truth/ground_truth.json (side channel), never in this file",
        **_git_info(), "versions": _versions(), "summary": summary,
    }
    res = RunResult(trace=M, events=events, meta=meta, out_dir=out, frames_seen=n_frames, summary=summary)
    if out:
        write_trace_csv(out / "trace.csv", M)
        with open(out / "events.jsonl", "w") as f:
            for e in events:
                f.write(to_json(e) + "\n")
        summary["trace_sha256"] = hashlib.sha256((out / "trace.csv").read_bytes()).hexdigest()
        if opts.write_truth:
            td = out / "truth"
            td.mkdir(parents=True, exist_ok=True)
            gtj = truth.to_json()
            for k in ("victims", "distractors"):
                for o in gtj[k]:
                    o["width_m"] = round(widths[o["obj_id"]], 4)
            (td / "ground_truth.json").write_text(json.dumps(gtj, indent=1, sort_keys=True))
            with open(td / "frames_gt.jsonl", "w") as f:
                for g in gt_lines:
                    f.write(json.dumps(g, sort_keys=True) + "\n")
            if cfg.frames:
                cv2.imwrite(str(td / "crops_person.png"), contact_sheet(person_crops))
                cv2.imwrite(str(td / "crops_distractor.png"), contact_sheet(dis_crops))
                _overview(td / "overview.png", ortho, ground, pub, truth, P, ids)
        summary["wall_s"] = round(time.perf_counter() - t_wall0, 3)
        (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    else:
        summary["wall_s"] = round(time.perf_counter() - t_wall0, 3)
    return res


def _overview(path: Path, ortho: np.ndarray, ground, pub, truth, P: np.ndarray, ids: list) -> None:
    s = 1200.0 / max(ortho.shape[:2])
    img = cv2.resize(ortho, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = s / ground.gsd_m

    def px(x, y):
        return int(round(x * k)), int(round((ground.height_m - y) * k))

    over = img.copy()
    for z in pub.nfz:
        cv2.fillPoly(over, [np.array([px(*v) for v in z.vertices], np.int32)], (0, 0, 200))
    for o in pub.obstacles:
        cv2.rectangle(over, px(o.x0, o.y1), px(o.x1, o.y0), (60, 60, 60), -1)
    img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    cols = [(0, 140, 255), (255, 200, 0), (80, 255, 80), (255, 0, 255)]
    for i in range(len(ids)):
        pts = np.array([px(*P[j, i, :2]) for j in range(0, len(P), 10)], np.int32)
        cv2.polylines(img, [pts], False, cols[i], 2)
        cv2.circle(img, tuple(int(v) for v in pts[-1]), 5, cols[i], -1)
        cv2.putText(img, ids[i], tuple(int(v) + 6 for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cols[i], 1)
    for o in truth.victims:
        cv2.drawMarker(img, px(o.x, o.y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    for o in truth.distractors:
        cv2.drawMarker(img, px(o.x, o.y), (255, 255, 0), cv2.MARKER_DIAMOND, 8, 1)
    cv2.putText(img, "trails: s0 orange, s1 cyan, s2 green, c magenta | red X victims (truth), cyan diamonds "
                "distractors, red NFZ, grey obstacles", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(str(path), img)
