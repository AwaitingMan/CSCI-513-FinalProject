"""Fit the perception side models on simulator TUNING seeds (stream S5, docs/FINAL_PLAN.md).

    .venv/bin/python -m swarm.experiments.fit_perception --model <onnx> --out swarm/experiments/fitted
    .venv/bin/python -m swarm.experiments.fit_perception --model <onnx> --out swarm/experiments/fitted --reuse runs/fit
    .venv/bin/python -m swarm.experiments.fit_perception --model <onnx> --out swarm/experiments/fitted --compare-modes

What it does
  1. Runs (or, with --reuse, reuses) missions on TUNING seeds only (default: every tuning seed in config.toml,
     map sizes small and medium, failure level none) with frames + the ONNX detector wired into the coordination
     controller (swarm.sim.run.run_mission, perception "onnx"). Each run directory gets the integration outputs
     (detections.jsonl, tags.jsonl, score.json, truth/) plus two files written here:
       looks.jsonl   one line per closed look (tracklet): the tracker's LookEvidence (n_hits, n_frames_in_view,
                     mean_score, max_score) joined with the Tag position. Looks still open at the end of the run
                     are flushed and logged with closed_by = "end_of_run".
       fit_run.json  the settings of the run (model sha256, det_mode, sprite_mode, score threshold, camera rate,
                     seed, size), so --reuse can refuse a directory made with other settings.
  2. Fits
       confidence_model.json  swarm.perception.calibration.fit_confidence_model on the looks; label 1 when a true
                              victim lies within the match radius (meta.json victim_match_radius_m, 5 m) of the
                              look's estimated position, else 0 (distractor and clutter looks). Held-out seeds are
                              refused (HeldOutSeedError), and so is any seed that is not a tuning seed.
       sensor_model.json      swarm.perception.sensor_model.fit_from_matches on per-frame detections matched to the
                              simulator's per-frame truth boxes (truth/frames_gt.jsonl), plus recall by true box size,
                              distractor recall and score distribution.
       centre_pixel_error.json  measured box-centre error of matched victim detections (replaces the 3 px
                              assumption, GeotagNoise.sigma_px / MeasuredDetectorParams.pixel_sigma).
       reliability.png        reliability diagram of the confidence model (leave-one-seed-out predictions when
                              there are at least two seeds, else in-sample; the title says which).
     Every JSON records "seeds", model_path + model_sha256, det_mode and sprite_mode.
  3. --compare-modes: det_mode in {tiled, onepass} x sprite_mode in {baked, camera} on tuning seeds (default map
     size small), frame-level recall / precision at the chosen threshold and detector ms per frame ->
     mode_comparison.csv in --out. This is for the coordinator's choice of modes; it fits nothing.

Frame matching rule (one-to-one, greedy by centre distance): a detection and a true object can pair when the
detection box has IoU >= 0.1 with the true box or the detection centre lies inside it (the rule of
swarm.experiments.score.frame_diagnostic). Victims are paired first, then distractors. A true victim counts as
"in view" for the recall fit when its projected centre is at least edge_margin_px (MeasuredDetectorParams, 20 px)
inside the image, the condition under which the stand-in detector can report it. Unpaired detections are clutter
(false positives per frame). Frame precision = detections paired with a victim / all detections (distractor hits
count against precision).

Score truncation: the detector only reports boxes with score >= threshold, so the fitted Beta score laws see
truncated samples. The stand-in model draws a score and then drops boxes below its own threshold; to keep the
emitted rates equal to the measured ones, recall, distractor recall and false positives per frame are divided by
the fitted Beta's mass above the threshold (capped at 1). Raw measured rates are recorded next to them.

Guards
  - Only tuning seeds; the held-out list from config.toml is passed to fit_confidence_model as well.
  - A model inside swarm/perception/_dev (the COCO dev model) is labelled "DEV MODEL, not results" and may not
    write to swarm/experiments/fitted (so the S5 check cannot pass on a dev fit).
  - Runs whose meta.json flags procedural (non-HERIDAL) crops may not write to swarm/experiments/fitted.

The fitting runs use the tracker's default (uncalibrated) confidence model; confidence changes which looks the
coordinator asks for (confirm visits), not the evidence of a look. Simulation numbers: label as simulation.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from swarm.perception.calibration import (HeldOutSeedError, IsotonicConfidence, LookEvidence, PlattConfidence,
                                          UncalibratedConfidence, brier, fit_confidence_model)
from swarm.perception.sensor_model import MeasuredDetectorParams, fit_from_matches

ROOT = Path(__file__).resolve().parents[2]
FITTED_DIR = ROOT / "swarm" / "experiments" / "fitted"
DEV_DIR = ROOT / "swarm" / "perception" / "_dev"
DEFAULT_CONFIG = ROOT / "swarm" / "experiments" / "config.toml"
DEV_LABEL = "DEV MODEL, not results"
SIM_LABEL = "SIMULATION, tuning seeds"
DET_MODES = ("tiled", "onepass")
SPRITE_MODES = ("baked", "camera")
SIZE_BINS_PX = (0.0, 20.0, 30.0, 40.0, 50.0, 70.0, 100.0, math.inf)   # sqrt(true box area), pixels
FIT_RUN_KEYS = ("model_sha256", "det_mode", "sprite_mode", "score_thr", "camera_hz", "seed", "map_size",
                "failure_level", "t_end_s")


# ------------------------------------------------------------------ small helpers

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(p: Path) -> list:
    if not Path(p).exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def _r(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def default_score_thr() -> float:
    from swarm.perception.detector import DetectorConfig
    return float(DetectorConfig.__dataclass_fields__["score_threshold"].default)


def is_dev_model(model) -> bool:
    try:
        Path(model).resolve().relative_to(DEV_DIR.resolve())
        return True
    except ValueError:
        return False


def is_fitted_dir(out) -> bool:
    return Path(out).resolve() == FITTED_DIR.resolve()


def check_tuning_only(seeds: Iterable[int], tuning: Iterable[int], held_out: Iterable[int]) -> list:
    """Refuse held-out seeds and any seed outside the tuning list. Returns the sorted seed list."""
    s = sorted(set(int(x) for x in seeds))
    if not s:
        raise HeldOutSeedError("no seeds given")
    bad = sorted(set(s) & set(int(x) for x in held_out))
    if bad:
        raise HeldOutSeedError(f"held-out seeds {bad} given to the perception fit; use tuning seeds only")
    other = sorted(set(s) - set(int(x) for x in tuning))
    if other:
        raise HeldOutSeedError(f"seeds {other} are not tuning seeds; the perception fit uses tuning seeds only")
    return s


# ------------------------------------------------------------------ frame matching (truth side: experiments code)

def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _can_pair(det, box) -> bool:
    cx, cy = 0.5 * (det[0] + det[2]), 0.5 * (det[1] + det[3])
    return _iou(det, box) >= 0.1 or (box[0] <= cx <= box[2] and box[1] <= cy <= box[3])


def _obj_centre(o) -> tuple:
    if "center_px" in o:
        return float(o["center_px"][0]), float(o["center_px"][1])
    b = o["bbox"]
    return 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])


def match_frame(dets: Sequence, objects: Sequence[dict], width_px: float, height_px: float,
                edge_margin_px: float) -> dict:
    """One frame. dets: [[x1, y1, x2, y2, score], ...]; objects: frames_gt objects ({kind, bbox, center_px}).
    Returns victims (per true victim: in_margin, size_px, hit, score, dx, dy), distractor views/hits/scores and
    clutter scores."""
    used = [False] * len(dets)
    out = {"victims": [], "distractor_views": 0, "distractor_hits": 0, "distractor_scores": [],
           "clutter_scores": [], "n_dets": len(dets), "victim_det_scores": []}
    for kind in ("victim", "distractor"):
        objs = [o for o in objects if o.get("kind") == kind]
        pairs = []
        for oi, o in enumerate(objs):
            cx, cy = _obj_centre(o)
            for di, d in enumerate(dets):
                if not used[di] and _can_pair(d, o["bbox"]):
                    dcx, dcy = 0.5 * (d[0] + d[2]), 0.5 * (d[1] + d[3])
                    pairs.append((math.hypot(dcx - cx, dcy - cy), oi, di, dcx - cx, dcy - cy))
        pairs.sort(key=lambda p: (p[0], p[1], p[2]))
        got: dict = {}
        for dist, oi, di, dx, dy in pairs:
            if oi in got or used[di]:
                continue
            got[oi] = (di, dx, dy)
            used[di] = True
        for oi, o in enumerate(objs):
            if kind == "victim":
                cx, cy = _obj_centre(o)
                b = o["bbox"]
                inm = (edge_margin_px <= cx <= width_px - edge_margin_px
                       and edge_margin_px <= cy <= height_px - edge_margin_px)
                rec = {"in_margin": bool(inm), "size_px": math.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 0.0)),
                       "hit": oi in got}
                if oi in got:
                    di, dx, dy = got[oi]
                    rec.update(score=float(dets[di][4]), dx=float(dx), dy=float(dy))
                    out["victim_det_scores"].append(float(dets[di][4]))
                out["victims"].append(rec)
            else:
                out["distractor_views"] += 1
                if oi in got:
                    out["distractor_hits"] += 1
                    out["distractor_scores"].append(float(dets[got[oi][0]][4]))
    out["clutter_scores"] = [float(d[4]) for d, u in zip(dets, used) if not u]
    return out


def frame_stats(detections: Sequence[dict], frames_gt: Sequence[dict], width_px: float, height_px: float,
                edge_margin_px: float) -> dict:
    """Aggregate match_frame over every processed frame (detections.jsonl lines) of one or more runs.
    Frames are keyed by (run, scout_id, frame_idx); pass the run key in each record as "run" when pooling runs."""
    gt = {(g.get("run"), g["scout_id"], g["frame_idx"]): g.get("objects", []) for g in frames_gt}
    acc = {"n_frames": 0, "n_dets": 0, "victims": [], "distractor_views": 0, "distractor_hits": 0,
           "distractor_scores": [], "clutter_scores": [], "victim_det_scores": []}
    for rec in detections:
        objs = gt.get((rec.get("run"), rec["scout_id"], rec["frame_idx"]), [])
        m = match_frame(rec["dets"], objs, width_px, height_px, edge_margin_px)
        acc["n_frames"] += 1
        acc["n_dets"] += m["n_dets"]
        acc["victims"] += m["victims"]
        acc["distractor_views"] += m["distractor_views"]
        acc["distractor_hits"] += m["distractor_hits"]
        for k in ("distractor_scores", "clutter_scores", "victim_det_scores"):
            acc[k] += m[k]
    return acc


def summarize_frames(acc: dict) -> dict:
    """Frame-level recall / precision and the size table from frame_stats output (no fitting)."""
    vin = [v for v in acc["victims"] if v["in_margin"]]
    n_hit_in = sum(v["hit"] for v in vin)
    n_hit_all = sum(v["hit"] for v in acc["victims"])
    n_vdet = len(acc["victim_det_scores"])
    n_clutter = len(acc["clutter_scores"])
    n_ddet = len(acc["distractor_scores"])
    size_rows = []
    sizes = np.array([v["size_px"] for v in vin], float)
    hits = np.array([v["hit"] for v in vin], bool)
    for lo, hi in zip(SIZE_BINS_PX[:-1], SIZE_BINS_PX[1:]):
        sel = (sizes >= lo) & (sizes < hi) if len(sizes) else np.zeros(0, bool)
        n = int(sel.sum())
        size_rows.append({"size_px_lo": lo, "size_px_hi": None if math.isinf(hi) else hi, "victim_views": n,
                          "detected": int(hits[sel].sum()) if n else 0,
                          "recall": _r(hits[sel].mean(), 4) if n else None})
    return {
        "frames": acc["n_frames"], "detections": acc["n_dets"],
        "victim_views_all": len(acc["victims"]), "victim_views_detected_all": int(n_hit_all),
        "victim_views_in_margin": len(vin), "victim_views_detected_in_margin": int(n_hit_in),
        "frame_recall": _r(n_hit_in / len(vin), 4) if vin else None,
        "frame_recall_all_views": _r(n_hit_all / len(acc["victims"]), 4) if acc["victims"] else None,
        "victim_detections": n_vdet, "distractor_detections": n_ddet, "clutter_detections": n_clutter,
        "frame_precision": _r(n_vdet / acc["n_dets"], 4) if acc["n_dets"] else None,
        "clutter_per_frame": _r(n_clutter / acc["n_frames"], 4) if acc["n_frames"] else None,
        "distractor_views": acc["distractor_views"], "distractor_views_detected": acc["distractor_hits"],
        "recall_by_box_size": size_rows,
    }


def centre_error(acc: dict) -> dict:
    """Box-centre pixel error of paired victim detections (detection centre - projected true centre)."""
    dx = np.array([v["dx"] for v in acc["victims"] if v["hit"]], float)
    dy = np.array([v["dy"] for v in acc["victims"] if v["hit"]], float)
    n = int(len(dx))
    if n == 0:
        return {"n": 0, "sigma_px_per_axis_rms": None}
    per_axis = np.r_[dx, dy]
    rad = np.hypot(dx, dy)
    return {"n": n, "sigma_px_per_axis_rms": _r(np.sqrt(np.mean(per_axis ** 2)), 4),
            "mean_dx_px": _r(dx.mean(), 4), "mean_dy_px": _r(dy.mean(), 4),
            "rms_dx_px": _r(np.sqrt(np.mean(dx ** 2)), 4), "rms_dy_px": _r(np.sqrt(np.mean(dy ** 2)), 4),
            "radial_median_px": _r(np.median(rad), 4), "radial_p90_px": _r(np.percentile(rad, 90), 4),
            "replaces": "GeotagNoise.sigma_px = 3.0 and MeasuredDetectorParams.pixel_sigma = 3.0 (research 03 "
                        "assumption)"}


def _beta_sf(ab, thr: float) -> float:
    from scipy.stats import beta
    return float(beta.sf(thr, ab[0], ab[1]))


def fit_sensor(acc: dict, score_thr: float, source: str,
               base: Optional[MeasuredDetectorParams] = None) -> tuple[MeasuredDetectorParams, dict]:
    """Stand-in detector parameters from frame_stats output. Returns (params, notes)."""
    base = base or MeasuredDetectorParams()
    vin = [v for v in acc["victims"] if v["in_margin"]]
    tp_scores = [v["score"] for v in vin if v["hit"]]
    errs = [e for v in acc["victims"] if v["hit"] for e in (v["dx"], v["dy"])]
    n_fp = len(acc["clutter_scores"])
    p = fit_from_matches(n_victim_in_view=len(vin), n_victim_hit=len(tp_scores), n_frames=acc["n_frames"],
                         n_fp=n_fp, tp_scores=tp_scores, fp_scores=acc["clutter_scores"], centre_err_px=errs,
                         source=source, base=base)
    upd: dict = {"score_threshold": float(score_thr)}
    fitted = ["recall", "fp_per_frame", "score_threshold"]
    if len(errs) > 1:
        fitted.append("pixel_sigma")
    if len(tp_scores) > 1:
        fitted.append("tp_score_ab")
    if len(acc["clutter_scores"]) > 1:
        fitted.append("fp_score_ab")
    nd, nh = acc["distractor_views"], acc["distractor_hits"]
    upd["distractor_recall"] = (nh + 1) / (nd + 2)
    fitted.append("distractor_recall")
    ds = acc["distractor_scores"]
    if len(ds) > 1:
        s = np.clip(np.asarray(ds, float), 1e-4, 1 - 1e-4)
        m, v = s.mean(), max(s.var(), 1e-6)
        k = m * (1 - m) / v - 1
        upd["distractor_score_ab"] = (float(max(m * k, 0.05)), float(max((1 - m) * k, 0.05)))
        fitted.append("distractor_score_ab")
    p = dataclasses.replace(p, **upd)
    # truncation correction: emitted rate = rate x P(score >= thr)
    mass = {"tp": _beta_sf(p.tp_score_ab, score_thr), "fp": _beta_sf(p.fp_score_ab, score_thr),
            "distractor": _beta_sf(p.distractor_score_ab, score_thr)}
    raw = {"recall": p.recall, "fp_per_frame": p.fp_per_frame, "distractor_recall": p.distractor_recall}
    p = dataclasses.replace(
        p, recall=float(min(1.0, p.recall / max(mass["tp"], 1e-6))),
        fp_per_frame=float(p.fp_per_frame / max(mass["fp"], 1e-6)),
        distractor_recall=float(min(1.0, p.distractor_recall / max(mass["distractor"], 1e-6))))
    carried = [f.name for f in dataclasses.fields(MeasuredDetectorParams) if f.name not in fitted + ["status"]]
    notes = {"fitted_fields": fitted, "carried_from_defaults": carried,
             "measured_before_truncation_correction": {k: _r(v, 6) for k, v in raw.items()},
             "beta_mass_above_threshold": {k: _r(v, 6) for k, v in mass.items()},
             "n_victim_in_view": len(vin), "n_victim_hit": len(tp_scores), "n_frames": acc["n_frames"],
             "n_clutter": n_fp, "n_distractor_views": nd, "n_distractor_hits": nh}
    return p, notes


# ------------------------------------------------------------------ confidence fit

def label_looks(looks: Sequence[dict], victims_xy: np.ndarray, radius_m: float) -> list:
    """1 if a true victim lies within radius_m of the look's estimated position, else 0."""
    V = np.asarray(victims_xy, float).reshape(-1, 2)
    out = []
    for lk in looks:
        if len(V) == 0:
            out.append(0)
            continue
        d = np.hypot(V[:, 0] - lk["est_x"], V[:, 1] - lk["est_y"]).min()
        out.append(int(d <= radius_m))
    return out


def look_evidence(lk: dict) -> LookEvidence:
    return LookEvidence(n_hits=int(lk["n_hits"]), n_frames_in_view=int(lk["n_frames_in_view"]),
                        mean_score=float(lk["mean_score"]), max_score=float(lk["max_score"]))


def loso_predictions(ev: Sequence[LookEvidence], y: Sequence[int], seeds: Sequence[int],
                     heldout: Sequence[int], method: str) -> Optional[np.ndarray]:
    """Leave-one-seed-out predicted confidence for every look; None if any fold cannot be fitted."""
    seeds = np.asarray(seeds, int)
    y = np.asarray(y, int)
    uniq = sorted(set(seeds.tolist()))
    if len(uniq) < 2:
        return None
    pred = np.full(len(y), np.nan)
    for s in uniq:
        tr = seeds != s
        if len(set(y[tr].tolist())) < 2:
            return None
        m = fit_confidence_model([e for e, k in zip(ev, tr) if k], y[tr].tolist(), seeds[tr].tolist(),
                                 heldout, method=method)
        te = np.flatnonzero(~tr)
        pred[te] = [m(ev[i]) for i in te]
    return pred


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list:
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        n = int(sel.sum())
        rows.append({"bin_lo": _r(lo, 3), "bin_hi": _r(hi, 3), "n": n,
                     "mean_pred": _r(p[sel].mean(), 4) if n else None,
                     "frac_true": _r(y[sel].mean(), 4) if n else None})
    return rows


def plot_reliability(path: Path, table: list, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 6.8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
    xs = [r["mean_pred"] for r in table if r["n"]]
    ys = [r["frac_true"] for r in table if r["n"]]
    ax.plot(xs, ys, marker="o", color="#1f5f9f", label="fitted model")
    ax.set_ylabel("fraction of looks on a true victim")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=8)
    centres = [0.5 * (r["bin_lo"] + r["bin_hi"]) for r in table]
    axh.bar(centres, [r["n"] for r in table], width=0.09, color="0.5")
    axh.set_xlabel("predicted confidence")
    axh.set_ylabel("looks")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ missions

def run_dir_for(root: Path, det_mode: str, sprite_mode: str, size: str, seed: int, level: str = "none") -> Path:
    return Path(root) / f"{det_mode}_{sprite_mode}" / f"{size}_{level}_s{seed}"


def _fit_run_record(settings: dict, seed: int, size: str) -> dict:
    return {"model_sha256": settings["model_sha256"], "det_mode": settings["det_mode"],
            "sprite_mode": settings["sprite_mode"], "score_thr": settings["score_thr"],
            "camera_hz": settings["camera_hz"], "seed": int(seed), "map_size": size, "failure_level": "none",
            "t_end_s": settings.get("t_end_s")}


def run_is_reusable(d: Path, want: dict) -> bool:
    """True if d holds a complete run made with exactly the wanted settings. Raises if it was made differently."""
    fr = d / "fit_run.json"
    need = [fr, d / "looks.jsonl", d / "detections.jsonl", d / "truth" / "frames_gt.jsonl",
            d / "truth" / "ground_truth.json", d / "meta.json"]
    if not all(p.exists() for p in need):
        return False
    have = json.loads(fr.read_text())
    diff = {k: (have.get(k), want.get(k)) for k in FIT_RUN_KEYS if have.get(k) != want.get(k)}
    if diff:
        raise ValueError(f"{d} was made with other settings {diff}; delete it or use another --runs-root")
    return True


def run_one(job: dict) -> str:
    """One mission with the ONNX detector; writes the integration outputs + looks.jsonl + fit_run.json."""
    from swarm.experiments import config as xcfg
    from swarm.sim.engine import SimOptions
    from swarm.sim.run import run_mission
    s = job["settings"]
    d = Path(job["out_dir"])
    d.mkdir(parents=True, exist_ok=True)
    cfg = xcfg.load(s["config"])
    scen = xcfg.scenario_for(cfg, xcfg.RunSpec(job["size"], "none", int(job["seed"]), "tuning"), None,
                             require_t_max=False, frames=True)
    if s.get("camera_hz"):
        scen = dataclasses.replace(scen, camera=dataclasses.replace(scen.camera, rate_hz=float(s["camera_hz"])))
    opts = SimOptions(out_dir=str(d), quiet=True, save_frames=0, sprite_mode=s["sprite_mode"],
                      t_end_s=s.get("t_end_s"))
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    _, ctrl, _ = run_mission(scen, opts, perception="onnx", model=s["model"], det_mode=s["det_mode"],
                             score_thr=s["score_thr"], det_threads=int(s["det_threads"]), score=True)
    looks = []
    for sid in sorted(ctrl.perc):
        pc = ctrl.perc[sid]
        tail = pc.flush()                                  # looks still open when the run stopped
        tail_ids = {g.tag_id for g in tail}
        tail_pos = {g.tag_id: g for g in tail}
        for tag_id, ev in pc.trk.evidence.items():
            rec = ctrl.log.tags.get(tag_id) if ctrl.log is not None else None
            if rec is not None:
                g = rec["tag"]
                ex, ey, why, sends = g["est_x"], g["est_y"], rec.get("closed_by"), rec.get("n_sends", 0)
            elif tag_id in tail_ids:
                g = tail_pos[tag_id]
                ex, ey, why, sends = g.est_x, g.est_y, "end_of_run", 0
            else:
                continue
            looks.append({"tag_id": tag_id, "scout_id": sid, "est_x": _r(ex, 4), "est_y": _r(ey, 4),
                          "n_hits": ev.n_hits, "n_frames_in_view": ev.n_frames_in_view,
                          "mean_score": _r(ev.mean_score, 6), "max_score": _r(ev.max_score, 6),
                          "closed_by": why, "n_sends": sends})
    looks.sort(key=lambda r: (r["scout_id"], int(r["tag_id"].rsplit("-", 1)[1])))
    with open(d / "looks.jsonl", "w") as f:
        for r in looks:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    rec = _fit_run_record(s, job["seed"], job["size"])
    rec.update(model=s["model"], wall_s=round(time.perf_counter() - t0, 1), load_avg_1m_start=round(load0, 2),
               load_avg_1m_end=round(os.getloadavg()[0], 2), n_looks=len(looks),
               note="wall time and load average are context for the timing columns, not results")
    (d / "fit_run.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    return str(d)


def ensure_runs(settings: dict, root: Path, seeds: Sequence[int], sizes: Sequence[str], reuse: bool,
                procs: int = 1) -> list:
    """Run (or reuse) one mission per (size, seed) with the given settings. Returns run directories."""
    jobs, dirs = [], []
    for size in sizes:
        for seed in seeds:
            d = run_dir_for(root, settings["det_mode"], settings["sprite_mode"], size, seed)
            dirs.append(d)
            if reuse and run_is_reusable(d, _fit_run_record(settings, seed, size)):
                print(f"[fit] reuse {d}", file=sys.stderr)
                continue
            jobs.append({"settings": settings, "out_dir": str(d), "seed": int(seed), "size": size})
    if jobs:
        print(f"[fit] running {len(jobs)} mission(s) with {settings['det_mode']}/{settings['sprite_mode']}, "
              f"procs={procs}", file=sys.stderr)
        if procs > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(min(procs, len(jobs))) as pool:
                for d in pool.imap_unordered(run_one, jobs):
                    print(f"[fit] done {d}", file=sys.stderr)
        else:
            for j in jobs:
                print(f"[fit] done {run_one(j)}", file=sys.stderr)
    return dirs


# ------------------------------------------------------------------ loading runs

def load_runs(dirs: Sequence[Path], tuning: Sequence[int], held_out: Sequence[int]) -> dict:
    """Pool looks, detections and frame truth from run directories. Seeds are re-checked from fit_run.json."""
    looks, ev_seeds, labels, dets, fgt = [], [], [], [], []
    runs, metas = [], []
    radius = None
    for d in dirs:
        d = Path(d)
        fr = json.loads((d / "fit_run.json").read_text())
        meta = json.loads((d / "meta.json").read_text())
        seed = int(fr["seed"])
        if int(meta.get("seed", seed)) != seed:
            raise ValueError(f"{d}: fit_run.json seed {seed} != meta.json seed {meta.get('seed')}")
        check_tuning_only([seed], tuning, held_out)
        r = float(meta.get("config", {}).get("victim_match_radius_m", 5.0))
        if radius is not None and r != radius:
            raise ValueError(f"match radius differs between runs ({radius} vs {r})")
        radius = r
        truth = json.loads((d / "truth" / "ground_truth.json").read_text())
        V = np.array([[v["x"], v["y"]] for v in truth["victims"]], float).reshape(-1, 2)
        lk = _read_jsonl(d / "looks.jsonl")
        labels += label_looks(lk, V, r)
        looks += lk
        ev_seeds += [seed] * len(lk)
        key = str(d)
        for rec in _read_jsonl(d / "detections.jsonl"):
            rec["run"] = key
            dets.append(rec)
        for g in _read_jsonl(d / "truth" / "frames_gt.jsonl"):
            g["run"] = key
            fgt.append(g)
        timing = json.loads((d / "perception_timing.json").read_text()) if (d / "perception_timing.json").exists() \
            else {}
        runs.append({"dir": str(d), "seed": seed, "map_size": fr["map_size"], "n_looks": len(lk),
                     "n_frames": timing.get("n_frames"), "det_median_ms": timing.get("median_ms"),
                     "det_mean_ms": timing.get("mean_ms"), "load_avg_1m_start": fr.get("load_avg_1m_start"),
                     "load_avg_1m_end": fr.get("load_avg_1m_end")})
        metas.append(meta)
    cam = metas[0]["config"].get("camera", {}) if metas else {}
    return {"looks": looks, "seeds": ev_seeds, "labels": labels, "detections": dets, "frames_gt": fgt,
            "runs": runs, "metas": metas, "radius_m": radius if radius is not None else 5.0,
            "width_px": float(cam.get("width_px", 1280)), "height_px": float(cam.get("height_px", 960))}


def crops_source(metas: Sequence[dict]) -> dict:
    """Crop provenance from meta.json; synthetic=True if any run used procedural cartoons."""
    synth, src = False, set()
    for m in metas:
        for kind, c in (m.get("crops") or {}).items():
            synth |= bool(c.get("placeholder"))
            src.add(f"{kind}:{c.get('source')}:n={c.get('n')}")
    return {"synthetic_cartoons": synth, "sources": sorted(src)}


# ------------------------------------------------------------------ outputs

def common_header(settings: dict, data: dict, label: str, cfg: dict) -> dict:
    metas = data["metas"]
    return {
        "label": label, "generated_by": "swarm.experiments.fit_perception",
        "seeds": sorted(set(r["seed"] for r in data["runs"])),
        "heldout_seeds_declared": sorted(int(s) for s in cfg["seeds"]["held_out"]),
        "map_sizes": sorted(set(r["map_size"] for r in data["runs"])), "failure_level": "none",
        "model_path": settings["model"], "model_sha256": settings["model_sha256"],
        "det_mode": settings["det_mode"], "sprite_mode": settings["sprite_mode"],
        "score_thr": settings["score_thr"], "camera_hz": settings["camera_hz"],
        "config_sha256": cfg.get("_sha256"), "crops": crops_source(metas),
        "git_hash": sorted(set(str(m.get("git_hash")) for m in metas)),
        # wall-clock timing and load stay out of the fitted files (they would make them non-reproducible)
        "runs": [{k: r[k] for k in ("dir", "seed", "map_size", "n_looks", "n_frames")} for r in data["runs"]],
    }


def write_fits(out: Path, settings: dict, data: dict, cfg: dict, label: str, method: str = "platt") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    held = [int(s) for s in cfg["seeds"]["held_out"]]
    head = common_header(settings, data, label, cfg)
    # ---- frames -> stand-in detector + centre error
    base = MeasuredDetectorParams()
    acc = frame_stats(data["detections"], data["frames_gt"], data["width_px"], data["height_px"],
                      base.edge_margin_px)
    src = f"{Path(settings['model']).name}@{settings['model_sha256'][:12]};{settings['det_mode']};" \
          f"{settings['sprite_mode']};seeds={head['seeds']}"
    params, notes = fit_sensor(acc, settings["score_thr"], src, base)
    ce = centre_error(acc)
    sensor = dict(head, params=asdict(params), fit_notes=notes, frame_summary=summarize_frames(acc),
                  centre_pixel_error=ce,
                  match_rule="one-to-one greedy by centre distance; pair if IoU >= 0.1 or detection centre inside "
                             "the true box; victims first, then distractors; recall counts victims whose centre "
                             f"is >= {base.edge_margin_px} px inside the image")
    (out / "sensor_model.json").write_text(json.dumps(sensor, indent=1, sort_keys=True))
    (out / "centre_pixel_error.json").write_text(json.dumps(dict(head, **ce), indent=1, sort_keys=True))
    # ---- looks -> confidence model
    ev = [look_evidence(lk) for lk in data["looks"]]
    y = np.asarray(data["labels"], int)
    model = fit_confidence_model(ev, y.tolist(), data["seeds"], held, method=method)
    pred = loso_predictions(ev, y, data["seeds"], held, method)
    how = "leave-one-seed-out"
    if pred is None:
        pred = np.array([model(e) for e in ev])
        how = "in-sample (fewer than two seeds or a fold with one class)"
    br = {"fitted_" + how.split(" ")[0]: _r(float(np.mean((pred - y) ** 2)), 6),
          "uncalibrated_baseline": _r(brier(UncalibratedConfidence(), ev, y), 6),
          "base_rate_constant": _r(float(np.mean((y.mean() - y) ** 2)), 6)}
    other = "isotonic" if method == "platt" else "platt"
    p_other = loso_predictions(ev, y, data["seeds"], held, other)
    if p_other is not None:
        br[f"{other}_leave-one-seed-out"] = _r(float(np.mean((p_other - y) ** 2)), 6)
    table = reliability_table(pred, y)
    title = f"{label}\nconfidence model: {method}, predictions {how.split(' (')[0]}\n" \
            f"n = {len(y)} looks, seeds {head['seeds']}, sizes {head['map_sizes']}"
    plot_reliability(out / "reliability.png", table, title)
    conf = dict(head, method=method, confidence_model=asdict(model), n_looks=int(len(y)),
                n_positive=int(y.sum()), match_radius_m=data["radius_m"],
                label_rule=f"1 if a true victim lies within {data['radius_m']} m of the look's estimated position",
                brier=br, reliability_predictions=how, reliability_table=table, reliability_png="reliability.png")
    (out / "confidence_model.json").write_text(json.dumps(conf, indent=1, sort_keys=True))
    return {"sensor": sensor, "confidence": conf}


def compare_modes(settings: dict, root: Path, seeds: Sequence[int], sizes: Sequence[str], reuse: bool, procs: int,
                  tuning, held_out, label: str) -> list:
    rows = []
    for det_mode in DET_MODES:
        for sprite_mode in SPRITE_MODES:
            s = dict(settings, det_mode=det_mode, sprite_mode=sprite_mode)
            dirs = ensure_runs(s, root, seeds, sizes, reuse, procs)
            data = load_runs(dirs, tuning, held_out)
            acc = frame_stats(data["detections"], data["frames_gt"], data["width_px"], data["height_px"],
                              MeasuredDetectorParams().edge_margin_px)
            fs = summarize_frames(acc)
            nf = [r["n_frames"] or 0 for r in data["runs"]]
            means = [r["det_mean_ms"] for r in data["runs"]]
            meds = [r["det_median_ms"] for r in data["runs"] if r["det_median_ms"] is not None]
            mean_ms = (sum(n * m for n, m in zip(nf, means) if m is not None) / sum(nf)) if sum(nf) else None
            loads = [v for r in data["runs"] for v in (r["load_avg_1m_start"], r["load_avg_1m_end"]) if v is not None]
            rows.append({
                "det_mode": det_mode, "sprite_mode": sprite_mode, "label": label,
                "seeds": " ".join(str(x) for x in sorted(set(r["seed"] for r in data["runs"]))),
                "map_sizes": " ".join(sorted(set(r["map_size"] for r in data["runs"]))),
                "n_runs": len(data["runs"]), "score_thr": settings["score_thr"], "frames": fs["frames"],
                "victim_views_in_margin": fs["victim_views_in_margin"],
                "victim_views_detected": fs["victim_views_detected_in_margin"], "frame_recall": fs["frame_recall"],
                "detections": fs["detections"], "victim_detections": fs["victim_detections"],
                "distractor_detections": fs["distractor_detections"],
                "clutter_detections": fs["clutter_detections"], "frame_precision": fs["frame_precision"],
                "clutter_per_frame": fs["clutter_per_frame"],
                "det_ms_per_frame_mean": _r(mean_ms, 2),
                "det_ms_per_frame_median_of_run_medians": _r(float(np.median(meds)), 2) if meds else None,
                "load_avg_1m_mean": _r(float(np.mean(loads)), 2) if loads else None,
                "model_path": settings["model"], "model_sha256": settings["model_sha256"]})
    return rows


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ CLI

def load_seeds(cfg_path) -> tuple[list, list, dict]:
    from swarm.experiments import config as xcfg
    cfg = xcfg.load(cfg_path)
    return xcfg.seeds(cfg, "tuning"), xcfg.seeds(cfg, "held_out"), cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="ONNX detector")
    ap.add_argument("--out", required=True, help="output dir (swarm/experiments/fitted for the real fit)")
    ap.add_argument("--reuse", metavar="DIR", help="runs root; reuse complete runs made with the same settings")
    ap.add_argument("--runs-root", default=str(ROOT / "runs" / "fit"), help="where missions are written")
    ap.add_argument("--compare-modes", action="store_true", help="det_mode x sprite_mode comparison only")
    ap.add_argument("--seeds", help="comma-separated tuning seeds (default: all tuning seeds in config.toml)")
    ap.add_argument("--sizes", default="small,medium")
    ap.add_argument("--compare-sizes", default="small")
    ap.add_argument("--det-mode", choices=DET_MODES, default="tiled")
    ap.add_argument("--sprite-mode", choices=SPRITE_MODES, default="baked")
    ap.add_argument("--score-thr", type=float, help="detector score threshold (default: DetectorConfig's)")
    ap.add_argument("--camera-hz", type=float, default=1.0)
    ap.add_argument("--det-threads", type=int, default=4)
    ap.add_argument("--procs", type=int, default=1, help="missions in parallel (each uses --det-threads)")
    ap.add_argument("--t-end", type=float, help="stop each mission at this sim time (pipeline checks only)")
    ap.add_argument("--method", choices=["platt", "isotonic"], default="platt")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = ap.parse_args(argv)

    tuning, held_out, cfg = load_seeds(a.config)
    seeds = check_tuning_only([int(s) for s in a.seeds.split(",")] if a.seeds else tuning, tuning, held_out)
    model = Path(a.model)
    if not model.exists():
        ap.error(f"model not found: {model}")
    out = Path(a.out)
    dev = is_dev_model(model)
    if dev and is_fitted_dir(out):
        ap.error(f"{model} is the dev model; a dev fit may not write to {FITTED_DIR} (use e.g. runs/fit_dev)")
    label = DEV_LABEL if dev else SIM_LABEL
    try:
        model_rel = str(model.resolve().relative_to(ROOT))
    except ValueError:
        model_rel = str(model.resolve())
    settings = {"model": model_rel, "model_sha256": sha256_file(model), "det_mode": a.det_mode,
                "sprite_mode": a.sprite_mode,
                "score_thr": float(a.score_thr) if a.score_thr is not None else default_score_thr(),
                "camera_hz": float(a.camera_hz), "det_threads": int(a.det_threads), "t_end_s": a.t_end,
                "config": a.config}
    if a.t_end is not None:
        label += f"; missions cut at t = {a.t_end:g} s"
    root = Path(a.reuse) if a.reuse else Path(a.runs_root)
    if a.compare_modes:
        sizes = [s for s in a.compare_sizes.split(",") if s]
        rows = compare_modes(settings, root, seeds, sizes, bool(a.reuse), a.procs, tuning, held_out, label)
        write_csv(out / "mode_comparison.csv", rows)
        print(json.dumps({"mode_comparison": str(out / "mode_comparison.csv"), "rows": rows}, indent=1))
        return 0
    sizes = [s for s in a.sizes.split(",") if s]
    dirs = ensure_runs(settings, root, seeds, sizes, bool(a.reuse), a.procs)
    data = load_runs(dirs, tuning, held_out)
    if crops_source(data["metas"])["synthetic_cartoons"] and is_fitted_dir(out):
        ap.error("runs used procedural (non-HERIDAL) crops; refusing to write the fit to swarm/experiments/fitted")
    res = write_fits(out, settings, data, cfg, label, a.method)
    s, c = res["sensor"], res["confidence"]
    print(json.dumps({"out": str(out), "label": label, "seeds": c["seeds"], "map_sizes": c["map_sizes"],
                      "n_looks": c["n_looks"], "n_positive": c["n_positive"], "brier": c["brier"],
                      "frame_recall": s["frame_summary"]["frame_recall"],
                      "frame_precision": s["frame_summary"]["frame_precision"],
                      "centre_sigma_px": s["centre_pixel_error"]["sigma_px_per_axis_rms"],
                      "sensor_params": s["params"]}, indent=1, sort_keys=True))
    return 0


def load_confidence(path):
    """confidence_model.json (this module's format) -> PlattConfidence / IsotonicConfidence."""
    d = dict(json.loads(Path(path).read_text())["confidence_model"])
    m = d.pop("method")
    return (PlattConfidence if m == "platt" else IsotonicConfidence)(method=m, **d)


def load_sensor_params(path) -> MeasuredDetectorParams:
    """sensor_model.json (this module's format) -> MeasuredDetectorParams."""
    d = dict(json.loads(Path(path).read_text())["params"])
    for k, f in MeasuredDetectorParams.__dataclass_fields__.items():
        if k in d and isinstance(d[k], list):
            d[k] = tuple(d[k])
    return MeasuredDetectorParams(**d)


if __name__ == "__main__":
    sys.exit(main())
