"""Victim scoring for one simulator run, from logged files only (evaluation code: may read the truth side channel).

    .venv/bin/python -m swarm.experiments.score runs/x            # writes runs/x/score.json, prints it

Inputs in the run directory:
  tags.jsonl              swarm.coordination.sim_adapter.SimController.write_outputs: every Tag as sent
                          ({"kind": "tag"}) and the coordinator's fused tracks at the end ({"kind": "fused"})
  truth/ground_truth.json true victim positions (simulator side channel)
  meta.json               victim_match_radius_m (team decision 5: 5 m)
  detections.jsonl        optional: per-frame detector boxes, for the frame-level diagnostic below
  truth/frames_gt.jsonl   optional: per-frame true object boxes, same purpose

Victim list (the reported result): fused tracks with confidence >= report_p (team decision: 0.5) are matched
one-to-one to true victims with the Hungarian algorithm, a pair counting only within the match radius
(swarm.coordination.scoring.score_victims): recall, precision, false_victim_rate = 1 - precision, duplicates
(unmatched reports within the radius of a true victim), false_reports, matched, n_true, n_reported.

Geotag error (single sighting): for every Tag as sent (one look by one scout), find the nearest true OBJECT (victim
or distractor). If it is a victim within the gate (2 x match radius = 10 m, the minimum victim spacing, so the nearest
victim is unambiguous) the distance is a geotag error; median and p90 over those tags, plus the counts. Tags nearest
to a distractor or with nothing within the gate count as non-victim tags (distractor or clutter looks), not as
errors. Attribution by nearest object is an approximation: a victim look whose estimate lands nearer a distractor
(objects are >= 3 m apart) is miscounted as a distractor look.

Frame-level detector diagnostic (not a reported metric): a true victim in a frame counts as detected if some
detection box overlaps its true box (IoU >= 0.1 or the detection centre inside the true box); detections that
overlap no true object (victim or distractor) count as clutter.

score.json is deterministic (sorted keys, rounded floats, no wall clock): detector wall time is in
perception_timing.json and is only referenced here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from swarm.coordination.scoring import score_victims

REPORT_P = 0.5
GEOTAG_GATE_FACTOR = 2.0


def _read_jsonl(p: Path) -> list:
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def _r(v, nd=4):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _overlaps(det, box) -> bool:
    cx, cy = 0.5 * (det[0] + det[2]), 0.5 * (det[1] + det[3])
    return _iou(det, box) >= 0.1 or (box[0] <= cx <= box[2] and box[1] <= cy <= box[3])


def frame_diagnostic(detections: list, frames_gt: list) -> dict:
    """Per-frame detector hits against the simulator's per-frame truth boxes (diagnostic only)."""
    gt = {(g["scout_id"], g["frame_idx"]): g["objects"] for g in frames_gt}
    n_frames = n_dets = n_vic = n_vic_hit = n_dis = n_dis_hit = n_clutter = 0
    tp_scores, clutter_scores = [], []
    for rec in detections:
        objs = gt.get((rec["scout_id"], rec["frame_idx"]), [])
        dets = rec["dets"]
        n_frames += 1
        n_dets += len(dets)
        used = [False] * len(dets)
        for o in objs:
            hit = [i for i, d in enumerate(dets) if _overlaps(d, o["bbox"])]
            for i in hit:
                used[i] = True
            if o["kind"] == "victim":
                n_vic += 1
                if hit:
                    n_vic_hit += 1
                    tp_scores.append(max(dets[i][4] for i in hit))
            else:
                n_dis += 1
                n_dis_hit += int(bool(hit))
        for i, u in enumerate(used):
            if not u:
                n_clutter += 1
                clutter_scores.append(dets[i][4])
    return {"frames": n_frames, "detections": n_dets, "victim_views": n_vic, "victim_views_detected": n_vic_hit,
            "victim_view_recall": _r(n_vic_hit / n_vic, 4) if n_vic else None,
            "distractor_views": n_dis, "distractor_views_detected": n_dis_hit,
            "clutter_detections": n_clutter, "clutter_per_frame": _r(n_clutter / n_frames, 4) if n_frames else None,
            "victim_hit_score_median": _r(np.median(tp_scores), 4) if tp_scores else None,
            "clutter_score_median": _r(np.median(clutter_scores), 4) if clutter_scores else None,
            "rule": "victim view detected if a box has IoU >= 0.1 with its true box or its centre inside it"}


def score_run(run_dir, report_p: float = REPORT_P, radius_m: float | None = None, write: bool = True) -> dict:
    run_dir = Path(run_dir)
    truth = json.loads((run_dir / "truth" / "ground_truth.json").read_text())
    V = np.array([[v["x"], v["y"]] for v in truth["victims"]], float).reshape(-1, 2)
    D = np.array([[v["x"], v["y"]] for v in truth.get("distractors", [])], float).reshape(-1, 2)
    if radius_m is None:
        meta_p = run_dir / "meta.json"
        radius_m = 5.0
        if meta_p.exists():
            radius_m = float(json.loads(meta_p.read_text())["config"].get("victim_match_radius_m", 5.0))
    recs = _read_jsonl(run_dir / "tags.jsonl")
    tags = [r for r in recs if r.get("kind") == "tag"]
    fused = [r for r in recs if r.get("kind") == "fused"]
    final = next((r for r in recs if r.get("kind") == "final"), None)
    reported = [r for r in fused if r["confidence"] >= report_p]
    R = np.array([[r["x"], r["y"]] for r in reported], float).reshape(-1, 2)
    sv = score_victims(R, V, radius_m)

    # single-sighting geotag error (tags actually sent over the radio)
    gate = GEOTAG_GATE_FACTOR * radius_m
    sent = [r for r in tags if r.get("n_sends", 0) > 0]
    errs = []
    n_dis = n_clutter = 0
    for r in sent:
        g = r["tag"]
        dv = float(np.min(np.hypot(V[:, 0] - g["est_x"], V[:, 1] - g["est_y"]))) if len(V) else math.inf
        dd = float(np.min(np.hypot(D[:, 0] - g["est_x"], D[:, 1] - g["est_y"]))) if len(D) else math.inf
        if dv <= gate and dv <= dd:
            errs.append(dv)
        elif dd <= gate:
            n_dis += 1
        else:
            n_clutter += 1
    errs = np.array(errs, float)
    states = {}
    for r in reported:
        states[r["state"]] = states.get(r["state"], 0) + 1

    out = {
        "recall": _r(sv["recall"], 6), "precision": _r(sv["precision"], 6),
        "false_victim_rate": _r(sv["false_victim_rate"], 6), "duplicates": sv["duplicates"],
        "false_reports": sv["false_reports"], "matched": sv["matched"], "n_true": sv["n_true"],
        "n_reported": sv["n_reported"], "match_radius_m": radius_m, "report_p": report_p,
        "match_errors_m": [_r(e, 4) for e in sv["match_errors_m"]],
        "match_err_median_m": _r(np.median(sv["match_errors_m"]), 4) if sv["match_errors_m"] else None,
        "reported_by_state": dict(sorted(states.items())),
        "n_tracks": len(fused), "n_tags_produced": len(tags), "n_tags_sent": len(sent),
        "geotag_err_median_m": _r(np.median(errs), 4) if len(errs) else None,
        "geotag_err_p90_m": _r(np.percentile(errs, 90), 4) if len(errs) else None,
        "geotag_n_victim_tags": int(len(errs)), "geotag_n_distractor_tags": int(n_dis),
        "geotag_n_clutter_tags": int(n_clutter),
        "geotag_within_radius_frac": _r(float(np.mean(errs <= radius_m)), 4) if len(errs) else None,
        "geotag_gate_m": gate,
        "t_final": final["t"] if final else None,
    }
    det_p, fgt_p = run_dir / "detections.jsonl", run_dir / "truth" / "frames_gt.jsonl"
    if det_p.exists() and fgt_p.exists():
        out["detector_frames"] = frame_diagnostic(_read_jsonl(det_p), _read_jsonl(fgt_p))
    pinfo = run_dir / "perception.json"
    if pinfo.exists():
        out["perception"] = json.loads(pinfo.read_text())
    tp = run_dir / "perception_timing.json"
    if tp.exists():
        out["detector_timing_file"] = tp.name
        out["detector_frames_timed"] = json.loads(tp.read_text()).get("n_frames")
    out["label"] = "SIMULATION"
    if write:
        (run_dir / "score.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--report-p", type=float, default=REPORT_P)
    a = ap.parse_args(argv)
    print(json.dumps(score_run(a.run_dir, a.report_p), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
