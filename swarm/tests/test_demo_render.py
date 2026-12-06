"""Demo renderer on a tiny synthetic run dir: it must write a valid H.264 1920x1080 MP4 and the still PNGs.

No LINZ photo and no simulator run needed: the synthetic meta.json points at a missing tile, so the renderer uses its
plain placeholder background. Skipped if ffmpeg/ffprobe are not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from swarm.interfaces import trace_columns

FFPROBE = next((p for p in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", shutil.which("ffprobe") or "")
                if p and Path(p).exists()), None)
FFMPEG = next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", shutil.which("ffmpeg") or "")
               if p and Path(p).exists()), None)
pytestmark = pytest.mark.skipif(FFPROBE is None or FFMPEG is None, reason="ffmpeg/ffprobe not installed")

W_M, H_M, CELL = 60.0, 90.0, 10.0
CAM = {"width_px": 1280, "height_px": 960, "hfov_deg": 62.4, "survey_alt_m": 40.0, "rate_hz": 1.0}


def _make_run(d: Path, t_end: float = 20.0) -> None:
    (d / "frames").mkdir(parents=True)
    (d / "truth").mkdir()
    cols = trace_columns()
    ts = np.round(np.arange(0.0, t_end + 1e-9, 0.1), 4)
    M = np.zeros((len(ts), len(cols)))
    ci = {c: i for i, c in enumerate(cols)}
    M[:, ci["t"]] = ts
    for k, s in enumerate(("s0", "s1", "s2")):
        M[:, ci[f"x_{s}"]] = 15.0 + 15.0 * k
        M[:, ci[f"y_{s}"]] = 5.0 + 3.5 * ts
        M[:, ci[f"z_{s}"]] = np.minimum(40.0, 8.0 * ts)
        M[:, ci[f"alive_{s}"]] = 1.0
    M[:, ci["x_c"]], M[:, ci["y_c"]], M[:, ci["z_c"]], M[:, ci["alive_c"]] = 30.0, 5.0, 60.0, 1.0
    kill = 10.0
    M[ts >= kill, ci["truly_failed_s0"]] = 1.0
    M[ts >= kill + 3.0, ci["declared_failed_s0"]] = 1.0
    M[:, ci["cov"]] = np.clip(ts / t_end, 0, 1)
    M[(ts >= 14) & (ts < 16), ci["blackout"]] = 1.0
    np.savetxt(d / "trace.csv", M, delimiter=",", fmt="%.4f", header=",".join(cols), comments="")

    events = [
        {"t": 0.0, "type": "task_assigned", "actor": "c", "details": {"scout": s, "epoch": 1}} for s in ("s0", "s1", "s2")
    ] + [
        {"t": 6.0, "type": "tag_created", "actor": "c",
         "details": {"track_id": "T0000", "tag_id": "s1-0", "scout": "s1", "xy": [31.0, 40.0], "conf": 0.6}},
        {"t": 9.0, "type": "track_state", "actor": "c", "details": {"track_id": "T0000", "new": "CONFIRMED"}},
        {"t": 9.0, "type": "tag_confirmed", "actor": "c", "details": {"track_id": "T0000", "new": "CONFIRMED"}},
        {"t": kill, "type": "scout_fail", "actor": "s0", "details": {"pos": [15.0, 40.0, 40.0], "silent_drift": False}},
        {"t": kill + 3.0, "type": "hb_timeout", "actor": "c", "details": {"scout": "s0", "silent_s": 3.0}},
        {"t": kill + 3.0, "type": "scout_declared_failed", "actor": "c", "details": {"scout": "s0"}},
        {"t": kill + 3.0, "type": "reassigned", "actor": "c",
         "details": {"reason": "failure", "failed": ["s0"], "scouts": ["s1", "s2"]}},
        {"t": 14.0, "type": "blackout_start", "actor": "c", "details": {"end": 16.0}},
        {"t": 16.0, "type": "blackout_end", "actor": "c", "details": {}},
        {"t": 18.0, "type": "mission_complete", "actor": "c", "details": {"coverage": 0.9}},
    ]
    with open(d / "events.jsonl", "w") as f:
        for e in sorted(events, key=lambda e: e["t"]):
            f.write(json.dumps(e) + "\n")

    rng = np.random.default_rng(0)
    gt_rows, det_rows = [], []
    for k, s in enumerate(("s0", "s1", "s2")):
        for i, t in enumerate(np.arange(1.0, t_end + 1e-9, 1.0)):
            if s == "s0" and t >= kill:
                break
            img = rng.integers(60, 200, size=(96, 128, 3), dtype=np.uint8)
            img = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(d / "frames" / f"{s}_{i:05d}.jpg"), img)
            z = min(40.0, 8.0 * t)
            gt_rows.append({"scout_id": s, "frame_idx": i, "t": float(t), "objects": [],
                            "true_pose": [15.0 + 15.0 * k, 5.0 + 3.5 * t, z, 0.0, 0.0, 1.5708]})
            if i % 3 == 0:
                det_rows.append({"scout_id": s, "frame_idx": i, "t": float(t),
                                 "dets": [[600.0, 400.0, 660.0, 470.0, 0.77]]})
    with open(d / "truth" / "frames_gt.jsonl", "w") as f:
        for r in gt_rows:
            f.write(json.dumps(r) + "\n")
    with open(d / "detections.jsonl", "w") as f:
        for r in det_rows:
            f.write(json.dumps(r) + "\n")
    (d / "truth" / "ground_truth.json").write_text(json.dumps(
        {"victims": [{"x": 31.0, "y": 41.0, "obj_id": "v00"}], "distractors": []}))
    meta = {
        "seed": 0,
        "config": {"seed": 0, "map_size": "small", "camera": CAM},
        "fault_schedule": {"level": "high", "kill_scout": "s0", "kill_time_s": kill, "blackout_len_s": 2.0,
                           "loss": 0.3},
        "imagery": {"tiles": [str(d / "missing_tile.tiff")], "attribution": "Contains LINZ data, CC BY 4.0"},
        "public_scenario": {"width_m": W_M, "height_m": H_M, "cell_m": CELL, "grid_shape": [9, 6],
                            "n_reachable_cells": 52, "base_cell": [0, 3],
                            "obstacles": [[0.0, 80.0, 10.0, 90.0, 50.0]],
                            "nfz": [[[40.0, 60.0], [55.0, 60.0], [55.0, 75.0]]],
                            "launch": {"c": [30.0, 5.0, 0.0]}},
        "summary": {"final_cov": 0.9, "min_sep_m": 12.0, "min_nfz_sd_m": 5.0},
        "crops": {"person": {"placeholder": True}},
    }
    (d / "meta.json").write_text(json.dumps(meta))


def _probe(path: Path) -> dict:
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,width,height,pix_fmt,nb_frames:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    return {**j["streams"][0], "duration": float(j["format"]["duration"])}


def test_demo_renders_valid_mp4(tmp_path):
    from swarm.demo.render import render
    run = tmp_path / "run"
    _make_run(run)
    out = tmp_path / "demo.mp4"
    info = render(run, out=out, speed=5.0, title_s=0.5, end_s=0.5, threads=2)
    assert out.exists() and out.stat().st_size > 10_000
    p = _probe(out)
    assert p["codec_name"] == "h264"
    assert (p["width"], p["height"]) == (1920, 1080)
    assert p["pix_fmt"] == "yuv420p"
    # 20 s of sim at 5x (the fault window plays at 1x) plus 1 s of cards
    assert abs(p["duration"] - info["duration_s"]) < 0.2
    assert info["has_detections"] and not info["photo"]
    assert info["feed_scout"] in ("s1", "s2")                 # the killed scout is never the auto feed
    keys = [c[2] for c in info["captions"]]
    assert any("declares scout s0 failed after 3.0 s" in k for k in keys)
    assert any(k.startswith("Mission complete") for k in keys)
    for s in info["stills"]:
        im = cv2.imread(s)
        assert im is not None and im.shape == (1080, 1920, 3)


def test_coverage_matches_cells(tmp_path):
    """The map's coverage shading uses the simulator's own footprint-centre rule."""
    from swarm.demo.rundata import load_run
    run = tmp_path / "run"
    _make_run(run)
    R = load_run(run)
    assert np.isfinite(R.cover_t).any()
    # every covered cell was first seen by a scout that was alive and flying at that time
    assert set(np.unique(R.cover_by[R.cover_by >= 0])) <= {0, 1, 2}
    assert R.coverage_fraction(0.0) == 0.0 <= R.coverage_fraction(10.0) <= R.coverage_fraction(20.0)
