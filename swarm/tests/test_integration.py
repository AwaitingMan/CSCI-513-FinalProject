"""Integration: sim frames -> perception (ONNX detector or stand-in) -> tracker -> radio -> coordinator -> score.

Short missions only (t_end), so the file runs in well under a minute. Everything here is SIMULATION.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from swarm.interfaces import Detection, FaultConfig, Frame, ScenarioConfig
from swarm.perception.tracker import LookTracker
from swarm.sim.engine import SimOptions
from swarm.sim.run import DEFAULT_MODEL, TruthTap, run_mission

from .test_sim_truth_isolation import TRUTH, _chain, _module_file, reachable_modules

SWARM = Path(__file__).resolve().parents[1]
OUT_FILES = ("trace.csv", "detections.jsonl", "tags.jsonl", "score.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- tracker: max_look_s and flush hooks

def _hover_frames(n, t0=0.0):
    for i in range(n):
        yield Frame("s0", i, t0 + i, None, 0, 0, 25, 0, 0, 0), [Detection(i, 630, 470, 650, 490, 0.9)]


def test_max_look_closes_a_hovering_look():
    tr = LookTracker("s0", max_look_s=10.0)
    tags = []
    for f, d in _hover_frames(25):
        tags += tr.update(f, d)
    assert len(tags) == 2                                  # closed at t = 10 and t = 21 (new look starts after close)
    assert all(g.t_last - g.t_first <= 10.0 for g in tags)
    tags += tr.flush()
    assert len(tags) == 3 and tr.n_open == 0


def test_no_cap_keeps_one_look_until_flush():
    tr = LookTracker("s0", max_look_s=None)
    tags = []
    for f, d in _hover_frames(25):
        tags += tr.update(f, d)
    assert tags == [] and tr.n_open == 1
    assert len(tr.flush()) == 1


def test_close_stale_without_frames():
    tr = LookTracker("s0")
    tr.update(Frame("s0", 0, 0.0, None, 0, 0, 40, 0, 0, 0), [Detection(0, 630, 470, 650, 490, 0.9)])
    assert tr.close_stale(2.9) == [] and tr.n_open == 1
    assert len(tr.close_stale(3.1)) == 1 and tr.n_open == 0


# ---------------------------------------------------------------- truth isolation for coordination

def test_coordination_cannot_import_ground_truth():
    files = sorted((SWARM / "coordination").rglob("*.py"))
    seen = reachable_modules(files)
    assert TRUTH not in seen, f"coordination reaches ground truth via: {' -> '.join(_chain(seen, TRUTH))}"


def test_score_module_is_not_imported_by_perception_or_coordination():
    files = sorted((SWARM / "coordination").rglob("*.py")) + sorted((SWARM / "perception").rglob("*.py"))
    assert "swarm.experiments.score" not in reachable_modules(files)
    assert _module_file("swarm.experiments.score") is not None


# ---------------------------------------------------------------- scorer on a synthetic run directory

def _fake_run(tmp: Path, victims, distractors, fused, tags):
    (tmp / "truth").mkdir(parents=True)
    (tmp / "truth" / "ground_truth.json").write_text(json.dumps({
        "victims": [{"obj_id": f"v{i}", "x": x, "y": y} for i, (x, y) in enumerate(victims)],
        "distractors": [{"obj_id": f"d{i}", "x": x, "y": y} for i, (x, y) in enumerate(distractors)]}))
    (tmp / "meta.json").write_text(json.dumps({"config": {"victim_match_radius_m": 5.0}}))
    with open(tmp / "tags.jsonl", "w") as f:
        for i, (x, y) in enumerate(tags):
            f.write(json.dumps({"kind": "tag", "n_sends": 5, "t_produced": float(i),
                                "tag": {"tag_id": f"s0-{i}", "est_x": x, "est_y": y}}) + "\n")
        f.write(json.dumps({"kind": "final", "t": 100.0}) + "\n")
        for i, (x, y, c) in enumerate(fused):
            f.write(json.dumps({"kind": "fused", "track_id": f"T{i}", "x": x, "y": y, "confidence": c,
                                "state": "CONFIRMED" if c >= 0.85 else "TENTATIVE"}) + "\n")


def test_scorer_counts(tmp_path):
    from swarm.experiments.score import score_run
    victims = [(0, 0), (20, 0), (40, 0)]
    fused = [(1, 0, 0.9), (2, 1, 0.6), (21, 0, 0.7), (100, 100, 0.95), (40, 0, 0.3)]   # last one below report_p
    tags = [(3, 4), (20, 2), (60, 1), (80.5, 0)]            # errors 5, 2; one clutter; one next to a distractor
    _fake_run(tmp_path, victims, [(80, 0)], fused, tags)
    sc = score_run(tmp_path)
    assert (sc["n_true"], sc["n_reported"], sc["matched"]) == (3, 4, 2)
    assert sc["duplicates"] == 1 and sc["false_reports"] == 1
    assert sc["recall"] == pytest.approx(2 / 3, abs=1e-6) and sc["precision"] == pytest.approx(0.5)
    assert sc["false_victim_rate"] == pytest.approx(0.5)
    assert sc["geotag_n_victim_tags"] == 2 and sc["geotag_n_clutter_tags"] == 1
    assert sc["geotag_n_distractor_tags"] == 1
    assert sc["geotag_err_median_m"] == pytest.approx(3.5)
    assert json.loads((tmp_path / "score.json").read_text()) == sc


# ---------------------------------------------------------------- sensor (stand-in) end to end

def _sensor_run(out: Path, t_end=160.0, tap=None):
    cfg = ScenarioConfig(seed=0, map_size="small", frames=False, faults=FaultConfig(level="high"))
    opts = SimOptions(out_dir=str(out), quiet=True, save_frames=0, t_end_s=t_end)
    return run_mission(cfg, opts, perception="sensor", tap=tap)


def test_sensor_mission_end_to_end_and_tap(tmp_path):
    tap = TruthTap(keep=True)
    res, ctrl, sc = _sensor_run(tmp_path / "a", tap=tap)
    out = tmp_path / "a"
    for f in OUT_FILES + ("perception_timing.json", "perception.json"):
        assert (out / f).exists(), f
    # the tap fed the TRUE pose of every frame (guards against engine changes breaking the wrapper)
    gt = {(g["scout_id"], g["frame_idx"]): g["true_pose"] for g in _jsonl(out / "truth" / "frames_gt.jsonl")}
    assert len(gt) == res.frames_seen == len(tap.kept) > 0
    for k, pose in gt.items():
        assert np.allclose(np.round(tap.kept[k], 4), pose, atol=1e-4), k
    assert tap.poses == {}                                 # every recorded pose was consumed by perception
    dets = _jsonl(out / "detections.jsonl")
    assert len(dets) == res.frames_seen
    recs = _jsonl(out / "tags.jsonl")
    kinds = [r["kind"] for r in recs]
    assert "final" in kinds and kinds.count("tag") == sc["n_tags_produced"] > 0
    assert sc["n_true"] == 20 and sc["label"] == "SIMULATION"
    for k in ("recall", "precision", "false_victim_rate", "matched", "n_true", "n_reported", "geotag_err_median_m",
              "duplicates", "geotag_err_p90_m"):
        assert k in sc
    # engine names restored after the run
    from swarm.sim import camera, engine
    from swarm.interfaces import Frame as F
    assert engine.camlib is camera and engine.Frame is F


def test_sensor_mission_deterministic(tmp_path):
    _sensor_run(tmp_path / "a", t_end=120.0)
    _sensor_run(tmp_path / "b", t_end=120.0)
    for f in OUT_FILES:
        assert _sha(tmp_path / "a" / f) == _sha(tmp_path / "b" / f), f


# ---------------------------------------------------------------- ONNX detector end to end (dev COCO model)

@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="dev ONNX model not present")
def test_onnx_mission_end_to_end_deterministic(tmp_path):
    cfg = ScenarioConfig(seed=0, map_size="small", frames=True, faults=FaultConfig(level="high"))
    for name in ("a", "b"):
        opts = SimOptions(out_dir=str(tmp_path / name), quiet=True, save_frames=0, t_end_s=14.0)
        res, ctrl, sc = run_mission(cfg, opts, perception="onnx", det_threads=2)
    out = tmp_path / "a"
    dets = _jsonl(out / "detections.jsonl")
    assert len(dets) == res.frames_seen > 0                 # every frame went through the detector
    assert {d["scout_id"] for d in dets} == {"s0", "s1", "s2"}
    assert all(set(d) == {"scout_id", "frame_idx", "t", "dets"} for d in dets)
    assert json.loads((out / "perception.json").read_text())["perception"] == "onnx"
    for f in OUT_FILES:
        assert _sha(tmp_path / "a" / f) == _sha(tmp_path / "b" / f), f
