"""S5 fit code (swarm.experiments.fit_perception) on small synthetic match sets: no missions, no detector."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from swarm.experiments import fit_perception as fp
from swarm.perception.calibration import HeldOutSeedError, PlattConfidence
from swarm.perception.sensor_model import MeasuredDetectorParams

TUNING = [0, 1, 2, 3, 4]
HELD = [1001, 1002, 1003, 1004, 1005]
W, H = 1280.0, 960.0


def _box(cx, cy, w=40.0, h=20.0):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _synthetic_frames(n_frames=400, recall=0.6, fp_rate=0.5, sigma=2.0, seed=0, run="r"):
    """One victim and one distractor per frame at random in-margin places; detections from a known generator."""
    rng = np.random.default_rng(seed)
    dets, gt = [], []
    for i in range(n_frames):
        vx, vy = rng.uniform(100, W - 100), rng.uniform(100, H - 100)
        dx_, dy_ = rng.uniform(100, W - 100), rng.uniform(100, H - 100)
        objs = [{"kind": "victim", "bbox": _box(vx, vy), "center_px": [vx, vy]},
                {"kind": "distractor", "bbox": _box(dx_, dy_), "center_px": [dx_, dy_]}]
        d = []
        if rng.random() < recall:
            c = np.array([vx, vy]) + rng.normal(0, sigma, 2)
            d.append(_box(*c) + [float(rng.uniform(0.4, 0.9))])
        for _ in range(rng.poisson(fp_rate)):
            # clutter far from both objects
            d.append(_box(rng.uniform(0, 60), rng.uniform(0, 60)) + [float(rng.uniform(0.25, 0.5))])
        gt.append({"run": run, "scout_id": "s0", "frame_idx": i, "objects": objs})
        dets.append({"run": run, "scout_id": "s0", "frame_idx": i, "dets": d})
    return dets, gt


def _synthetic_looks(n, seed):
    rng = np.random.default_rng(seed)
    looks, y = [], []
    for _ in range(n):
        real = rng.random() < 0.4
        nv = int(rng.integers(2, 7))
        nh = int(rng.binomial(nv, 0.85 if real else 0.35)) or 1
        s = float(np.clip(rng.beta(6, 2) if real else rng.beta(2.5, 3), 0.01, 0.99))
        looks.append({"n_hits": nh, "n_frames_in_view": nv, "mean_score": s, "max_score": min(s + 0.05, 1.0),
                      "est_x": 0.0, "est_y": 0.0})
        y.append(int(real))
    return looks, y


def _data(seeds=(0, 1)):
    looks, labels, ev_seeds, dets, gt, runs, metas = [], [], [], [], [], [], []
    for k, s in enumerate(seeds):
        lk, y = _synthetic_looks(300, s)
        looks += lk
        labels += y
        ev_seeds += [s] * len(lk)
        d, g = _synthetic_frames(200, seed=10 + k, run=f"r{s}")
        dets += d
        gt += g
        runs.append({"dir": f"r{s}", "seed": s, "map_size": "small", "n_looks": len(lk), "n_frames": 200,
                     "det_median_ms": 10.0, "det_mean_ms": 11.0, "load_avg_1m_start": 1.0, "load_avg_1m_end": 1.0})
        metas.append({"seed": s, "git_hash": "abc", "config": {"camera": {"width_px": W, "height_px": H}},
                      "crops": {"person": {"placeholder": False, "source": "directory", "n": 10}}})
    return {"looks": looks, "seeds": ev_seeds, "labels": labels, "detections": dets, "frames_gt": gt, "runs": runs,
            "metas": metas, "radius_m": 5.0, "width_px": W, "height_px": H}


SETTINGS = {"model": "models/heridal.onnx", "model_sha256": "f" * 64, "det_mode": "tiled", "sprite_mode": "baked",
            "score_thr": 0.25, "camera_hz": 1.0, "det_threads": 4, "t_end_s": None}
CFG = {"seeds": {"tuning": TUNING, "held_out": HELD}, "_sha256": "c" * 64}


# ------------------------------------------------------------------ matching

def test_match_frame_one_to_one_and_margin():
    objs = [{"kind": "victim", "bbox": _box(100, 100), "center_px": [100, 100]},
            {"kind": "victim", "bbox": _box(10, 500), "center_px": [10, 500]},         # inside the 20 px margin
            {"kind": "distractor", "bbox": _box(600, 600), "center_px": [600, 600]}]
    dets = [_box(103, 98) + [0.8], _box(101, 101) + [0.6],    # two boxes on victim 0: one pairs, one is clutter
            _box(600, 601) + [0.5], _box(900, 100) + [0.3]]
    m = fp.match_frame(dets, objs, W, H, 20.0)
    v0, v1 = m["victims"]
    assert v0["hit"] and v0["in_margin"] and v0["score"] == 0.6 and (v0["dx"], v0["dy"]) == (1.0, 1.0)
    assert not v1["in_margin"] and not v1["hit"]
    assert m["distractor_views"] == 1 and m["distractor_hits"] == 1
    assert sorted(m["clutter_scores"]) == [0.3, 0.8]


def test_frame_stats_recover_generator():
    dets, gt = _synthetic_frames(2000, recall=0.6, fp_rate=0.5, sigma=2.0, seed=3)
    acc = fp.frame_stats(dets, gt, W, H, 20.0)
    s = fp.summarize_frames(acc)
    assert s["frames"] == 2000 and s["victim_views_in_margin"] == 2000
    assert abs(s["frame_recall"] - 0.6) < 0.04
    assert abs(s["clutter_per_frame"] - 0.5) < 0.05
    assert s["distractor_views_detected"] == 0
    assert s["frame_precision"] == pytest.approx(s["victim_detections"] / s["detections"], abs=1e-4)
    ce = fp.centre_error(acc)
    assert abs(ce["sigma_px_per_axis_rms"] - 2.0) < 0.15
    assert sum(r["victim_views"] for r in s["recall_by_box_size"]) == 2000


def test_fit_sensor_fitted_and_truncation_corrected():
    dets, gt = _synthetic_frames(1500, recall=0.6, fp_rate=0.5, sigma=2.0, seed=4)
    acc = fp.frame_stats(dets, gt, W, H, 20.0)
    p, notes = fp.fit_sensor(acc, 0.25, "synthetic")
    assert p.status == "FITTED:synthetic" and p.score_threshold == 0.25
    raw = notes["measured_before_truncation_correction"]
    assert abs(raw["recall"] - 0.6) < 0.05
    assert p.recall == pytest.approx(min(1.0, raw["recall"] / notes["beta_mass_above_threshold"]["tp"]), rel=1e-4)
    assert p.recall >= raw["recall"] and p.fp_per_frame >= raw["fp_per_frame"]
    assert abs(p.pixel_sigma - 2.0) < 0.15
    assert "distractor_score_ab" in notes["carried_from_defaults"]       # no distractor hits in this generator
    assert set(notes["fitted_fields"]) >= {"recall", "fp_per_frame", "pixel_sigma", "tp_score_ab", "fp_score_ab"}


# ------------------------------------------------------------------ seeds

def test_check_tuning_only_refuses_heldout_and_unknown():
    assert fp.check_tuning_only([1, 0, 1], TUNING, HELD) == [0, 1]
    with pytest.raises(HeldOutSeedError):
        fp.check_tuning_only([0, 1001], TUNING, HELD)
    with pytest.raises(HeldOutSeedError):
        fp.check_tuning_only([7], TUNING, HELD)
    with pytest.raises(HeldOutSeedError):
        fp.check_tuning_only([], TUNING, HELD)


def test_write_fits_refuses_heldout_looks(tmp_path):
    data = _data()
    data["seeds"][0] = 1003                       # one look from a held-out seed slipped in
    with pytest.raises(HeldOutSeedError):
        fp.write_fits(tmp_path, SETTINGS, data, CFG, "test")


def test_load_runs_refuses_heldout_run_dir(tmp_path):
    d = tmp_path / "small_none_s1001"
    (d / "truth").mkdir(parents=True)
    (d / "fit_run.json").write_text(json.dumps({"seed": 1001, "map_size": "small"}))
    (d / "meta.json").write_text(json.dumps({"seed": 1001, "config": {}}))
    with pytest.raises(HeldOutSeedError):
        fp.load_runs([d], TUNING, HELD)


def test_main_refuses_heldout_seed_and_dev_model_into_fitted(tmp_path):
    dev = str(fp.DEV_DIR / "yolo11n.onnx")
    with pytest.raises(HeldOutSeedError):
        fp.main(["--model", dev, "--out", str(tmp_path), "--seeds", "0,1001"])
    if not Path(dev).exists():
        pytest.skip("dev model not on disk")
    with pytest.raises(SystemExit):
        fp.main(["--model", dev, "--out", str(fp.FITTED_DIR), "--seeds", "0"])
    assert fp.is_dev_model(dev) and not fp.is_dev_model(tmp_path / "m.onnx")


def test_reuse_refuses_other_settings(tmp_path):
    d = tmp_path / "run"
    (d / "truth").mkdir(parents=True)
    for f in ("looks.jsonl", "detections.jsonl", "truth/frames_gt.jsonl", "truth/ground_truth.json", "meta.json"):
        (d / f).write_text("")
    want = fp._fit_run_record(SETTINGS, 0, "small")
    (d / "fit_run.json").write_text(json.dumps(want))
    assert fp.run_is_reusable(d, want)
    with pytest.raises(ValueError):
        fp.run_is_reusable(d, dict(want, det_mode="onepass"))
    assert not fp.run_is_reusable(tmp_path / "missing", want)


# ------------------------------------------------------------------ outputs vs the S5 done check

def _verify_plan():
    p = Path(__file__).resolve().parents[2] / "scripts" / "verify_plan.py"
    spec = importlib.util.spec_from_file_location("verify_plan_for_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_outputs_pass_s5_fitted_file_checks_and_load_back(tmp_path):
    out = tmp_path / "swarm" / "experiments" / "fitted"
    res = fp.write_fits(out, SETTINGS, _data(), CFG, fp.SIM_LABEL)
    for name in ("confidence_model.json", "sensor_model.json", "centre_pixel_error.json", "reliability.png"):
        assert (out / name).exists()
    for name in ("confidence_model.json", "sensor_model.json"):
        d = json.loads((out / name).read_text())
        for k in ("seeds", "model_path", "model_sha256", "det_mode", "sprite_mode"):
            assert k in d, (name, k)
        assert d["seeds"] == [0, 1]
        assert "PLACEHOLDER" not in json.dumps(d).upper()
    c = res["confidence"]
    assert c["reliability_predictions"] == "leave-one-seed-out"
    assert c["brier"]["fitted_leave-one-seed-out"] < c["brier"]["uncalibrated_baseline"]

    vp = _verify_plan()
    vp.ROOT = tmp_path                              # run the real s5_freeze against the temp tree
    (tmp_path / "swarm" / "experiments" / "config.toml").write_text(
        'frozen = false\n[seeds]\ntuning = [0, 1, 2, 3, 4]\nheld_out = [1001, 1002, 1003, 1004, 1005]\n')
    chk = vp.Check()
    vp.s5_freeze(chk)
    # per file: exists + fitted on tuning seeds only + not placeholder defaults
    fitted_items = [(ok, msg) for ok, msg in chk.items if "confidence_model.json" in msg or "sensor_model.json" in msg]
    assert len(fitted_items) == 6 and all(ok for ok, _ in fitted_items), fitted_items

    m = fp.load_confidence(out / "confidence_model.json")
    assert isinstance(m, PlattConfidence) and m.fit_seeds == [0, 1] and m.heldout_seeds_declared == HELD
    p = fp.load_sensor_params(out / "sensor_model.json")
    assert isinstance(p, MeasuredDetectorParams) and p.status.startswith("FITTED:")
    assert isinstance(p.tp_score_ab, tuple) and math.isfinite(p.recall)


def test_dev_label_is_kept_in_outputs(tmp_path):
    fp.write_fits(tmp_path, SETTINGS, _data(), CFG, fp.DEV_LABEL)
    assert json.loads((tmp_path / "confidence_model.json").read_text())["label"] == fp.DEV_LABEL
    assert json.loads((tmp_path / "sensor_model.json").read_text())["label"] == fp.DEV_LABEL
