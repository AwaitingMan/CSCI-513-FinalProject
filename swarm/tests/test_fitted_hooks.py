"""Fitted perception settings reach the missions (swarm.sim.run): confidence model, stand-in detector params and
measured pixel sigma, from explicit files or from [perception] + swarm/experiments/fitted, with the frozen-config
guard. Fixtures are the dev-model fit outputs in runs/fit_dev/out (copied to tmp dirs); they are inputs here, never
results. Short sensor-mode missions only. SIMULATION.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from swarm.interfaces import ScenarioConfig
from swarm.perception.calibration import PlattConfidence, load_model
from swarm.perception.geotag import load_sigma_px
from swarm.sim import run as simrun
from swarm.sim.engine import SimOptions

REPO = Path(__file__).resolve().parents[2]
DEV_FIT = REPO / "runs" / "fit_dev" / "out"
CONFIG = REPO / "swarm" / "experiments" / "config.toml"
NAMES = ("confidence_model.json", "sensor_model.json", "centre_pixel_error.json")

pytestmark = pytest.mark.skipif(not all((DEV_FIT / n).exists() for n in NAMES),
                                reason="dev fit outputs (runs/fit_dev/out) not present")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def fitted_dir(tmp_path) -> Path:
    d = tmp_path / "fitted"
    d.mkdir()
    for n in NAMES:
        shutil.copy(DEV_FIT / n, d / n)
    return d


def _perception_block(**over) -> dict:
    """[perception] values read from the fixture files themselves (nothing typed by hand)."""
    ce = json.loads((DEV_FIT / "centre_pixel_error.json").read_text())
    per = {"det_mode": ce["det_mode"], "sprite_mode": ce["sprite_mode"], "model": ce["model_path"],
           "model_sha256": ce["model_sha256"], "score_thr": ce["score_thr"], "camera_hz": ce["camera_hz"]}
    per.update(over)
    return per


def _config(tmp_path, frozen: bool, per: dict | None) -> Path:
    """Copy of the real config.toml with `frozen` set and its own [perception] table (if any) replaced."""
    import re
    txt = CONFIG.read_text()
    assert re.search(r"^frozen = (true|false)$", txt, re.M)
    txt = re.sub(r"^frozen = (true|false)$", f"frozen = {'true' if frozen else 'false'}", txt, count=1, flags=re.M)
    txt = re.sub(r"^\[perception\]\n(?:(?!\[).*\n)*", "", txt, flags=re.M)   # drop the real table up to the next one
    assert "[perception]" not in txt
    if per is not None:
        lines = ["", "[perception]"] + [f"{k} = {json.dumps(v)}" for k, v in per.items()]
        txt += "\n".join(lines) + "\n"
    p = tmp_path / "config.toml"
    p.write_text(txt)
    return p


# ---------------------------------------------------------------- loaders

def test_calibration_load_model_reads_fit_perception_format():
    from swarm.experiments.fit_perception import load_confidence
    m = load_model(DEV_FIT / "confidence_model.json")
    ref = load_confidence(DEV_FIT / "confidence_model.json")
    assert isinstance(m, PlattConfidence) and m == ref


def test_load_sigma_px(tmp_path):
    ce = json.loads((DEV_FIT / "centre_pixel_error.json").read_text())
    assert load_sigma_px(DEV_FIT / "centre_pixel_error.json") == pytest.approx(ce["sigma_px_per_axis_rms"])
    sm = json.loads((DEV_FIT / "sensor_model.json").read_text())       # nested block, same measurement
    assert load_sigma_px(DEV_FIT / "sensor_model.json") == pytest.approx(
        sm["centre_pixel_error"]["sigma_px_per_axis_rms"])
    bad = tmp_path / "ce.json"
    bad.write_text(json.dumps({"n": 0, "sigma_px_per_axis_rms": None}))
    with pytest.raises(ValueError):
        load_sigma_px(bad)


# ---------------------------------------------------------------- explicit files reach the run

def _short_sensor(out: Path, fitted=None):
    cfg = ScenarioConfig(seed=0, map_size="small", frames=False)
    opts = SimOptions(out_dir=str(out), quiet=True, save_frames=0, t_end_s=12.0)
    return simrun.run_mission(cfg, opts, perception="sensor", fitted=fitted)


def test_explicit_files_are_used_and_recorded(tmp_path):
    fp = simrun.load_fitted(DEV_FIT / "confidence_model.json", DEV_FIT / "sensor_model.json",
                            DEV_FIT / "centre_pixel_error.json")
    _, ctrl, _ = _short_sensor(tmp_path / "fit", fp)
    want_sigma = load_sigma_px(DEV_FIT / "centre_pixel_error.json")
    for s, perc in ctrl.perc.items():
        assert perc.trk.noise.sigma_px == pytest.approx(want_sigma)
        assert isinstance(perc.trk.confidence_model, PlattConfidence)
    meta = json.loads((tmp_path / "fit" / "meta.json").read_text())
    rec = meta["perception_fitted"]
    assert rec["placeholders"] == []
    for role, n in zip(("confidence_model", "sensor_model", "pixel_sigma"), NAMES):
        assert rec["files"][role]["sha256"] == _sha(DEV_FIT / n)
        assert rec["files"][role]["applied"] is True
    assert json.loads((tmp_path / "fit" / "perception.json").read_text())["perception_fitted"] == rec

    _, base, _ = _short_sensor(tmp_path / "base")
    for perc in base.perc.values():
        assert perc.trk.noise.sigma_px == 3.0
    rec0 = json.loads((tmp_path / "base" / "meta.json").read_text())["perception_fitted"]
    assert rec0["files"] == {} and len(rec0["placeholders"]) == 3


def test_cli_file_flags(tmp_path):
    out = tmp_path / "cli"
    rc = simrun.main(["--seed", "0", "--size", "small", "--no-frames", "--perception", "sensor", "--t-end", "8",
                      "--controller", simrun.COORD_FACTORY, "--out", str(out), "--no-score",
                      "--confidence-model", str(DEV_FIT / "confidence_model.json"),
                      "--sensor-model", str(DEV_FIT / "sensor_model.json"),
                      "--pixel-sigma-file", str(DEV_FIT / "centre_pixel_error.json")])
    assert rc == 0
    rec = json.loads((out / "meta.json").read_text())["perception_fitted"]
    assert set(rec["files"]) == {"confidence_model", "sensor_model", "pixel_sigma"}


# ---------------------------------------------------------------- config-driven guard

def test_frozen_config_with_matching_files_loads(tmp_path, fitted_dir):
    cp = _config(tmp_path, True, _perception_block())
    fp = simrun.fitted_from_config(cp, fitted_dir)
    assert fp.config_frozen is True and set(fp.files) == {"confidence_model", "sensor_model", "pixel_sigma"}
    assert fp.files["sensor_model"]["sha256"] == _sha(fitted_dir / "sensor_model.json")
    assert fp.sigma_px == pytest.approx(load_sigma_px(fitted_dir / "centre_pixel_error.json"))
    model = REPO / _perception_block()["model"]
    if model.exists() and _sha(model) == _perception_block()["model_sha256"]:
        simrun.fitted_from_config(cp, fitted_dir, model_used=model)


@pytest.mark.parametrize("name", NAMES)
def test_frozen_config_missing_file_fails(tmp_path, fitted_dir, name):
    (fitted_dir / name).unlink()
    cp = _config(tmp_path, True, _perception_block())
    with pytest.raises(simrun.FittedConfigError, match="missing fitted file"):
        simrun.fitted_from_config(cp, fitted_dir)


@pytest.mark.parametrize("frozen", [True, False])
def test_model_sha_mismatch_fails(tmp_path, fitted_dir, frozen):
    cp = _config(tmp_path, frozen, _perception_block(model_sha256="0" * 64))
    with pytest.raises(simrun.FittedConfigError, match="model_sha256"):
        simrun.fitted_from_config(cp, fitted_dir)


def test_frozen_config_setting_mismatch_fails(tmp_path, fitted_dir):
    other = "onepass" if _perception_block()["det_mode"] == "tiled" else "tiled"
    cp = _config(tmp_path, True, _perception_block(det_mode=other))
    with pytest.raises(simrun.FittedConfigError, match="det_mode"):
        simrun.fitted_from_config(cp, fitted_dir)


def test_frozen_config_wrong_model_file_fails(tmp_path, fitted_dir):
    fake = tmp_path / "other.onnx"
    fake.write_bytes(b"not the frozen model")
    cp = _config(tmp_path, True, _perception_block())
    with pytest.raises(simrun.FittedConfigError, match="sha256"):
        simrun.fitted_from_config(cp, fitted_dir, model_used=fake)


def test_frozen_config_missing_perception_key_fails(tmp_path, fitted_dir):
    per = _perception_block()
    per.pop("score_thr")
    cp = _config(tmp_path, True, per)
    with pytest.raises(simrun.FittedConfigError, match="lacks"):
        simrun.fitted_from_config(cp, fitted_dir)


def test_unfrozen_missing_files_fall_back_and_are_recorded(tmp_path):
    cp = _config(tmp_path, False, None)
    fp = simrun.fitted_from_config(cp, tmp_path / "empty")
    rec = fp.record("sensor")
    assert rec["files"] == {} and len(rec["placeholders"]) == 3 and rec["config_frozen"] is False


def test_runner_entry_reads_config_and_fails_loudly(tmp_path, fitted_dir, monkeypatch):
    cp = _config(tmp_path, True, _perception_block())
    monkeypatch.setenv("SWARM_EXPERIMENT_CONFIG", str(cp))
    monkeypatch.setenv("SWARM_FITTED_DIR", str(fitted_dir))
    for k in ("SWARM_MODEL", "SWARM_DET_MODE", "SWARM_SCORE_THR"):
        monkeypatch.delenv(k, raising=False)
    cfg = ScenarioConfig(seed=0, map_size="small", t_max_s=4.0, frames=False)    # stops by t_cap = 12 s
    out = tmp_path / "entry"
    simrun.run_config_sensor(cfg, out)
    meta = json.loads((out / "meta.json").read_text())
    rec = meta["perception_fitted"]
    assert rec["config_frozen"] is True and rec["placeholders"] == []
    assert rec["files"]["sensor_model"]["sha256"] == _sha(fitted_dir / "sensor_model.json")
    assert rec["settings"]["model_sha256"] == _perception_block()["model_sha256"]
    assert meta["config"]["camera"]["rate_hz"] == pytest.approx(float(_perception_block()["camera_hz"]))

    simrun.run_config_sensor.preflight(str(cp))
    (fitted_dir / "confidence_model.json").unlink()
    with pytest.raises(simrun.FittedConfigError):
        simrun.run_config_sensor.preflight(str(cp))
    with pytest.raises(simrun.FittedConfigError):
        simrun.run_config_sensor(cfg, tmp_path / "entry2")
    assert not (tmp_path / "entry2" / "trace.csv").exists()


def test_cli_fitted_flag_conflicts_and_guard(tmp_path, fitted_dir, monkeypatch):
    cp = _config(tmp_path, True, _perception_block())
    monkeypatch.setenv("SWARM_EXPERIMENT_CONFIG", str(cp))
    monkeypatch.setenv("SWARM_FITTED_DIR", str(fitted_dir))
    base = ["--seed", "0", "--size", "small", "--no-frames", "--perception", "sensor", "--t-end", "5",
            "--controller", simrun.COORD_FACTORY, "--no-score", "--fitted"]
    with pytest.raises(SystemExit):
        simrun.main(base + ["--out", str(tmp_path / "x"), "--det-mode", "tiled"])
    rc = simrun.main(base + ["--out", str(tmp_path / "ok")])
    assert rc == 0
    rec = json.loads((tmp_path / "ok" / "meta.json").read_text())["perception_fitted"]
    assert rec["source"].startswith("config:") and rec["placeholders"] == []
    (fitted_dir / "sensor_model.json").unlink()
    with pytest.raises(SystemExit) as e:
        simrun.main(base + ["--out", str(tmp_path / "bad")])
    assert e.value.code == 2
