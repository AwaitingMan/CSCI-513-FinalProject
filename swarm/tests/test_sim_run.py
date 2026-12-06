"""End-to-end simulator checks on short missions: schema, determinism, frames vs fast mode, faults, frames."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from swarm.interfaces import (SCOUT_IDS, TRACE_DT_S, FaultConfig, Frame, ScenarioConfig, trace_columns)
from swarm.sim.engine import SimOptions, run_scenario

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
HAVE_TILE = (REPO / "data" / "linz" / "BJ39_1000_3512.tiff").exists()


def _cfg(**kw):
    base = dict(seed=3, map_size="small", frames=False)
    base.update(kw)
    return ScenarioConfig(**base)


def _col(res, name):
    return res.trace[:, trace_columns().index(name)]


def test_trace_schema_and_grid(tmp_path):
    res = run_scenario(_cfg(), SimOptions(out_dir=str(tmp_path), t_end_s=40.0, quiet=True))
    header = (tmp_path / "trace.csv").read_text().splitlines()[0].split(",")
    assert header == trace_columns()
    t = res.trace[:, 0]
    assert t[0] == 0.0 and np.allclose(np.diff(t), TRACE_DT_S)
    assert np.isfinite(res.trace).all()
    # on the ground at t = 0: not alive, separation logged as 1000
    for s in ("s0s1", "s0c", "s2c"):
        assert _col(res, f"sep_{s}")[0] == 1000.0
    assert _col(res, "alive_s0")[0] == 0.0 and _col(res, "alive_s0")[-1] == 1.0
    assert (_col(res, "sep_s0s1") > 0).all()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["seed"] == 3 and "victims" not in json.dumps(meta["public_scenario"])
    for line in (tmp_path / "events.jsonl").read_text().splitlines():
        assert set(json.loads(line)) == {"t", "type", "actor", "details"}


def test_same_seed_same_trace_and_different_seed_differs(tmp_path):
    a = run_scenario(_cfg(), SimOptions(out_dir=str(tmp_path / "a"), t_end_s=60.0, quiet=True))
    b = run_scenario(_cfg(), SimOptions(out_dir=str(tmp_path / "b"), t_end_s=60.0, quiet=True))
    c = run_scenario(_cfg(seed=4), SimOptions(out_dir=str(tmp_path / "c"), t_end_s=60.0, quiet=True))
    h = [hashlib.sha256((tmp_path / k / "trace.csv").read_bytes()).hexdigest() for k in "abc"]
    assert h[0] == h[1] != h[2]


def test_trace_independent_of_pythonhashseed(tmp_path):
    hashes = []
    for hs in ("0", "12345"):
        out = tmp_path / f"h{hs}"
        env = dict(os.environ, PYTHONHASHSEED=hs)
        subprocess.run([PY, "-m", "swarm.sim.run", "--seed", "5", "--size", "small", "--no-frames", "--t-end", "30",
                        "--out", str(out)], cwd=REPO, env=env, check=True, capture_output=True)
        hashes.append(hashlib.sha256((out / "trace.csv").read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]


@pytest.mark.skipif(not HAVE_TILE, reason="LINZ tile not on disk")
def test_frames_mode_matches_fast_mode_and_frames_carry_no_truth(tmp_path):
    seen = []

    class Spy:
        def __init__(self, pub):
            from swarm.sim.builtin_controller import LawnmowerController
            self.inner = LawnmowerController(pub)

        def step(self, t, obs):
            for o in obs.values():
                seen.extend(o.frames)
            return self.inner.step(t, obs)

        def trace_signals(self):
            return self.inner.trace_signals()

        def done(self):
            return self.inner.done()

    fr = run_scenario(_cfg(frames=True), SimOptions(out_dir=str(tmp_path / "f"), t_end_s=25.0, quiet=True,
                                                    controller_factory=Spy))
    nf = run_scenario(_cfg(), SimOptions(out_dir=str(tmp_path / "n"), t_end_s=25.0, quiet=True))
    assert (tmp_path / "f" / "trace.csv").read_bytes() == (tmp_path / "n" / "trace.csv").read_bytes()
    assert seen, "no frames delivered"
    f, img = seen[-1]
    assert isinstance(f, Frame) and img.shape == (960, 1280, 3) and img.dtype == np.uint8
    assert {x.name for x in dataclasses.fields(Frame)} == {"scout_id", "frame_idx", "t", "image_path", "est_x", "est_y",
                                                           "est_z", "est_roll_rad", "est_pitch_rad", "est_yaw_rad", "camera"}
    # estimated pose is not the true pose (GNSS bias), but close to it
    gt = [json.loads(l) for l in (tmp_path / "f" / "truth" / "frames_gt.jsonl").read_text().splitlines()]
    g = next(x for x in gt if x["scout_id"] == f.scout_id and x["frame_idx"] == f.frame_idx)
    err = np.hypot(f.est_x - g["true_pose"][0], f.est_y - g["true_pose"][1])
    assert 1e-3 < err < 15.0
    # frame rate: 1 Hz per airborne scout, on schedule
    ts = sorted({fr_.t for fr_, _ in seen if fr_.scout_id == "s0"})
    assert np.allclose(np.diff(ts), 1.0)


def test_killed_scout_lands_and_stops_talking(tmp_path):
    cfg = _cfg(faults=FaultConfig(level="none", kill_scout="s1", kill_time_s=30.0))
    res = run_scenario(cfg, SimOptions(out_dir=str(tmp_path), t_end_s=80.0, quiet=True))
    t = res.trace[:, 0]
    k = int(np.searchsorted(t, 30.0))
    z = _col(res, "z_s1")
    assert z[k - 1] > 30.0 and z[-1] == 0.0
    assert _col(res, "truly_failed_s1")[k] == 1.0 and _col(res, "truly_failed_s1")[k - 1] == 0.0
    assert _col(res, "alive_s1")[k] == 0.0
    # once on the ground its separation entries are 1000
    land = int(np.argmax(z[k:] == 0.0)) + k
    assert (_col(res, "sep_s0s1")[land + 1:] == 1000.0).all()
    ev = [e.type for e in res.events]
    assert "scout_fail" in ev and "hb_timeout" in ev
    hb = next(e for e in res.events if e.type == "hb_timeout")
    assert hb.details["scout"] == "s1" and 30.0 < hb.t < 30.0 + 3.0 + 0.5
    assert _col(res, "declared_failed_s1")[-1] == 1.0 and _col(res, "fault_det")[-1] == 1.0


def test_silent_drift_keeps_flying(tmp_path):
    cfg = _cfg(faults=FaultConfig(level="none", kill_scout="s1", kill_time_s=30.0, silent_drift=True))
    res = run_scenario(cfg, SimOptions(out_dir=str(tmp_path), t_end_s=60.0, quiet=True))
    z = _col(res, "z_s1")
    assert z[-1] > 30.0 and _col(res, "truly_failed_s1")[-1] == 1.0 and _col(res, "alive_s1")[-1] == 0.0
    assert _col(res, "sep_s0s1")[-1] < 1000.0          # still counted for separation: it is physically airborne


def test_blackout_signals(tmp_path):
    cfg = _cfg(faults=FaultConfig(level="none", blackout_start_s=20.0, blackout_len_s=10.0))
    res = run_scenario(cfg, SimOptions(out_dir=str(tmp_path), t_end_s=50.0, quiet=True))
    t, b = res.trace[:, 0], _col(res, "blackout")
    assert b[(t >= 20.0) & (t < 29.95)].min() == 1.0 and b[t < 19.95].max() == 0.0 and b[t >= 30.0].max() == 0.0
    la = _col(res, "link_age_max")
    assert la[np.searchsorted(t, 29.9)] > 9.0 and la[-1] < 1.0
    sbe = _col(res, "since_blk_end")
    assert sbe[t < 29.95].max() == -1.0 and abs(sbe[-1] - (t[-1] - 30.0)) < 1e-6
    assert _col(res, "declared_failed_s0").max() == 0.0          # outage, not a failure
    ev = [e.type for e in res.events]
    assert "blackout_start" in ev and "blackout_end" in ev


def test_fault_presets_are_drawn_per_seed():
    from swarm.sim.faults import make_fault_schedule
    hi = make_fault_schedule(_cfg(faults=FaultConfig(level="high")))
    assert hi.loss == 0.30 and hi.blackout_len_s == 30.0 and hi.kill_scout in SCOUT_IDS and hi.kill_time_s > 0
    lo = make_fault_schedule(_cfg(faults=FaultConfig(level="low")))
    assert lo.loss == 0.10 and lo.kill_scout is None and lo.blackout_start_s is not None
    assert make_fault_schedule(_cfg(faults=FaultConfig(level="high"))) == hi


def test_public_scenario_reachability_and_truth_placement():
    from swarm.sim.scenario import NFZ, OBST, generate_public, reachable_cells
    from swarm.sim.truth import generate_truth
    cfg = _cfg(map_size="medium", n_nfz=3, obstacle_density=0.05)
    pub = generate_public(cfg)
    assert pub.cfg.n_victims == -1                                 # hidden from controllers
    assert len(pub.nfz) == 3 and (pub.grid == NFZ).any()
    assert abs((pub.grid == OBST).mean() - 0.05) < 0.01
    assert np.array_equal(pub.reachable, reachable_cells(pub.grid, pub.base_cell))
    gt = generate_truth(cfg, pub)
    assert len(gt.victims) == 20 and len(gt.distractors) == 20
    for v in gt.victims:
        assert pub.reachable[pub.cell_of(v.x, v.y)]
    xy = np.array([(v.x, v.y) for v in gt.victims])
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + np.eye(len(xy)) * 1e9
    assert d.min() >= 10.0
