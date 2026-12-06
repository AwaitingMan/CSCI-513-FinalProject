import json
import math

from swarm.interfaces import (CameraSpec, NoiseProfile, ScenarioConfig, Status, Tag, Telemetry,
                              DRONE_IDS, SCOUT_IDS, to_json, trace_columns)


def test_camera_numbers_match_plan():
    c = CameraSpec()
    f = (c.width_px / 2) / math.tan(math.radians(c.hfov_deg / 2))
    assert abs(f - 1057) < 1
    gsd_cm = c.survey_alt_m / f * 100
    assert abs(gsd_cm - 3.78) < 0.01
    assert abs(c.width_px * gsd_cm / 100 - 48.4) < 0.5


def test_decision_defaults():
    s = ScenarioConfig(seed=0)
    assert s.n_scouts == 3 and len(SCOUT_IDS) == 3 and len(DRONE_IDS) == 4
    assert abs(NoiseProfile().gnss_sigma_xy_m - 2.123) < 0.01
    assert s.victim_match_radius_m == 5.0
    assert s.camera.rate_hz == 1.0


def test_trace_columns_unique_and_complete():
    cols = trace_columns()
    assert len(cols) == len(set(cols))
    for d in DRONE_IDS:
        assert f"x_{d}" in cols and f"alive_{d}" in cols
    assert "sep_s0s1" in cols and "declared_failed_s2" in cols


def test_messages_serialise():
    t = Tag("s0-1", "s0", 1.0, 2.0, 10.0, 20.0, 4.0, 0.0, 4.0, 0.9, 3, 4)
    assert json.loads(to_json(t))["est_x"] == 10.0
    m = Telemetry("s1", 0.2, 1, 0, 0, 40, 0, 0, 0, Status.SWEEP, None, 0)
    assert json.loads(to_json(m))["status"] == "SWEEP"
    assert json.loads(to_json(ScenarioConfig(seed=3)))["camera"]["hfov_deg"] == 62.4
