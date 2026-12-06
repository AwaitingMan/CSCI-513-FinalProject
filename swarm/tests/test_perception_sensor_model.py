import numpy as np

from swarm.interfaces import CameraSpec
from swarm.perception.sensor_model import MeasuredDetectorModel, MeasuredDetectorParams, fit_from_matches

POSE = (0.0, 0.0, 40.0, 0.0, 0.0, 0.0)


def test_defaults_are_marked_placeholder():
    assert MeasuredDetectorParams().status == "PLACEHOLDER_DEFAULTS"


def test_recall_fp_rate_and_box_size():
    m = MeasuredDetectorModel(MeasuredDetectorParams(score_threshold=0.0))
    rng = np.random.default_rng(0)
    victims = np.array([[0.0, 0.0], [5.0, -4.0], [500.0, 500.0]])     # last one is out of view
    n, hits, extra = 4000, 0, 0
    for i in range(n):
        d = m.emit(i, POSE, victims, np.zeros((0, 2)), rng)
        near = [x for x in d if abs((x.x1 + x.x2) / 2 - 640) < 200 and abs((x.y1 + x.y2) / 2 - 480) < 300]
        hits += min(len(near), 2); extra += len(d) - min(len(near), 2)
        for x in d:
            assert 0 <= x.x1 < x.x2 <= 1280 and 0 <= x.y1 < x.y2 <= 960 and x.frame_idx == i
    assert abs(hits / (2 * n) - 0.87) < 0.02
    assert extra / n < 0.1                                             # Poisson 0.05 clutter (some fall near)
    d = MeasuredDetectorModel(MeasuredDetectorParams(recall=1.0, fp_per_frame=0)).emit(0, POSE, victims[:1], [], rng)
    L = max(d[0].x2 - d[0].x1, d[0].y2 - d[0].y1)
    assert 30 < L < 60                                                 # 1.5-1.9 m person at 3.78 cm/px


def test_deterministic_and_distractors():
    p = MeasuredDetectorParams(distractor_recall=1.0, fp_per_frame=0.0, recall=0.0)
    a = MeasuredDetectorModel(p).emit(3, POSE, [[0, 0]], [[2.0, 2.0]], np.random.default_rng(7))
    b = MeasuredDetectorModel(p).emit(3, POSE, [[0, 0]], [[2.0, 2.0]], np.random.default_rng(7))
    assert a == b and len(a) == 1


def test_fit_from_matches():
    rng = np.random.default_rng(1)
    p = fit_from_matches(n_victim_in_view=1000, n_victim_hit=700, n_frames=2000, n_fp=300,
                         tp_scores=rng.beta(5, 2, 500), fp_scores=rng.beta(2, 5, 300),
                         centre_err_px=rng.normal(0, 4, 800), source="tuning seeds 0-19")
    assert p.status.startswith("FITTED") and abs(p.recall - 0.7) < 0.01 and abs(p.fp_per_frame - 0.15) < 1e-9
    assert abs(p.pixel_sigma - 4) < 0.4 and p.tp_score_ab[0] > p.tp_score_ab[1]
