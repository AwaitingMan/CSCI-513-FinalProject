import math

import numpy as np

from swarm.interfaces import CameraSpec, Detection, Frame, Tag, to_json
from swarm.perception.geotag import GeotagNoise, ground_to_pixel
from swarm.perception.tracker import LookTracker

CAM = CameraSpec()


def _pass(victims, n=12, speed=8.0, rate=1.0, y=0.0, gps_bias=(1.5, -1.0), px_sigma=2.0, seed=0, miss=()):
    """A scout flies East along y at 40 m; yields (Frame, detections) using the TRUE pose for projection and
    a biased ESTIMATED pose in the Frame (as the simulator will)."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        t = i / rate
        x = -40 + speed * t
        true_pose = (x, y, 40.0, rng.normal(0, 0.02), rng.normal(0, 0.02), 0.0)
        uv, ok = ground_to_pixel(np.asarray(victims, float), true_pose[:3], *true_pose[3:], CAM, margin_px=20)
        dets = []
        for k in np.flatnonzero(ok):
            if (i, k) in miss:
                continue
            c = uv[k] + rng.normal(0, px_sigma, 2)
            dets.append(Detection(i, c[0] - 15, c[1] - 25, c[0] + 15, c[1] + 25, 0.8))
        f = Frame("s1", i, t, None, x + gps_bias[0], y + gps_bias[1], 40.0 + rng.normal(0, 0.3),
                  true_pose[3] + rng.normal(0, 0.017), true_pose[4] + rng.normal(0, 0.017), rng.normal(0, 0.03))
        yield f, dets


def _run(victims, **kw):
    tr = LookTracker("s1", noise=GeotagNoise())
    tags = []
    for f, d in _pass(victims, **kw):
        tags += tr.update(f, d)
    tags += tr.flush()
    return tr, tags


def test_one_victim_one_tag_per_look():
    tr, tags = _run([[0.0, 0.0]])
    assert len(tags) == 1
    t = tags[0]
    assert t.scout_id == "s1" and t.tag_id == "s1-0"
    assert t.n_hits >= 4 and t.n_frames_in_view >= t.n_hits
    assert t.t_last > t.t_first
    # estimate carries the GPS bias (1.5, -1.0): that is expected, the gate excludes the shared GPS term
    assert math.hypot(t.est_x - 1.5, t.est_y + 1.0) < 1.0


def test_tag_schema_t_per_4():
    _, tags = _run([[0.0, 0.0], [10.0, 8.0]])
    for t in tags:
        assert isinstance(t, Tag) and 0.0 <= t.confidence <= 1.0
        C = np.array([[t.cov_xx, t.cov_xy], [t.cov_xy, t.cov_yy]])
        assert np.all(np.isfinite(C)) and np.all(np.linalg.eigvalsh(C) >= 0)
        assert t.cov_xx >= GeotagNoise().sigma_xy_m ** 2      # GPS added back once
        to_json(t)


def test_two_separated_victims_two_tags():
    _, tags = _run([[0.0, -6.0], [0.0, 6.0]])
    assert len(tags) == 2
    ys = sorted(t.est_y for t in tags)
    assert ys[0] < -3 and ys[1] > 3


def test_misses_counted_in_view_but_not_as_hits():
    full_tr, full = _run([[0.0, 0.0]])
    _, missed = _run([[0.0, 0.0]], miss={(4, 0), (5, 0)})
    assert len(missed) == 1
    assert missed[0].n_hits == full[0].n_hits - 2
    assert missed[0].n_frames_in_view == full[0].n_frames_in_view
    assert missed[0].confidence < full[0].confidence           # lower hit ratio -> lower confidence


def test_gap_closes_tracklet():
    tr = LookTracker("s0")
    f0 = Frame("s0", 0, 0.0, None, 0, 0, 40, 0, 0, 0)
    d = [Detection(0, 630, 470, 650, 490, 0.9)]
    assert tr.update(f0, d) == []
    f1 = Frame("s0", 1, 1.0, None, 0, 0, 40, 0, 0, 0)
    assert tr.update(f1, []) == [] and tr.n_open == 1
    f5 = Frame("s0", 5, 5.0, None, 0, 0, 40, 0, 0, 0)
    out = tr.update(f5, [])
    assert len(out) == 1 and tr.n_open == 0 and out[0].n_hits == 1


def test_task_id_propagates_and_deterministic():
    tr1, a = _run([[0.0, 0.0]], seed=3)
    tr2, b = _run([[0.0, 0.0]], seed=3)
    assert a == b
    tr = LookTracker("s2")
    f = Frame("s2", 0, 0.0, None, 0, 0, 25, 0, 0, 0)
    tr.update(f, [Detection(0, 630, 470, 650, 490, 0.9)], task_id="task-7")
    assert tr.flush()[0].task_id == "task-7"
