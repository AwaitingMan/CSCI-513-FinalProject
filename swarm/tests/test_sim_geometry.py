"""Camera geometry, closest-approach and NFZ signed-distance maths of the simulator."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from swarm.interfaces import CameraSpec
from swarm.sim import camera as camlib
from swarm.sim.trace import cpa_pieces, point_signed_distance, segment_signed_distance

CAM = CameraSpec()
R_BC = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _project_independent(P, C, roll, pitch, yaw):
    """Forward projection as in spikes/geotag/geotag_core.py (scipy Rotation, intrinsic ZYX)."""
    R_wc = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix() @ R_BC
    pc = R_wc.T @ (np.asarray(P, float) - np.asarray(C, float))
    uvw = camlib.camera_matrix(CAM) @ pc
    return uvw[:2] / uvw[2]


@pytest.mark.parametrize("pose", [((100, 200, 40), 0, 0, 0.3), ((50, 80, 40), 0.05, -0.08, 2.1),
                                  ((10, 10, 25), -0.2, 0.15, -1.2)])
def test_homography_matches_geotag_convention(pose):
    C, r, p, y = pose
    H = camlib.ground_homography(CAM, C, r, p, y)
    rng = np.random.default_rng(0)
    for _ in range(20):
        P = (C[0] + rng.uniform(-15, 15), C[1] + rng.uniform(-15, 15), 0.0)
        q = H @ np.array([P[0], P[1], 1.0])
        assert np.allclose(q[:2] / q[2], _project_independent(P, C, r, p, y), atol=1e-6)


def test_focal_and_footprint_match_plan():
    assert abs(camlib.focal_px(CAM) - 1057.0) < 1.0
    fp = camlib.footprint(CAM, (0, 0, 40), 0, 0, math.pi / 2)    # heading north: image up = north
    w = fp[:, 0].max() - fp[:, 0].min()
    h = fp[:, 1].max() - fp[:, 1].min()
    assert abs(w - 48.4) < 0.2 and abs(h - 36.3) < 0.2


def test_render_puts_ground_point_at_projected_pixel():
    """A white dot painted on a synthetic ortho shows up where the projection says (image orientation check)."""
    gsd, Wm, Hm = 0.1, 100.0, 100.0
    ortho = np.zeros((int(Hm / gsd), int(Wm / gsd), 3), np.uint8)
    P = (57.3, 41.8)
    col, row = int(round(P[0] / gsd)), int(round((Hm - P[1]) / gsd))
    ortho[row - 2:row + 3, col - 2:col + 3] = 255
    A = np.array([[1 / gsd, 0, 0], [0, -1 / gsd, Hm / gsd], [0, 0, 1.0]])
    C, r, p, y = (52.0, 45.0, 40.0), 0.04, -0.06, 0.7
    H = camlib.ground_homography(CAM, C, r, p, y)
    img = camlib.render_ground(ortho, A, H, CAM)
    m = img[..., 0].astype(float)
    vv, uu = np.nonzero(m > 20)
    u_c, v_c = (uu * m[vv, uu]).sum() / m[vv, uu].sum(), (vv * m[vv, uu]).sum() / m[vv, uu].sum()
    u_p, v_p = _project_independent((col * gsd, Hm - row * gsd, 0), C, r, p, y)
    assert abs(u_c - u_p) < 1.0 and abs(v_c - v_p) < 1.0


def test_cpa_exact_on_crossing_paths():
    # two drones crossing at right angles, closest approach mid-piece
    Pa = np.array([[-1.0, 0, 40], [1.0, 0, 40]])
    Pb = np.array([[0.0, -1.0, 41], [0.0, 1.0, 41]])
    d = cpa_pieces(Pa, Pb)
    assert abs(d[0] - 1.0) < 1e-12           # endpoints are sqrt(3) apart, true minimum is 1 m (vertical gap)


def test_nfz_signed_distance_against_shapely():
    from shapely.geometry import LineString, Point, Polygon
    V = np.array([[0.0, 0.0], [10.0, 0.0], [12.0, 8.0], [3.0, 11.0], [-2.0, 5.0]])
    poly = Polygon(V)
    rng = np.random.default_rng(1)
    X = rng.uniform(-10, 22, size=(400, 2))
    sd = point_signed_distance(X, V)
    ref = np.array([(-1 if poly.contains(Point(x)) else 1) * poly.exterior.distance(Point(x)) for x in X])
    assert np.allclose(sd, ref, atol=1e-9)
    A = rng.uniform(-10, 22, size=(300, 2))
    B = A + rng.uniform(-6, 6, size=(300, 2))
    s = segment_signed_distance(A, B, V)
    for a, b, v in zip(A, B, s):
        ls = LineString([a, b])
        if ls.intersects(poly):
            assert v <= 1e-9                     # sign always right when the segment touches the zone
        else:
            assert abs(v - ls.distance(poly)) < 1e-9   # exact outside
