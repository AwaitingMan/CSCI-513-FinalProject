import math

import numpy as np
import pytest

from swarm.interfaces import CameraSpec, Frame, NoiseProfile
from swarm.perception.geotag import (CHI2_2DOF_95, FlatGround, GeotagNoise, HeightMapGround, camera_matrix,
                                     geotag_covariance, geotag_frame_pixels, ground_to_pixel, gsd_m,
                                     mahalanobis2, pixel_to_ground, rot_world_body)

CAM = CameraSpec()


def test_camera_numbers():
    K = camera_matrix(CAM)
    assert abs(K[0, 0] - 1057) < 1 and K[0, 2] == 640 and K[1, 2] == 480
    assert abs(gsd_m(CAM, 40.0) - 0.0378) < 1e-4


def test_rotation_matches_zyx_convention():
    from scipy.spatial.transform import Rotation as Rot
    r, p, y = 0.1, -0.2, 2.5
    assert np.allclose(rot_world_body(r, p, y), Rot.from_euler("ZYX", [y, p, r]).as_matrix(), atol=1e-12)


def test_nadir_centre_hits_ground_below_drone_and_image_up_is_forward():
    xy = pixel_to_ground([[640, 480]], (10.0, 20.0, 40.0), 0, 0, 0.0, CAM)[0]
    assert np.allclose(xy, [10, 20], atol=1e-9)
    # yaw 0 = facing East; image top (v < cy) must be ahead of the drone (+x)
    ahead = pixel_to_ground([[640, 0]], (0, 0, 40.0), 0, 0, 0.0, CAM)[0]
    assert ahead[0] > 15 and abs(ahead[1]) < 1e-9
    # image right (u > cx) is the drone's right = -y when facing East
    right = pixel_to_ground([[1280, 480]], (0, 0, 40.0), 0, 0, 0.0, CAM)[0]
    assert right[1] < -20 and abs(right[0]) < 1e-9


def test_footprint_size_at_40m():
    c = pixel_to_ground([[0, 0], [1280, 960]], (0, 0, 40.0), 0, 0, 0.0, CAM)
    assert abs(abs(c[0, 1] - c[1, 1]) - 48.4) < 0.2 and abs(abs(c[0, 0] - c[1, 0]) - 36.3) < 0.2


def test_round_trip_random_poses():
    rng = np.random.default_rng(0)
    for _ in range(50):
        C = np.r_[rng.uniform(-100, 100, 2), rng.uniform(20, 80)]
        r, p, y = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(-math.pi, math.pi)
        uv = np.c_[rng.uniform(0, 1280, 20), rng.uniform(0, 960, 20)]
        P = pixel_to_ground(uv, C, r, p, y, CAM)
        uv2, ok = ground_to_pixel(P, C, r, p, y, CAM)
        assert ok.all() and np.allclose(uv, uv2, atol=1e-6)


def test_heightmap_flat_equals_flat_ground_and_slope_round_trip():
    C, r, p, y = (5.0, -3.0, 40.0), 0.02, -0.03, 0.7
    uv = np.c_[np.linspace(0, 1279, 15), np.linspace(0, 959, 15)]
    flat = pixel_to_ground(uv, C, r, p, y, CAM)
    hm = HeightMapGround(np.zeros((200, 200)), x0=-100, y0=-100, res=1.0)
    assert np.allclose(pixel_to_ground(uv, C, r, p, y, CAM, hm), flat, atol=1e-6)
    # tilted plane z = 0.1 x: ray cast must land on the surface and re-project to the same pixel
    xs = np.arange(-100, 101.0)
    slope = HeightMapGround(np.tile(0.1 * xs, (201, 1)), x0=-100, y0=-100, res=1.0)
    xy = pixel_to_ground(uv, C, r, p, y, CAM, slope)
    P = np.c_[xy, 0.1 * xy[:, 0]]
    uv2, ok = ground_to_pixel(P, C, r, p, y, CAM)
    assert ok.all() and np.allclose(uv, uv2, atol=1e-3)


def test_covariance_psd_and_gps_only_limit():
    noise = GeotagNoise()
    uv = np.c_[np.linspace(0, 1279, 9), np.linspace(0, 959, 9)]
    S = geotag_covariance(uv, (0, 0, 40.0), 0.01, -0.02, 1.0, CAM, noise)
    for s in S:
        assert np.allclose(s, s.T) and np.all(np.linalg.eigvalsh(s) > 0)
    gps_only = GeotagNoise(sigma_xy_m=2.0, sigma_z_m=0, sigma_rp_rad=0, sigma_yaw_rad=0, sigma_px=0, sigma_t_s=0)
    S = geotag_covariance([[640, 480]], (0, 0, 40.0), 0, 0, 0, CAM, gps_only)[0]
    assert np.allclose(S, 4.0 * np.eye(2), atol=1e-6)
    no_gps = geotag_covariance(uv, (0, 0, 40.0), 0, 0, 0, CAM, noise, include_gps=False)
    with_gps = geotag_covariance(uv, (0, 0, 40.0), 0, 0, 0, CAM, noise, include_gps=True)
    assert np.allclose(with_gps - no_gps, noise.sigma_xy_m ** 2 * np.eye(2), atol=1e-6)


def test_noise_from_profile_is_consumer_decision():
    n = GeotagNoise.from_profile(NoiseProfile())
    assert abs(n.sigma_xy_m - 2.123) < 0.01 and abs(math.degrees(n.sigma_yaw_rad) - 2.0) < 1e-9
    assert n.sigma_px == 3.0 and n.sigma_t_s == 0.020


def test_frame_api_uses_estimated_pose():
    f = Frame("s0", 3, 1.0, None, 12.0, 7.0, 40.0, 0.0, 0.0, 0.0)
    xy, cov = geotag_frame_pixels(f, [[640, 480]], GeotagNoise())
    assert np.allclose(xy[0], [12.0, 7.0]) and cov.shape == (1, 2, 2)


def test_monte_carlo_95_ellipse_coverage():
    """Small version of `bench geotag-mc` (the 20k-trial run is the reported number)."""
    rng = np.random.default_rng(1)
    noise = GeotagNoise.from_profile(NoiseProfile())
    d2 = []
    for _ in range(3000):
        r, p, y = rng.normal(0, math.radians(3), 2).tolist() + [rng.uniform(-math.pi, math.pi)]
        uv_t = np.array([rng.uniform(0, 1280), rng.uniform(0, 960)])
        P = pixel_to_ground(uv_t, (0, 0, 40.0), r, p, y, CAM)[0]
        v = noise.speed_mps * np.array([math.cos(y), math.sin(y)])
        Ce = np.r_[rng.normal(0, noise.sigma_xy_m, 2) + v * rng.normal(0, noise.sigma_t_s), 40 + rng.normal(0, 0.5)]
        re, pe = r + rng.normal(0, noise.sigma_rp_rad), p + rng.normal(0, noise.sigma_rp_rad)
        ye = y + rng.normal(0, noise.sigma_yaw_rad)
        uv = uv_t + rng.normal(0, 3, 2)
        z = pixel_to_ground(uv, Ce, re, pe, ye, CAM)[0]
        S = geotag_covariance(uv, Ce, re, pe, ye, CAM, noise, velocity_xy=v)
        d2.append(mahalanobis2((z - P)[None], S)[0])
    frac = float(np.mean(np.array(d2) <= CHI2_2DOF_95))
    assert 0.935 <= frac <= 0.965, frac


def test_agrees_with_simulator_renderer_geometry():
    """The simulator renders frames with swarm.sim.camera.ground_homography; geotags must invert it exactly.
    (Tests may import the simulator; perception code may not.)"""
    simcam = pytest.importorskip("swarm.sim.camera")
    rng = np.random.default_rng(5)
    for _ in range(20):
        C = np.r_[rng.uniform(0, 400, 2), rng.uniform(25, 60)]
        r, p, y = rng.normal(0, 0.05), rng.normal(0, 0.05), rng.uniform(-math.pi, math.pi)
        uv = np.c_[rng.uniform(0, 1280, 10), rng.uniform(0, 960, 10)]
        xy = pixel_to_ground(uv, C, r, p, y, CAM)
        H = simcam.ground_homography(CAM, C, r, p, y)
        q = np.c_[xy, np.ones(len(xy))] @ H.T
        assert np.allclose(q[:, :2] / q[:, 2:], uv, atol=1e-6)
