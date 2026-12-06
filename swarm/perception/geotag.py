"""Pixel + estimated pose -> ENU ground point, with a first-order 2x2 covariance.

Ported and cleaned from spikes/geotag/geotag_core.py (which was cross-checked against OpenCV and
cameratransform in docs/research/03-geotagging.md section 2). Pure numpy, no scipy needed.

Frames (same as the spike and research 03 section 1.2):
  world  : ENU metres (x East, y North, z Up), origin at the map's south-west corner (swarm/interfaces.py)
  body   : FLU (x forward, y left, z up); attitude = intrinsic Z-Y-X Euler (yaw, pitch, roll),
           yaw measured from East, counter-clockwise
  camera : OpenCV optical frame (x right, y down, z along the optical axis); nadir camera with
           image "up" = body forward
Pixel convention: continuous pixel coordinates with the principal point at (W/2, H/2), as in the spike.
The simulator's renderer must use the same convention (camera_matrix below) so that geometry agrees.

Only the ESTIMATED pose from a Frame is ever used here (T-PER-3: geotags come from pixels + pose +
camera model, never from truth). Ground models are map data (flat plane or a height map), not victim
truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from swarm.interfaces import CameraSpec, Frame, NoiseProfile

# camera axes expressed in body coordinates (columns): x_cam = -y_body, y_cam = -x_body, z_cam = -z_body
R_BODY_CAM_NADIR = np.array([[0.0, -1.0, 0.0],
                             [-1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0]])

CHI2_2DOF_95 = 5.991464547107979   # chi-square quantile, 2 dof, 0.95
CHI2_2DOF_99 = 9.210340371976184   # chi-square quantile, 2 dof, 0.99 (association gate, research 03 s6.2)


# ------------------------------------------------------------------ camera

def focal_px(cam: CameraSpec) -> float:
    return (cam.width_px / 2.0) / math.tan(math.radians(cam.hfov_deg / 2.0))


def camera_matrix(cam: CameraSpec) -> np.ndarray:
    f = focal_px(cam)
    return np.array([[f, 0.0, cam.width_px / 2.0],
                     [0.0, f, cam.height_px / 2.0],
                     [0.0, 0.0, 1.0]])


def gsd_m(cam: CameraSpec, height_m: float) -> float:
    """Ground sample distance (m/px) at nadir."""
    return height_m / focal_px(cam)


def rot_world_body(roll, pitch, yaw) -> np.ndarray:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll). Scalars give (3,3); arrays of length N give (N,3,3)."""
    r, p, y = (np.asarray(a, float) for a in (roll, pitch, yaw))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        np.stack([-sp, cp * sr, cp * cr], -1),
    ], -2)
    return R


def rot_world_cam(roll, pitch, yaw) -> np.ndarray:
    return rot_world_body(roll, pitch, yaw) @ R_BODY_CAM_NADIR


# ------------------------------------------------------------------ ground models

class Ground(Protocol):
    def intersect(self, C: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Rays C + s d (s > 0), arrays (N,3). Returns (N,3) hit points, NaN rows for misses."""


@dataclass(frozen=True)
class FlatGround:
    """Plane z = z0 (the build plan's default: the flood-plain photo has no height data)."""
    z0: float = 0.0

    def intersect(self, C, d):
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (self.z0 - C[:, 2]) / d[:, 2]
        s = np.where(s > 0, s, np.nan)
        return C + s[:, None] * d


class HeightMapGround:
    """Ray cast against a regular height map (hook; not used by the default flat-ground scenarios).

    heights[i, j] is the terrain z at x = x0 + j*res, y = y0 + i*res (row i = northing). Bilinear
    interpolation; outside the map the edge value is used. Coarse march (step_m along the ray) to the
    first sign change of (ray z - terrain z), then bisection (research 03 section 1.3, tolerance.py).
    """

    def __init__(self, heights: np.ndarray, x0: float = 0.0, y0: float = 0.0, res: float = 1.0,
                 step_m: float = 0.5, max_range_m: float = 500.0, n_bisect: int = 40):
        self.h = np.asarray(heights, float)
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.step, self.max_range, self.n_bisect = float(step_m), float(max_range_m), int(n_bisect)

    def height(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ny, nx = self.h.shape
        fx = np.clip((x - self.x0) / self.res, 0, nx - 1)
        fy = np.clip((y - self.y0) / self.res, 0, ny - 1)
        j0 = np.clip(np.floor(fx).astype(int), 0, max(nx - 2, 0)); i0 = np.clip(np.floor(fy).astype(int), 0, max(ny - 2, 0))
        j1 = np.minimum(j0 + 1, nx - 1); i1 = np.minimum(i0 + 1, ny - 1)
        tx, ty = fx - j0, fy - i0
        return ((1 - tx) * (1 - ty) * self.h[i0, j0] + tx * (1 - ty) * self.h[i0, j1]
                + (1 - tx) * ty * self.h[i1, j0] + tx * ty * self.h[i1, j1])

    def intersect(self, C, d):
        n = len(C)
        dn = d / np.linalg.norm(d, axis=1, keepdims=True)
        f = lambda s: C[:, 2] + s * dn[:, 2] - self.height(C[:, 0] + s * dn[:, 0], C[:, 1] + s * dn[:, 1])
        lo = np.zeros(n); hi = np.full(n, np.nan); f_lo = f(lo)
        s = 0.0
        while s < self.max_range and np.isnan(hi).any():
            s += self.step
            fs = f(np.full(n, s))
            newly = np.isnan(hi) & (fs <= 0) & (f_lo > 0)
            hi[newly] = s
            still = np.isnan(hi)
            lo[still] = s; f_lo = np.where(still, fs, f_lo)
        ok = ~np.isnan(hi)
        a, b = np.where(ok, hi - self.step, 0.0), np.where(ok, hi, 0.0)
        a = np.maximum(a, 0.0)
        for _ in range(self.n_bisect):
            m = 0.5 * (a + b)
            above = f(m) > 0
            a, b = np.where(above, m, a), np.where(above, b, m)
        sh = np.where(ok, 0.5 * (a + b), np.nan)
        return C + sh[:, None] * dn


# ------------------------------------------------------------------ projection

def _backproject(uv: np.ndarray, C: np.ndarray, rpy: np.ndarray, K: np.ndarray, ground: Ground) -> np.ndarray:
    """uv (N,2), C (N,3), rpy (N,3) -> (N,3) ground points."""
    n = len(uv)
    Kinv = np.linalg.inv(K)
    d_c = np.c_[uv, np.ones(n)] @ Kinv.T
    R_wc = rot_world_cam(rpy[:, 0], rpy[:, 1], rpy[:, 2])          # (N,3,3)
    d_w = np.einsum("nij,nj->ni", R_wc, d_c)
    return ground.intersect(C, d_w)


def pixel_to_ground(uv, cam_pos, roll, pitch, yaw, cam: CameraSpec, ground: Optional[Ground] = None) -> np.ndarray:
    """Back-project pixel(s) uv (N,2) to the ground. Returns (N,2) ENU xy (NaN if the ray misses)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    n = len(uv)
    C = np.broadcast_to(np.asarray(cam_pos, float), (n, 3)).copy()
    rpy = np.c_[np.broadcast_to(roll, (n,)), np.broadcast_to(pitch, (n,)), np.broadcast_to(yaw, (n,))].astype(float)
    return _backproject(uv, C, rpy, camera_matrix(cam), ground or FlatGround())[:, :2]


def ground_to_pixel(P_w, cam_pos, roll, pitch, yaw, cam: CameraSpec, margin_px: float = 0.0):
    """Forward projection of world points (N,3) -> pixels (N,2) and an in-image mask (with margin)."""
    P_w = np.atleast_2d(np.asarray(P_w, float))
    if P_w.shape[1] == 2:
        P_w = np.c_[P_w, np.zeros(len(P_w))]
    R_wc = rot_world_cam(roll, pitch, yaw)
    p_c = (P_w - np.asarray(cam_pos, float)) @ R_wc                  # R_wc^T (P - C), row-wise
    uvw = p_c @ camera_matrix(cam).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    m = margin_px
    ok = ((p_c[:, 2] > 0) & (uv[:, 0] >= m) & (uv[:, 0] < cam.width_px - m)
          & (uv[:, 1] >= m) & (uv[:, 1] < cam.height_px - m))
    return uv, ok


# ------------------------------------------------------------------ noise and covariance

@dataclass(frozen=True)
class GeotagNoise:
    """1-sigma error sources for the covariance (research 03 section 3, profile consumer_ahrs).

    sigma_px and sigma_t_s are research 03 assumptions (UNCERTAIN): 3 px detection-centre error and
    20 ms pose/exposure timing. sigma_px should be replaced by the measured box-centre error of the
    trained detector once it exists. speed_mps is used for the timing term only when the caller gives
    no velocity estimate (default = ScenarioConfig.v_max_mps, conservative).
    """
    sigma_xy_m: float = 2.5 / 1.1774
    sigma_z_m: float = 0.5
    sigma_rp_rad: float = math.radians(1.0)
    sigma_yaw_rad: float = math.radians(2.0)
    sigma_px: float = 3.0
    sigma_t_s: float = 0.020
    speed_mps: float = 8.0

    @classmethod
    def from_profile(cls, p: NoiseProfile, sigma_px: float = 3.0, sigma_t_s: float = 0.020,
                     speed_mps: float = 8.0) -> "GeotagNoise":
        return cls(p.gnss_sigma_xy_m, p.baro_sigma_m, math.radians(p.roll_pitch_sigma_deg),
                   math.radians(p.yaw_sigma_deg), sigma_px, sigma_t_s, speed_mps)


def load_sigma_px(path) -> float:
    """Measured 1-sigma box-centre pixel error (per axis) for GeotagNoise.sigma_px, from
    swarm.experiments.fit_perception's centre_pixel_error.json (key sigma_px_per_axis_rms; also accepts the same
    block nested under "centre_pixel_error", as in sensor_model.json). Raises if the file has no measurement."""
    import json
    from pathlib import Path
    d = json.loads(Path(path).read_text())
    if "sigma_px_per_axis_rms" not in d and isinstance(d.get("centre_pixel_error"), dict):
        d = d["centre_pixel_error"]
    v = d.get("sigma_px_per_axis_rms")
    if v is None or not math.isfinite(float(v)) or float(v) <= 0:
        raise ValueError(f"{path}: no measured sigma_px_per_axis_rms (got {v!r}, n={d.get('n')})")
    return float(v)


_STEPS = np.array([0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5, 0.1, 0.1])   # central-difference steps (spike values)


def geotag_jacobian(uv, cam_pos, roll, pitch, yaw, cam: CameraSpec, ground: Optional[Ground] = None) -> np.ndarray:
    """d(ground xy)/d[Cx, Cy, Cz, roll, pitch, yaw, u, v] for N pixels of ONE pose. Returns (N,2,8)."""
    ground = ground or FlatGround()
    uv = np.atleast_2d(np.asarray(uv, float)); n = len(uv)
    theta0 = np.c_[np.broadcast_to(np.asarray(cam_pos, float), (n, 3)),
                   np.broadcast_to(np.r_[roll, pitch, yaw], (n, 3)), uv]                     # (N,8)
    E = np.eye(8) * _STEPS
    th = np.concatenate([theta0[:, None, :] + E[None], theta0[:, None, :] - E[None]], 1)   # (N,16,8)
    th = th.reshape(-1, 8)
    P = _backproject(th[:, 6:8], th[:, 0:3], th[:, 3:6], camera_matrix(cam), ground)[:, :2].reshape(n, 16, 2)
    J = (P[:, :8] - P[:, 8:]) / (2 * _STEPS)[None, :, None]                                  # (N,8,2)
    return J.transpose(0, 2, 1)


def geotag_covariance(uv, cam_pos, roll, pitch, yaw, cam: CameraSpec, noise: GeotagNoise,
                      ground: Optional[Ground] = None, velocity_xy=None, include_gps: bool = True) -> np.ndarray:
    """First-order covariance (N,2,2) of the ground point of each pixel: J diag(sigma^2) J^T + timing term.

    include_gps=False gives the non-GPS part R_rest used by the per-look tracker gate (GPS error is
    shared by all frames of one pass and is added back once per tag; research 03 section 6.2).
    Timing: pose stamped dt away from exposure moves the camera by v*dt, so cov += sigma_t^2 v v^T.
    """
    J = geotag_jacobian(uv, cam_pos, roll, pitch, yaw, cam, ground)
    sxy = noise.sigma_xy_m if include_gps else 0.0
    var = np.array([sxy ** 2, sxy ** 2, noise.sigma_z_m ** 2, noise.sigma_rp_rad ** 2, noise.sigma_rp_rad ** 2,
                    noise.sigma_yaw_rad ** 2, noise.sigma_px ** 2, noise.sigma_px ** 2])
    cov = np.einsum("nik,k,njk->nij", J, var, J)
    if velocity_xy is None:
        v = noise.speed_mps * np.array([math.cos(yaw), math.sin(yaw)])     # along body-forward
    else:
        v = np.asarray(velocity_xy, float)
    cov = cov + (noise.sigma_t_s ** 2) * np.outer(v, v)[None]
    return 0.5 * (cov + cov.transpose(0, 2, 1))


def geotag_frame_pixels(frame: Frame, uv, noise: GeotagNoise, ground: Optional[Ground] = None,
                        velocity_xy=None, include_gps: bool = True):
    """Geotag pixels of one Frame using its ESTIMATED pose. Returns (xy (N,2), cov (N,2,2))."""
    C = (frame.est_x, frame.est_y, frame.est_z)
    xy = pixel_to_ground(uv, C, frame.est_roll_rad, frame.est_pitch_rad, frame.est_yaw_rad, frame.camera, ground)
    cov = geotag_covariance(uv, C, frame.est_roll_rad, frame.est_pitch_rad, frame.est_yaw_rad, frame.camera,
                            noise, ground, velocity_xy, include_gps)
    return xy, cov


def mahalanobis2(err: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance for (N,2) errors and (N,2,2) covariances."""
    return np.einsum("ni,ni->n", err, np.linalg.solve(cov, err[..., None])[..., 0])
