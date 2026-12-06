"""Nadir camera geometry, ground rendering and sensor model. No ground truth in here.

Conventions are identical to swarm/perception/geotag.py and spikes/geotag/geotag_core.py (research 03 s1.2):
  world ENU; body FLU with attitude R_wb = Rz(yaw) Ry(pitch) Rx(roll) (intrinsic Z-Y-X, yaw from East, CCW);
  camera = OpenCV optical frame, nadir, image "up" = body forward: R_body_cam = [[0,-1,0],[-1,0,0],[0,0,-1]];
  K = [[f,0,W/2],[0,f,H/2],[0,0,1]] with f = (W/2)/tan(HFOV/2); continuous pixel coordinates, the centre of pixel
  index (i, j) is at (i, j) (OpenCV warp convention, as in the spike).
The camera is body-fixed (no gimbal): its roll/pitch are the airframe tilt derived from acceleration.

Image = exact plane-induced homography of the ground photo (flat ground z = 0): H = K [r1 r2 t] with
R_cw = R_wc^T, t = -R_cw C.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from swarm.interfaces import CameraSpec

R_BODY_CAM_NADIR = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

# Sensor model parameters (assumed values, documented in README.md): whole-frame optical blur, Gaussian read
# noise in digital numbers, JPEG compression as on a real video link.
BLUR_SIGMA_PX = 0.6
READ_NOISE_DN = 2.0
JPEG_QUALITY = 90


def focal_px(cam: CameraSpec) -> float:
    return (cam.width_px / 2.0) / math.tan(math.radians(cam.hfov_deg / 2.0))


def camera_matrix(cam: CameraSpec) -> np.ndarray:
    f = focal_px(cam)
    return np.array([[f, 0.0, cam.width_px / 2.0], [0.0, f, cam.height_px / 2.0], [0.0, 0.0, 1.0]])


def rot_world_body(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_world_cam(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_world_body(roll, pitch, yaw) @ R_BODY_CAM_NADIR


def ground_homography(cam: CameraSpec, pos, roll: float, pitch: float, yaw: float) -> np.ndarray:
    """3x3 H mapping ground (x, y, 1) on z = 0 to pixel (u, v, 1) (up to scale)."""
    Rcw = rot_world_cam(roll, pitch, yaw).T
    t = -Rcw @ np.asarray(pos, float)
    return camera_matrix(cam) @ np.column_stack([Rcw[:, 0], Rcw[:, 1], t])


def footprint(cam: CameraSpec, pos, roll: float, pitch: float, yaw: float) -> np.ndarray:
    """World (x, y) of the four image corners on z = 0, shape (4, 2). Assumes the camera looks down."""
    Hi = np.linalg.inv(ground_homography(cam, pos, roll, pitch, yaw))
    w, h = cam.width_px, cam.height_px
    c = (Hi @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T).T
    return c[:, :2] / c[:, 2:]


def render_ground(ortho_bgr: np.ndarray, ortho_from_world: np.ndarray, H: np.ndarray, cam: CameraSpec) -> np.ndarray:
    """Warp the ground photo into the camera image. Outside the map is black."""
    M = ortho_from_world @ np.linalg.inv(H)          # image px -> ortho px
    return cv2.warpPerspective(ortho_bgr, M, (cam.width_px, cam.height_px),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)


class SensorModel:
    """Optical blur + Gaussian read noise + JPEG round trip, deterministic given the render stream.

    Read noise comes from a small bank of pre-drawn N(128, READ_NOISE_DN) fields; each frame uses a random field at
    a random offset (10x faster than drawing a fresh field per frame; the pattern is not visibly periodic)."""

    def __init__(self, cam: CameraSpec, render_rng: np.random.Generator, n_bank: int = 4, pad: int = 128):
        self.rng = render_rng
        self.pad = pad
        shape = (cam.height_px + pad, cam.width_px + pad, 3)
        self.bank = [np.clip(np.rint(128.0 + READ_NOISE_DN * render_rng.standard_normal(shape, np.float32)), 0, 255)
                     .astype(np.uint8) for _ in range(n_bank)]

    def __call__(self, img: np.ndarray) -> np.ndarray:
        img = cv2.GaussianBlur(img, (3, 3), BLUR_SIGMA_PX)
        k, dy, dx = (int(v) for v in self.rng.integers((len(self.bank), self.pad, self.pad)))
        nz = self.bank[k][dy:dy + img.shape[0], dx:dx + img.shape[1]]
        img = cv2.addWeighted(img, 1.0, nz, 1.0, -128.0)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
