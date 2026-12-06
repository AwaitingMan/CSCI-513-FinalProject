"""Geotagging core: pinhole camera + drone pose -> ground point (flat ground / ray-plane).

Frames
  world  : local ENU tangent plane, metres (x=East, y=North, z=Up), ground at z = ground_z
  body   : FLU (x forward, y left, z up), ROS REP-103 style
  camera : OpenCV optical frame (x right, y down, z along optical axis)
Downward camera, image "up" = body forward.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# camera axes expressed in the body frame (columns): x_cam=-y_b, y_cam=-x_b, z_cam=-z_b
R_BODY_CAM_NADIR = np.array([[0.0, -1.0, 0.0],
                             [-1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0]])


@dataclass
class Intrinsics:
    """Raspberry Pi Camera v2 (IMX219) optics: f = 3.04 mm, sensor 3.68 x 2.76 mm,
    rendered at 1280x960 (same 4:3 aspect as 3280x2464 full res)."""
    width: int = 1280
    height: int = 960
    f_mm: float = 3.04
    sensor_w_mm: float = 3.68

    @property
    def f_px(self):
        return self.f_mm * self.width / self.sensor_w_mm

    @property
    def K(self):
        return np.array([[self.f_px, 0, self.width / 2.0],
                         [0, self.f_px, self.height / 2.0],
                         [0, 0, 1.0]])

    def gsd(self, h):
        """Ground sampling distance (m/px) at nadir for height h above ground (Pix4D formula)."""
        return self.sensor_w_mm * h / (self.f_mm * self.width)

    def footprint(self, h):
        return self.width * self.gsd(h), self.height * self.gsd(h)


def R_world_cam(roll, pitch, yaw, R_body_cam=R_BODY_CAM_NADIR):
    """Rotation taking camera-frame vectors to world (ENU). Angles in rad.
    roll/pitch/yaw are body (or stabilised-gimbal) Euler angles, intrinsic Z-Y-X."""
    R_wb = Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    return R_wb @ R_body_cam


def pixel_to_ground(uv, cam_pos, roll, pitch, yaw, intr: Intrinsics, ground_z=0.0):
    """Back-project pixel(s) uv (N,2) to the plane z=ground_z. Returns (N,2) ground xy.
    cam_pos (3,) or (N,3); angles scalar or (N,)."""
    uv = np.atleast_2d(uv).astype(float)
    n = len(uv)
    Kinv = np.linalg.inv(intr.K)
    d_c = (Kinv @ np.c_[uv, np.ones(n)].T).T                       # rays in camera frame
    roll, pitch, yaw = (np.broadcast_to(a, (n,)) for a in (roll, pitch, yaw))
    R_wb = Rot.from_euler("ZYX", np.c_[yaw, pitch, roll]).as_matrix()   # (N,3,3)
    R_wc = R_wb @ R_BODY_CAM_NADIR
    d_w = np.einsum("nij,nj->ni", R_wc, d_c)
    C = np.broadcast_to(np.asarray(cam_pos, float), (n, 3))
    s = (ground_z - C[:, 2]) / d_w[:, 2]
    s = np.where(s > 0, s, np.nan)                                   # ray must hit ground in front
    P = C + s[:, None] * d_w
    return P[:, :2]


def ground_to_pixel(P_w, cam_pos, roll, pitch, yaw, intr: Intrinsics):
    """Forward pinhole projection of world points (N,3) -> pixels (N,2), plus in-view mask."""
    P_w = np.atleast_2d(P_w).astype(float)
    n = len(P_w)
    roll, pitch, yaw = (np.broadcast_to(a, (n,)) for a in (roll, pitch, yaw))
    R_wc = Rot.from_euler("ZYX", np.c_[yaw, pitch, roll]).as_matrix() @ R_BODY_CAM_NADIR
    C = np.broadcast_to(np.asarray(cam_pos, float), (n, 3))
    p_c = np.einsum("nji,nj->ni", R_wc, P_w - C)                     # R_wc^T (P - C)
    uvw = (intr.K @ p_c.T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    ok = (p_c[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < intr.width) & (uv[:, 1] >= 0) & (uv[:, 1] < intr.height)
    return uv, ok


def geotag_covariance(uv, cam_pos, roll, pitch, yaw, intr, sig, ground_z=0.0):
    """First-order (Jacobian) 2x2 covariance of the ground point for ONE detection.
    sig: dict with sigma_xy (m, per axis), sigma_z (m), sigma_rp (rad), sigma_yaw (rad), sigma_px (px).
    Numeric central differences on the 8 inputs [Cx,Cy,Cz,roll,pitch,yaw,u,v]."""
    theta0 = np.r_[cam_pos, roll, pitch, yaw, uv]
    steps = np.r_[0.01, 0.01, 0.01, 1e-5, 1e-5, 1e-5, 0.1, 0.1]

    def f(t):
        return pixel_to_ground(t[6:8], t[0:3], t[3], t[4], t[5], intr, ground_z)[0]

    J = np.zeros((2, 8))
    for i in range(8):
        e = np.zeros(8); e[i] = steps[i]
        J[:, i] = (f(theta0 + e) - f(theta0 - e)) / (2 * steps[i])
    var = np.r_[sig["sigma_xy"] ** 2, sig["sigma_xy"] ** 2, sig["sigma_z"] ** 2,
                sig["sigma_rp"] ** 2, sig["sigma_rp"] ** 2, sig["sigma_yaw"] ** 2,
                sig["sigma_px"] ** 2, sig["sigma_px"] ** 2]
    return J @ np.diag(var) @ J.T
