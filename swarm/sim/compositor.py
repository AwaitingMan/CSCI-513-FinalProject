"""Paste person and distractor crops into the scene with appearance matching (docs/PLAN.md section 2.1).

Per object, once per scenario (a "decal"):
  1. scale the crop so its long side equals the object length (INTER_AREA, anti-aliased);
  2. partial colour transfer in Lab toward the local background (light level and tint), plus brightness jitter;
  3. a soft drop shadow cast away from the photo's sun direction (swarm.sim.imagery.SUN_*).
Then the decal is warped into a destination image:
  - mode "baked" (default): into a copy of the ground photo at the photo's own 0.1 m/px, once per run. The pasted
    object is then exactly as soft as the ground in every camera frame (blur-matching by construction), and the
    whole frame gets the same camera blur, read noise and JPEG (swarm.sim.camera.sensor_model).
  - mode "camera": into every camera frame at native camera resolution (decal at 2 cm/px), sharper than the
    ground. Kept for the shortcut test (PLAN 2.1 item 4); not the default.
The colour transfer strengths, jitter and shadow strength are assumed values, randomised per object.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SHADOW_STRENGTH = (0.35, 0.55)     # fraction of light removed under the shadow (assumed)
SHADOW_BLUR_M = 0.15               # penumbra softness (assumed)
K_LIGHT = (0.2, 0.45)              # Lab L* shift toward background mean (assumed)
K_TINT = (0.05, 0.25)              # Lab a*, b* shift toward background mean (assumed)
BRIGHTNESS = (0.9, 1.1)
BG_WINDOW_M = 8.0


@dataclass
class Decal:
    obj_id: str
    premult: np.ndarray            # (h, w, 3) float32, colour * alpha, BGR in [0, 255]
    alpha: np.ndarray              # (h, w) float32 in [0, 1]
    world_from_patch: np.ndarray   # 3x3, patch pixel (u, v, 1) -> world (x, y, 1)
    shadow_offset: tuple           # world metres
    shadow_strength: float
    center: tuple
    radius_m: float


def _scaled(crop: np.ndarray, length_m: float, res_m: float) -> np.ndarray:
    h, w = crop.shape[:2]
    nh = max(2, int(round(length_m / res_m)))
    nw = max(1, int(round(w * nh / h)))
    interp = cv2.INTER_AREA if nh < h else cv2.INTER_LINEAR
    return cv2.resize(crop, (nw, nh), interpolation=interp)


def crop_width_m(crop: np.ndarray, length_m: float) -> float:
    h, w = crop.shape[:2]
    return length_m * w / h


def make_decal(obj, crop: np.ndarray, res_m: float, sun_az: float, sun_el: float, ground_bgr: np.ndarray,
               ortho_from_world: np.ndarray, rng: np.random.Generator) -> Decal:
    patch = _scaled(crop, obj.length_m, res_m)
    ph, pw = patch.shape[:2]
    alpha = patch[..., 3].astype(np.float32) / 255.0
    bgr = patch[..., :3].astype(np.float32) / 255.0

    # local background statistics from the ground photo around the object
    g = 1.0 / ortho_from_world[0, 0]
    c0 = ortho_from_world @ np.array([obj.x, obj.y, 1.0])
    half = int(BG_WINDOW_M / 2 / g)
    r0, r1 = max(0, int(c0[1]) - half), min(ground_bgr.shape[0], int(c0[1]) + half)
    q0, q1 = max(0, int(c0[0]) - half), min(ground_bgr.shape[1], int(c0[0]) + half)
    bg = ground_bgr[r0:r1, q0:q1].reshape(-1, 1, 3).astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    m = alpha > 0.5
    if bg.size and m.any():
        bg_mean = cv2.cvtColor(bg, cv2.COLOR_BGR2Lab).reshape(-1, 3).mean(0)
        obj_mean = lab[m].mean(0)
        k = np.array([rng.uniform(*K_LIGHT), rng.uniform(*K_TINT), rng.uniform(*K_TINT)], np.float32)
        lab = lab + k * (bg_mean - obj_mean)
    else:
        rng.uniform(size=3)                          # keep stream consumption fixed
    bgr = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR) * rng.uniform(*BRIGHTNESS), 0, 1) * 255.0

    ax = np.array([np.cos(obj.yaw), np.sin(obj.yaw)])
    right = np.array([ax[1], -ax[0]])                # image right when the head end is image up (top-down view)
    wfp = np.array([[res_m * right[0], -res_m * ax[0], obj.x - pw / 2 * res_m * right[0] + ph / 2 * res_m * ax[0]],
                    [res_m * right[1], -res_m * ax[1], obj.y - pw / 2 * res_m * right[1] + ph / 2 * res_m * ax[1]],
                    [0.0, 0.0, 1.0]])
    L = obj.height_m / max(np.tan(sun_el), 0.1)
    off = (-np.cos(sun_az) * L, -np.sin(sun_az) * L)
    return Decal(obj.obj_id, (bgr * alpha[..., None]).astype(np.float32), alpha, wfp, off,
                 float(rng.uniform(*SHADOW_STRENGTH)), (obj.x, obj.y), float(np.hypot(ph, pw) * res_m / 2 + abs(L) + 0.5))


def composite(dst: np.ndarray, d: Decal, dst_from_world: np.ndarray, dst_gsd_m: float) -> bool:
    """Warp decal d into dst (uint8 BGR, modified in place). Returns True if any pixel was touched."""
    ph, pw = d.alpha.shape
    M = dst_from_world @ d.world_from_patch
    S = np.array([[1, 0, d.shadow_offset[0]], [0, 1, d.shadow_offset[1]], [0, 0, 1.0]])
    Ms = dst_from_world @ S @ d.world_from_patch
    corners = np.array([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]], float).T
    pts = []
    for T in (M, Ms):
        q = T @ corners
        if np.any(q[2] <= 0):
            return False
        pts.append((q[:2] / q[2]).T)
    pts = np.vstack(pts)
    sig = max(0.5, SHADOW_BLUR_M / dst_gsd_m)
    pad = int(np.ceil(3 * sig)) + 2
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, dst.shape[1]), min(y1, dst.shape[0])
    if X1 <= X0 or Y1 <= Y0:
        return False
    sz = (X1 - X0, Y1 - Y0)
    Tr = np.array([[1, 0, -X0], [0, 1, -Y0], [0, 0, 1.0]])
    roi = dst[Y0:Y1, X0:X1].astype(np.float32)
    sh = cv2.warpPerspective(d.alpha, Tr @ Ms, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    sh = cv2.GaussianBlur(sh, (0, 0), sig)
    roi *= (1.0 - d.shadow_strength * sh)[..., None]
    a = cv2.warpPerspective(d.alpha, Tr @ M, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    col = cv2.warpPerspective(d.premult, Tr @ M, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    roi = col + roi * (1.0 - a[..., None])
    dst[Y0:Y1, X0:X1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
    return True
