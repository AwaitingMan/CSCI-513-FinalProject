"""Measured detector model: a stand-in for the real detector in fast runs with no frames (team decision 6).

Used ONLY when ScenarioConfig.frames is False (falsification runs). It replaces image -> detector with
"what the real detector would have reported" and emits interfaces.Detection boxes in pixel space, so the
rest of the pipeline (geotag, tracker, coordinator) is identical in both modes. Every perception number in
the report still comes from the real detector on real images (T-PER-2) and on rendered frames.

This module is the one place in swarm/perception that sees ground truth, and only because the simulator
passes truth positions and the TRUE pose in as arguments (it imports nothing from swarm.sim). The real
detector path (detector.py, geotag.py, tracker.py, calibration.py) never imports this module; the T-PER-1
test enforces both rules.

DEFAULTS ARE PLACEHOLDERS (research 03 section 7, marked UNCERTAIN there). They must be replaced by values
fitted from real detector runs on rendered tuning-seed frames (fit_from_matches below) before any
falsification result is reported. PARAMS_STATUS records which state the parameters are in.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from swarm.interfaces import CameraSpec, Detection
from swarm.perception.geotag import ground_to_pixel, gsd_m


@dataclass(frozen=True)
class MeasuredDetectorParams:
    status: str = "PLACEHOLDER_DEFAULTS"     # becomes "FITTED:<source>" once fitted from real runs
    recall: float = 0.87                     # P(detect | victim fully in view), research 03 placeholder at 40 m
    edge_margin_px: float = 20.0             # victims closer than this to the image edge are not detected
    fp_per_frame: float = 0.05               # Poisson mean of one-off clutter detections per frame
    distractor_recall: float = 0.35          # P(detect | persistent person-like distractor in view)
    pixel_sigma: float = 3.0                 # box-centre noise (px), research 03 assumption
    tp_score_ab: Tuple[float, float] = (6.0, 2.0)      # Beta(a, b) score of true detections
    fp_score_ab: Tuple[float, float] = (2.0, 5.0)      # Beta score of clutter
    distractor_score_ab: Tuple[float, float] = (3.0, 3.0)
    person_len_m: Tuple[float, float] = (1.5, 1.9)     # lying-person length range -> box size
    person_wid_m: Tuple[float, float] = (0.4, 0.6)
    score_threshold: float = 0.25            # detections below the detector threshold are not emitted


class MeasuredDetectorModel:
    def __init__(self, params: Optional[MeasuredDetectorParams] = None, camera: Optional[CameraSpec] = None):
        self.p = params or MeasuredDetectorParams()
        self.cam = camera or CameraSpec()

    def emit(self, frame_idx: int, true_pose: Sequence[float], victims_xy, distractors_xy,
             rng: np.random.Generator, ground_z: float = 0.0) -> List[Detection]:
        """true_pose = (x, y, z, roll, pitch, yaw) of the camera (TRUE, from the simulator).
        victims_xy / distractors_xy: (N,2) truth positions. Returns Detections sorted like the real detector."""
        p, cam = self.p, self.cam
        x, y, z, roll, pitch, yaw = (float(v) for v in true_pose)
        gsd = gsd_m(cam, max(z - ground_z, 1e-3))
        out = []

        def boxes_for(pts, recall, ab):
            pts = np.asarray(pts, float).reshape(-1, 2)
            if len(pts) == 0:
                return
            P = np.c_[pts, np.full(len(pts), ground_z)]
            uv, ok = ground_to_pixel(P, (x, y, z), roll, pitch, yaw, cam, margin_px=p.edge_margin_px)
            for i in np.flatnonzero(ok):
                if rng.random() < recall:
                    c = uv[i] + rng.normal(0.0, p.pixel_sigma, 2)
                    s = float(rng.beta(*ab))
                    out.append(self._box(c, gsd, s, rng, frame_idx))

        boxes_for(victims_xy, p.recall, p.tp_score_ab)
        boxes_for(distractors_xy, p.distractor_recall, p.distractor_score_ab)
        for _ in range(rng.poisson(p.fp_per_frame)):
            c = np.array([rng.uniform(0, cam.width_px), rng.uniform(0, cam.height_px)])
            out.append(self._box(c, gsd, float(rng.beta(*p.fp_score_ab)), rng, frame_idx))
        out = [d for d in out if d.score >= p.score_threshold]
        out.sort(key=lambda d: (-d.score, d.y1, d.x1))
        return out

    def _box(self, c, gsd, score, rng, frame_idx) -> Detection:
        L = rng.uniform(*self.p.person_len_m) / gsd
        W = rng.uniform(*self.p.person_wid_m) / gsd
        a = rng.uniform(0, math.pi)                       # random body orientation on the ground
        bw = abs(L * math.cos(a)) + abs(W * math.sin(a)); bh = abs(L * math.sin(a)) + abs(W * math.cos(a))
        x1 = float(np.clip(c[0] - bw / 2, 0, self.cam.width_px)); x2 = float(np.clip(c[0] + bw / 2, 0, self.cam.width_px))
        y1 = float(np.clip(c[1] - bh / 2, 0, self.cam.height_px)); y2 = float(np.clip(c[1] + bh / 2, 0, self.cam.height_px))
        return Detection(frame_idx, round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3), round(score, 6))


def fit_from_matches(n_victim_in_view: int, n_victim_hit: int, n_frames: int, n_fp: int,
                     tp_scores: Sequence[float], fp_scores: Sequence[float], centre_err_px: Sequence[float],
                     source: str, base: Optional[MeasuredDetectorParams] = None) -> MeasuredDetectorParams:
    """Fit the main parameters from real-detector runs on rendered TUNING-seed frames, matched to truth by
    the experiments code (not by perception). Method-of-moments Beta fits; Laplace-smoothed recall.
    centre_err_px: per-axis box-centre errors of matched true detections (pixels)."""
    def beta_mom(s):
        s = np.clip(np.asarray(s, float), 1e-4, 1 - 1e-4)
        m, v = s.mean(), max(s.var(), 1e-6)
        k = m * (1 - m) / v - 1
        return (float(max(m * k, 0.05)), float(max((1 - m) * k, 0.05)))
    b = asdict(base or MeasuredDetectorParams())
    b.update(status=f"FITTED:{source}",
             recall=(n_victim_hit + 1) / (n_victim_in_view + 2),
             fp_per_frame=n_fp / max(n_frames, 1),
             pixel_sigma=float(np.sqrt(np.mean(np.square(centre_err_px)))) if len(centre_err_px) > 1 else b["pixel_sigma"])
    if len(tp_scores) > 1:
        b["tp_score_ab"] = beta_mom(tp_scores)
    if len(fp_scores) > 1:
        b["fp_score_ab"] = beta_mom(fp_scores)
    return MeasuredDetectorParams(**b)
