"""Per-scout look tracker: consecutive-frame detections of one place -> one interfaces.Tag per look.

Stage A of research 03 section 6.2, ported from spikes/geotag/fusion_sim.py (Scout._update_tracklets):
  1. Each detection is geotagged from the frame's ESTIMATED pose, with its non-GPS covariance R_rest.
  2. Association to open tracklets: Mahalanobis d^2 = (z-x)^T (P+R_rest)^-1 (z-x) < 9.21 (chi2 2 dof, 99%),
     solved globally with the Hungarian algorithm. GPS is left out of the gate because the GPS error is
     shared by all frames of one pass (time-correlated, tau = 60 s).
  3. Static Kalman update of the tracklet position.
  4. A tracklet closes when it has not been seen for more than close_after_s, or when it has been open for
     max_look_s (a scout hovering over a target keeps seeing it, so without this cap the look never closes);
     it then becomes one Tag with cov = P_rest + sigma_gps^2 I (GPS added back once), n_hits,
     n_frames_in_view and a confidence. close_stale(t) applies the same rules without a frame (a scout that
     stopped producing frames); flush() closes everything (end of a confirm hover, landing, end of mission).
n_frames_in_view counts the frames in which the tracklet position projected inside the image (using the
estimated pose), including frames where it was missed; it feeds the hit ratio of the confidence model.
Never sees ground truth (T-PER-1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from swarm.interfaces import Detection, Frame, Tag
from swarm.perception.calibration import LookEvidence, UncalibratedConfidence
from swarm.perception.detector import box_anchor
from swarm.perception.geotag import (CHI2_2DOF_99, FlatGround, Ground, GeotagNoise, geotag_frame_pixels,
                                     ground_to_pixel)


@dataclass
class _Tracklet:
    x: np.ndarray
    P: np.ndarray
    scores: List[float]
    t_first: float
    t_last: float
    n_view: int = 1
    task_id: Optional[str] = None


@dataclass
class LookTracker:
    scout_id: str
    noise: GeotagNoise = field(default_factory=GeotagNoise)
    ground: Ground = field(default_factory=FlatGround)
    confidence_model: Callable[[LookEvidence], float] = field(default_factory=UncalibratedConfidence)
    gate: float = CHI2_2DOF_99
    close_after_s: float = 3.0           # research 03 value at 1 Hz; tune on tuning seeds only
    max_look_s: Optional[float] = 10.0   # cap on one look (coordination request 3); None = no cap
    anchor: str = "center"               # nadir camera: box centre (see detector.box_anchor)
    view_margin_px: float = 0.0
    min_hits: int = 1                    # tracklets with fewer hits are dropped at close

    def __post_init__(self):
        self._open: List[_Tracklet] = []
        self._seq = 0
        self.evidence: Dict[str, LookEvidence] = {}   # tag_id -> evidence (for logging and calibration data)

    # ---------------------------------------------------------------- API
    def update(self, frame: Frame, detections: Sequence[Detection], velocity_xy=None,
               task_id: Optional[str] = None) -> List[Tag]:
        """Ingest one frame's detections. Returns the tags closed at this frame time."""
        t = frame.t
        # 1) count in-view for open tracklets (before association, as in the spike)
        if self._open:
            X = np.array([k.x for k in self._open])
            _, ok = ground_to_pixel(X, (frame.est_x, frame.est_y, frame.est_z), frame.est_roll_rad,
                                    frame.est_pitch_rad, frame.est_yaw_rad, frame.camera, self.view_margin_px)
            for k, o in zip(self._open, ok):
                k.n_view += int(o)
        # 2) geotag detections with non-GPS covariance
        obs = []
        if detections:
            uv = np.array([box_anchor(d, self.anchor) for d in detections])
            xy, R = geotag_frame_pixels(frame, uv, self.noise, self.ground, velocity_xy, include_gps=False)
            for d, z, Rr in zip(detections, xy, R):
                if np.all(np.isfinite(z)):
                    obs.append((z, Rr, d.score))
        # 3) gated global nearest neighbour (Hungarian)
        used = set()
        if self._open and obs:
            cost = np.full((len(self._open), len(obs)), 1e6)
            for i, k in enumerate(self._open):
                for j, (z, Rr, _) in enumerate(obs):
                    e = z - k.x
                    d2 = float(e @ np.linalg.solve(k.P + Rr, e))
                    if d2 < self.gate:
                        cost[i, j] = d2
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    k, (z, Rr, s) = self._open[i], obs[j]
                    K = k.P @ np.linalg.inv(k.P + Rr)
                    k.x = k.x + K @ (z - k.x)
                    k.P = (np.eye(2) - K) @ k.P
                    k.P = 0.5 * (k.P + k.P.T)
                    k.scores.append(float(s)); k.t_last = t
                    used.add(j)
        for j, (z, Rr, s) in enumerate(obs):
            if j not in used:
                self._open.append(_Tracklet(z.copy(), Rr.copy(), [float(s)], t, t, 1, task_id))
        # 4) close stale or over-long tracklets
        return self.close_stale(t)

    def close_stale(self, t: float) -> List[Tag]:
        """Close tracklets unseen for more than close_after_s or open for at least max_look_s at time t."""
        cap = self.max_look_s
        return self._close(lambda k: t - k.t_last > self.close_after_s
                           or (cap is not None and t - k.t_first >= cap))

    def flush(self) -> List[Tag]:
        """Close every open tracklet (end of a look, end of a task, or end of mission)."""
        return self._close(lambda k: True)

    @property
    def n_open(self) -> int:
        return len(self._open)

    # ---------------------------------------------------------------- internals
    def _close(self, cond) -> List[Tag]:
        out, keep = [], []
        for k in self._open:
            (out if cond(k) else keep).append(k)
        self._open = keep
        tags = []
        for k in out:
            if len(k.scores) < self.min_hits:
                continue
            ev = LookEvidence(n_hits=len(k.scores), n_frames_in_view=max(k.n_view, len(k.scores)),
                              mean_score=float(np.mean(k.scores)), max_score=float(np.max(k.scores)))
            cov = k.P + (self.noise.sigma_xy_m ** 2) * np.eye(2)
            conf = float(np.clip(self.confidence_model(ev), 0.0, 1.0))
            tag_id = f"{self.scout_id}-{self._seq}"
            self._seq += 1
            self.evidence[tag_id] = ev
            tags.append(Tag(tag_id=tag_id, scout_id=self.scout_id, t_first=k.t_first, t_last=k.t_last,
                            est_x=float(k.x[0]), est_y=float(k.x[1]), cov_xx=float(cov[0, 0]),
                            cov_xy=float(cov[0, 1]), cov_yy=float(cov[1, 1]), confidence=conf,
                            n_hits=ev.n_hits, n_frames_in_view=ev.n_frames_in_view, task_id=k.task_id))
        return tags
