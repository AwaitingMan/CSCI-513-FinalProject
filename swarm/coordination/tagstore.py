"""Coordinator tag store: dedup, Mahalanobis gating, Hungarian association, Kalman position fusion,
log-odds confidence, track states TENTATIVE / CONFIRMED / REJECTED.

Ported from spikes/geotag/fusion_sim.py (Coordinator class) and docs/research/03-geotagging.md section 6.2:
- gate d^2 = (z - x)^T (P + R)^-1 (z - x) < 9.21, global nearest neighbour by Hungarian per batch;
  leftover tags try the tracks sequentially (incl. tracks created earlier in the same batch), else start
  a new track;
- position fusion: inverse-covariance-weighted mean (the static Kalman update of fusion_sim), made
  GPS-bias-aware: one scout's looks within 2 x the GNSS correlation time share one GPS error term
  (see TagStore._fuse; deviation from the spike, reason given there);
- log-odds: first look l = logit(p); later positive look l += logit(p) - logit(pi); a pass that had the
  track in view but produced no tag from that scout l += neg_llr; clamp to [-6, 6];
- CONFIRMED if conf >= 0.85 and sqrt(lambda_max(P)) <= 1.5 m; REJECTED if conf <= 0.15; else TENTATIVE;
- final victim list: conf >= 0.5.
Tag.confidence is taken as the calibrated P(real person | this look) (T-PER-4; perception calibrates it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit

from swarm.interfaces import Event, Tag

from .params import CoordParams, footprint_half_short_m


class TrackState(str, Enum):
    TENTATIVE = "TENTATIVE"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


@dataclass
class Track:
    track_id: str
    x: np.ndarray
    P: np.ndarray
    l: float
    state: TrackState
    t_created: float
    t_updated: float
    tag_ids: list = field(default_factory=list)
    looks: list = field(default_factory=list)          # (scout_id, t_first, t_last, task_id)
    confirm_tasks: int = 0
    confirm_pending: Optional[str] = None
    n_neg: int = 0
    groups: list = field(default_factory=list)         # GPS-bias groups: dict(scout, t_last, info, vec)

    @property
    def conf(self) -> float:
        return float(expit(self.l))

    @property
    def sigma_max(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P).max(), 0.0)))

    @property
    def scouts_seen(self) -> list:
        return sorted({lk[0] for lk in self.looks})


def _cov(tag: Tag) -> np.ndarray:
    R = np.array([[tag.cov_xx, tag.cov_xy], [tag.cov_xy, tag.cov_yy]], float)
    w, V = np.linalg.eigh(R)
    return (V * np.maximum(w, 1e-4)) @ V.T                       # guard against non-PSD input


class TagStore:
    def __init__(self, params: CoordParams):
        self.p = params
        self.tracks: list[Track] = []
        self.seen_tag_ids: set = set()
        self.n_tags_in = 0
        self.n_duplicates = 0
        self._next_id = 0
        self._lpi = float(logit(np.clip(params.base_rate_pi, 1e-3, 1 - 1e-3)))
        # sweep negative evidence: (track_id, scout_id) -> window dict
        self._win: dict = {}
        self._pending_neg: list = []                             # (t_check, track_id, scout_id, t0, t1)

    # ------------------------------------------------------------------ helpers
    def track(self, track_id: str) -> Optional[Track]:
        for tr in self.tracks:
            if tr.track_id == track_id:
                return tr
        return None

    def _state_of(self, tr: Track) -> TrackState:
        c = tr.conf
        if c <= self.p.tau_lo:
            return TrackState.REJECTED
        if c >= self.p.tau_hi and tr.sigma_max <= self.p.confirm_sigma_m:
            return TrackState.CONFIRMED
        return TrackState.TENTATIVE

    def _restate(self, tr: Track, t: float, why: str, task_id: Optional[str] = None) -> list:
        new = self._state_of(tr)
        if new == tr.state:
            return []
        old, tr.state = tr.state, new
        d = {"track_id": tr.track_id, "old": old.value, "new": new.value, "conf": round(tr.conf, 4),
             "why": why, "task_id": task_id}
        ev = [Event(t=t, type="track_state", actor="c", details=d)]
        if new == TrackState.CONFIRMED:
            ev.append(Event(t=t, type="tag_confirmed", actor="c", details=d))
        elif new == TrackState.REJECTED:
            ev.append(Event(t=t, type="tag_rejected", actor="c", details=d))
        return ev

    def _d2(self, tr: Track, z: np.ndarray, R: np.ndarray) -> float:
        d = z - tr.x
        return float(d @ np.linalg.solve(tr.P + R, d))

    # ------------------------------------------------------------------ position fusion
    def _fuse(self, tr: Track, g: Tag, z: np.ndarray, R: np.ndarray) -> None:
        """GPS-bias-aware fusion. Looks are grouped per scout; a group closes when the next look of that
        scout starts more than gps_group_gap_s after the group's last look (2 x the GNSS correlation time).
        Inside a group only the non-GPS part R - sigma_gps^2 I is averaged (inverse-covariance weights);
        sigma_gps^2 I is added back once per group; groups are then fused as independent estimates.
        Equals the static Kalman update of fusion_sim when every look comes from a different group.
        Reason: fusion_sim's per-look update treats one scout's looks as independent although they share
        its GPS bias (03 section 7: mean NEES 3.87 vs 2.0, fused errors > 5 m, duplicate tracks)."""
        sg2 = self.p.gps_sigma_m ** 2
        w, V = np.linalg.eigh(R - sg2 * np.eye(2))
        R_rest = (V * np.maximum(w, 1e-2)) @ V.T
        Ri = np.linalg.inv(R_rest)
        grp = None
        for gr in tr.groups:
            if gr["scout"] == g.scout_id and g.t_first - gr["t_last"] <= self.p.gps_group_gap_s:
                grp = gr
        if grp is None:
            grp = {"scout": g.scout_id, "t_last": g.t_last, "info": np.zeros((2, 2)), "vec": np.zeros(2)}
            tr.groups.append(grp)
        grp["info"] = grp["info"] + Ri
        grp["vec"] = grp["vec"] + Ri @ z
        grp["t_last"] = max(grp["t_last"], g.t_last)
        info, vec = np.zeros((2, 2)), np.zeros(2)
        for gr in tr.groups:
            Pr = np.linalg.inv(gr["info"])
            xg = Pr @ gr["vec"]
            Pg_inv = np.linalg.inv(Pr + sg2 * np.eye(2))
            info += Pg_inv
            vec += Pg_inv @ xg
        tr.P = np.linalg.inv(info)
        tr.P = 0.5 * (tr.P + tr.P.T)
        tr.x = tr.P @ vec

    # ------------------------------------------------------------------ positive evidence
    def ingest(self, tags: list, t: float) -> list:
        """Ingest a batch of Tags received this tick. Duplicates (same tag_id) are dropped."""
        events = []
        batch = []
        for g in tags:
            self.n_tags_in += 1
            if g.tag_id in self.seen_tag_ids:
                self.n_duplicates += 1
                continue
            self.seen_tag_ids.add(g.tag_id)
            batch.append(g)
        if not batch:
            return events
        batch.sort(key=lambda g: (g.t_last, g.tag_id))
        Z = [np.array([g.est_x, g.est_y], float) for g in batch]
        Rs = [_cov(g) for g in batch]
        assigned = {}
        if self.tracks:
            C = np.full((len(batch), len(self.tracks)), 1e6)
            for i in range(len(batch)):
                for j, tr in enumerate(self.tracks):
                    d2 = self._d2(tr, Z[i], Rs[i])
                    if d2 < self.p.gate_chi2:
                        C[i, j] = d2
            ri, ci = linear_sum_assignment(C)
            assigned = {int(i): int(j) for i, j in zip(ri, ci) if C[i, j] < 1e6}
        for i, g in enumerate(batch):
            pl = float(np.clip(g.confidence, 1e-3, 1 - 1e-3))
            j = assigned.get(i)
            if j is None:
                best, bd = None, self.p.gate_chi2
                for jj, tr in enumerate(self.tracks):
                    d2 = self._d2(tr, Z[i], Rs[i])
                    if d2 < bd:
                        best, bd = jj, d2
                j = best
            look = (g.scout_id, g.t_first, g.t_last, g.task_id)
            if j is None:
                tr = Track(track_id=f"T{self._next_id:04d}", x=Z[i].copy(), P=Rs[i].copy(),
                           l=float(np.clip(logit(pl), -self.p.l_clamp, self.p.l_clamp)),
                           state=TrackState.TENTATIVE, t_created=t, t_updated=t, tag_ids=[g.tag_id], looks=[look])
                self._next_id += 1
                self._fuse(tr, g, Z[i], Rs[i])
                self.tracks.append(tr)
                events.append(Event(t=t, type="tag_created", actor="c", details={
                    "track_id": tr.track_id, "tag_id": g.tag_id, "scout": g.scout_id,
                    "xy": [round(float(tr.x[0]), 2), round(float(tr.x[1]), 2)], "conf": round(tr.conf, 4)}))
                events += self._restate(tr, t, "first_look", g.task_id)
            else:
                tr = self.tracks[j]
                self._fuse(tr, g, Z[i], Rs[i])
                delta = float(logit(pl)) - self._lpi
                if self.p.look_llr_floor_to_miss:
                    delta = max(delta, self.p.neg_llr)
                tr.l = float(np.clip(tr.l + delta, -self.p.l_clamp, self.p.l_clamp))
                tr.tag_ids.append(g.tag_id)
                tr.looks.append(look)
                tr.t_updated = t
                events += self._restate(tr, t, "positive_look", g.task_id)
        return events

    # ------------------------------------------------------------------ negative evidence
    def apply_negative(self, track_id: str, t: float, why: str, task_id: Optional[str] = None) -> list:
        tr = self.track(track_id)
        if tr is None:
            return []
        tr.l = float(np.clip(tr.l + self.p.neg_llr, -self.p.l_clamp, self.p.l_clamp))
        tr.n_neg += 1
        tr.t_updated = t
        return self._restate(tr, t, why, task_id)

    def had_look(self, track_id: str, scout_id: str, t0: float, t1: float, task_id: Optional[str] = None) -> bool:
        """Did `scout_id` contribute a look to this track overlapping [t0, t1] (or answering task_id)?"""
        tr = self.track(track_id)
        if tr is None:
            return False
        for s, a, b, tid in tr.looks:
            if s != scout_id:
                continue
            if task_id is not None and tid == task_id:
                return True
            if b >= t0 and a <= t1:
                return True
        return False

    def observe_pass(self, scout_id: str, x: float, y: float, z: float, t: float, sweeping: bool) -> None:
        """Feed one telemetry position. Opens/closes 'track in view' windows used for sweep negative
        evidence. Only positions while sweeping/transiting at survey altitude count (confirm hovers are
        scored by the confirm-task logic instead)."""
        r_view = footprint_half_short_m(z) - self.p.view_margin_m if z > 1.0 else -1.0
        p = np.array([x, y])
        for tr in self.tracks:
            key = (tr.track_id, scout_id)
            w = self._win.get(key)
            inside = sweeping and r_view > 0 and float(np.linalg.norm(tr.x - p)) <= r_view
            if w is not None and t - w["t_last"] > 2.0:          # telemetry gap: close at last sample
                self._close(key, w)
                w = None
            if inside:
                if w is None:
                    self._win[key] = {"t0": t, "t_last": t}
                else:
                    w["t_last"] = t
            elif w is not None:
                self._close(key, w)

    def _close(self, key, w) -> None:
        del self._win[key]
        if w["t_last"] - w["t0"] >= self.p.neg_min_view_s:
            self._pending_neg.append((w["t_last"] + self.p.neg_grace_s, key[0], key[1], w["t0"], w["t_last"]))

    def process_pending_negative(self, t: float) -> list:
        events = []
        keep = []
        for item in self._pending_neg:
            t_check, tid, sid, t0, t1 = item
            if t < t_check:
                keep.append(item)
                continue
            tr = self.track(tid)
            if tr is None or tr.state == TrackState.REJECTED:
                continue
            if tr.t_created > t1:
                continue
            if not self.had_look(tid, sid, t0 - 1.0, t1 + 1.0):
                events += self.apply_negative(tid, t, f"miss_on_pass:{sid}")
        self._pending_neg = keep
        return events

    # ------------------------------------------------------------------ queries
    def needs_confirm(self, tr: Track, t: float) -> bool:
        return (tr.state == TrackState.TENTATIVE and tr.confirm_pending is None
                and tr.confirm_tasks < self.p.max_confirms_per_track
                and tr.conf >= self.p.confirm_min_conf
                and t - tr.t_updated >= self.p.confirm_min_age_s)

    def final_list(self) -> list:
        """Victims reported at mission end: tracks with conf >= report_p."""
        out = []
        for tr in self.tracks:
            if tr.conf >= self.p.report_p:
                out.append({"track_id": tr.track_id, "x": float(tr.x[0]), "y": float(tr.x[1]),
                            "conf": tr.conf, "state": tr.state.value, "n_tags": len(tr.tag_ids),
                            "scouts": tr.scouts_seen, "sigma_max_m": tr.sigma_max})
        return out
