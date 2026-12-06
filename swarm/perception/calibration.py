"""Tag confidence in [0, 1] from per-look detection evidence (T-PER-4), plus the fitting code.

A raw detector score is not a probability. The coordinator sums log-odds of tag confidences
(research 03 section 6.2), so confidence must be calibrated: P(real person | this look).

Two fitters, numpy/scipy only (scikit-learn is not in .venv):
  platt    : logistic regression on [logit(mean_score), n_hits / n_frames_in_view, log(n_hits)]
             (the feature set research 03 used; L2-regularised, fit by L-BFGS)
  isotonic : pool-adjacent-violators on the scalar mean_score * hit_ratio, clipped to [1e-3, 1 - 1e-3]

RULE (TARGETS.md rule 3, CLAUDE.md): calibration is fitted on simulator TUNING seeds only (or on the
detector's val split). It must never see held-out evaluation seeds or the HERIDAL test split.
fit_confidence_model() requires the caller to state the held-out seed set and raises
HeldOutSeedError on any overlap. The fitted model records the seeds it used, so the stats check can
re-verify this later.

Until a model is fitted, UncalibratedConfidence is used. It is a PLACEHOLDER (monotone, in [0,1]),
not a probability, and must be replaced before any held-out run.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

EPS = 1e-3


class HeldOutSeedError(ValueError):
    pass


@dataclass(frozen=True)
class LookEvidence:
    """What one scout saw during one look at one place (one tracklet)."""
    n_hits: int
    n_frames_in_view: int
    mean_score: float
    max_score: float

    @property
    def hit_ratio(self) -> float:
        return self.n_hits / max(self.n_frames_in_view, self.n_hits, 1)


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def features(ev: LookEvidence) -> np.ndarray:
    return np.array([_logit(ev.mean_score), ev.hit_ratio, math.log(max(ev.n_hits, 1))])


class UncalibratedConfidence:
    """PLACEHOLDER until a calibrated model is fitted on tuning seeds: mean_score * sqrt(hit_ratio)."""
    method = "uncalibrated_placeholder"

    def __call__(self, ev: LookEvidence) -> float:
        return float(np.clip(ev.mean_score * math.sqrt(ev.hit_ratio), 0.0, 1.0))


@dataclass
class PlattConfidence:
    w: List[float]
    b: float
    fit_seeds: List[int] = field(default_factory=list)
    heldout_seeds_declared: List[int] = field(default_factory=list)
    n_samples: int = 0
    base_rate: float = float("nan")
    method: str = "platt"

    def __call__(self, ev: LookEvidence) -> float:
        z = float(np.dot(self.w, features(ev)) + self.b)
        return float(np.clip(1.0 / (1.0 + math.exp(-z)), EPS, 1 - EPS))


@dataclass
class IsotonicConfidence:
    x: List[float]          # block right edges (increasing)
    y: List[float]          # block values (non-decreasing)
    fit_seeds: List[int] = field(default_factory=list)
    heldout_seeds_declared: List[int] = field(default_factory=list)
    n_samples: int = 0
    base_rate: float = float("nan")
    method: str = "isotonic"

    @staticmethod
    def scalar(ev: LookEvidence) -> float:
        return ev.mean_score * ev.hit_ratio

    def __call__(self, ev: LookEvidence) -> float:
        return float(np.clip(np.interp(self.scalar(ev), self.x, self.y), EPS, 1 - EPS))


# ------------------------------------------------------------------ fitting

def check_seeds(sample_seeds: Iterable[int], heldout_seeds: Iterable[int]) -> None:
    bad = sorted(set(int(s) for s in sample_seeds) & set(int(s) for s in heldout_seeds))
    if bad:
        raise HeldOutSeedError(f"calibration data contains held-out seeds {bad[:10]}; fit on tuning seeds only")


def fit_platt(X: np.ndarray, y: np.ndarray, l2: float = 1e-4):
    from scipy.optimize import minimize
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, d = X.shape

    def loss(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        # log(1 + exp(z)) - y z, stable
        ll = np.logaddexp(0.0, z) - y * z
        p = 1.0 / (1.0 + np.exp(-z))
        g = np.r_[X.T @ (p - y) / n + 2 * l2 * w, np.mean(p - y)]
        return ll.mean() + l2 * w @ w, g

    res = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:d].tolist(), float(res.x[d])


def fit_isotonic(x: np.ndarray, y: np.ndarray):
    """Pool-adjacent-violators. Returns (block right edges, block means) for np.interp."""
    o = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    vals, wts, right = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi); wts.append(1.0); right.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]
            vals[-2:] = [v]; wts[-2:] = [w]; right[-2:] = [right[-1]]
    return right, vals


def fit_confidence_model(evidence: Sequence[LookEvidence], labels: Sequence[int], seeds: Sequence[int],
                         heldout_seeds: Iterable[int], method: str = "platt"):
    """Fit on looks from TUNING seeds. labels: 1 = look matched a true victim, 0 = false source.
    seeds[i] is the scenario seed that produced evidence[i]. heldout_seeds is mandatory."""
    heldout = sorted(set(int(s) for s in heldout_seeds))
    if not heldout:
        raise HeldOutSeedError("declare the held-out seed set explicitly (it must not be empty)")
    check_seeds(seeds, heldout)
    y = np.asarray(labels, int)
    if len(y) != len(evidence) or len(y) != len(seeds):
        raise ValueError("evidence, labels and seeds must have equal length")
    if len(set(y.tolist())) < 2:
        raise ValueError("need both positive and negative looks to calibrate")
    meta = dict(fit_seeds=sorted(set(int(s) for s in seeds)), heldout_seeds_declared=heldout,
                n_samples=int(len(y)), base_rate=float(y.mean()))
    if method == "platt":
        w, b = fit_platt(np.stack([features(e) for e in evidence]), y)
        return PlattConfidence(w=w, b=b, **meta)
    if method == "isotonic":
        x = np.array([IsotonicConfidence.scalar(e) for e in evidence])
        xr, yr = fit_isotonic(x, y)
        return IsotonicConfidence(x=[float(v) for v in xr], y=[float(v) for v in yr], **meta)
    raise ValueError(method)


def brier(model, evidence: Sequence[LookEvidence], labels: Sequence[int]) -> float:
    p = np.array([model(e) for e in evidence]); y = np.asarray(labels, float)
    return float(np.mean((p - y) ** 2))


def save_model(model, path) -> None:
    Path(path).write_text(json.dumps(asdict(model), indent=1, sort_keys=True))


def load_model(path):
    """save_model's format, or swarm.experiments.fit_perception's confidence_model.json (the model nested under
    "confidence_model", fit metadata at the top level)."""
    d = json.loads(Path(path).read_text())
    if isinstance(d.get("confidence_model"), dict):
        d = dict(d["confidence_model"])
    m = d.pop("method")
    if m == "platt":
        return PlattConfidence(method=m, **d)
    if m == "isotonic":
        return IsotonicConfidence(method=m, **d)
    raise ValueError(m)
