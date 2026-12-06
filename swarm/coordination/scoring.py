"""Scoring helpers shared with the evaluation code (T-COORD-1, T-COORD-2).

Victim list scoring: one-to-one Hungarian matching of reported victims to true victims, a pair counts
only if within the match radius (team decision 5: 5 m; ScenarioConfig.victim_match_radius_m).
- recall = matched / n_true
- precision = matched / n_reported; false-victim rate = 1 - precision (as in spikes/geotag/fusion_sim.py)
- duplicates = unmatched reports lying within the radius of some true victim (a second report of an
  already-matched victim); false = unmatched reports with no true victim within the radius.
Coverage: use gridmap.reachable_cells + coverage.covered_from_positions so the denominator matches the
planner's.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def score_victims(reported_xy, truth_xy, radius_m: float = 5.0) -> dict:
    R = np.asarray(reported_xy, float).reshape(-1, 2)
    V = np.asarray(truth_xy, float).reshape(-1, 2)
    n_r, n_v = len(R), len(V)
    if n_r == 0 or n_v == 0:
        return {"n_reported": n_r, "n_true": n_v, "matched": 0, "recall": 0.0 if n_v else 1.0,
                "precision": 1.0 if n_r == 0 else 0.0, "false_victim_rate": 0.0 if n_r == 0 else 1.0,
                "duplicates": 0, "false_reports": n_r, "match_errors_m": []}
    D = np.linalg.norm(R[:, None, :] - V[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(np.where(D < radius_m, D, 1e6))
    pairs = [(int(i), int(j)) for i, j in zip(ri, ci) if D[i, j] < radius_m]
    matched_r = {i for i, _ in pairs}
    dup = sum(1 for i in range(n_r) if i not in matched_r and (D[i] < radius_m).any())
    m = len(pairs)
    return {"n_reported": n_r, "n_true": n_v, "matched": m, "recall": m / n_v, "precision": m / n_r,
            "false_victim_rate": 1.0 - m / n_r, "duplicates": dup, "false_reports": n_r - m - dup,
            "match_errors_m": sorted(float(D[i, j]) for i, j in pairs)}
