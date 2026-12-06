"""Hungarian allocation (scipy.optimize.linear_sum_assignment) for search regions and confirm tasks.

docs/research/04-coordination.md section 3: Hungarian beat greedy (greedy suboptimal in 18.6 % of 500
instances, up to 1.75x cost); one confirm task per free scout per round; rectangular matrices allowed,
unassigned tasks wait for the next round. Cost = geodesic detour time out and back + hover, plus a penalty
if the scout has already seen the track (03 section 6.2: prefer an independent GPS error).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e9


def hungarian(cost: np.ndarray) -> list:
    """Min-cost assignment; pairs with cost >= BIG are dropped. Returns [(row, col), ...]."""
    cost = np.asarray(cost, float)
    if cost.size == 0:
        return []
    r, c = linear_sum_assignment(np.minimum(cost, BIG))
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] < BIG]


def confirm_cost_matrix(grid, scouts: list, targets: list, cruise_mps: float, hover_s: float,
                        seen: list, seen_penalty_s: float) -> np.ndarray:
    """scouts: [(scout_id, (x, y))]; targets: [(x, y)]; seen[j]: set of scout ids that saw target j.
    Returns seconds: 2 * geodesic path length / cruise + hover (+ penalty)."""
    C = np.full((len(scouts), len(targets)), BIG)
    for i, (sid, pos) in enumerate(scouts):
        d = grid.bfs(grid.nearest_fly_cell(*pos))
        for j, tgt in enumerate(targets):
            cell = grid.nearest_fly_cell(*tgt)
            if d[cell] >= 10**8:
                continue
            C[i, j] = 2.0 * d[cell] * grid.cell_m / cruise_mps + hover_s + (seen_penalty_s if sid in seen[j] else 0.0)
    return C
