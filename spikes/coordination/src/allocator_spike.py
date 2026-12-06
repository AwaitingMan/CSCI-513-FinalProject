"""Confirmation-task allocation spike: Hungarian (scipy.optimize.linear_sum_assignment) vs greedy.

Each allocation round: scouts S (alive, not already on a confirm task), open confirm tasks T.
cost[s, t] = geodesic detour = d(pos_s, target_t) + d(target_t, pos_s)  (fly out, hover, return to resume sweep)
           + hover time. At most one task per scout per round; leftovers wait for the next round.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))
import cov  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
HOVER = 5  # steps spent at the target


def greedy(C):
    C = C.copy().astype(float)
    pairs = []
    for _ in range(min(C.shape)):
        i, j = np.unravel_index(np.argmin(C), C.shape)   # argmin -> deterministic lowest-index tie-break
        pairs.append((int(i), int(j)))
        C[i, :] = np.inf; C[:, j] = np.inf
    return pairs


def hungarian(C):
    r, c = linear_sum_assignment(C)
    return list(zip(r.tolist(), c.tolist()))


def main():
    rng = np.random.default_rng(42)
    world = cov.make_world(50, 7)
    cells = np.argwhere(world.reach)
    stats = {"instances": 0, "greedy_suboptimal": 0, "cost_ratio": [], "t_hung_ms": [], "t_greedy_ms": []}
    example = None
    for inst in range(500):
        k = 3
        m = int(rng.integers(1, 7))
        scouts = [tuple(cells[i]) for i in rng.choice(len(cells), k, replace=False)]
        tasks = [tuple(cells[i]) for i in rng.choice(len(cells), m, replace=False)]
        D = [cov.bfs(world.reach, s) for s in scouts]
        C = np.array([[2 * D[a][t] + HOVER for t in tasks] for a in range(k)], float)
        t0 = time.perf_counter(); h = hungarian(C); t1 = time.perf_counter(); g = greedy(C); t2 = time.perf_counter()
        ch = sum(C[i, j] for i, j in h); cg = sum(C[i, j] for i, j in g)
        stats["instances"] += 1
        stats["greedy_suboptimal"] += int(cg > ch + 1e-9)
        stats["cost_ratio"].append(cg / ch)
        stats["t_hung_ms"].append((t1 - t0) * 1e3); stats["t_greedy_ms"].append((t2 - t1) * 1e3)
        if example is None and cg > ch * 1.1:
            example = {"scouts": scouts, "tasks": tasks, "cost": C.tolist(), "hungarian": h, "greedy": g,
                       "hungarian_cost": ch, "greedy_cost": cg}
    cr = np.array(stats["cost_ratio"])
    out = {"instances": stats["instances"], "frac_greedy_suboptimal": round(stats["greedy_suboptimal"] / stats["instances"], 3),
           "greedy_over_hungarian_mean": round(float(cr.mean()), 4), "greedy_over_hungarian_max": round(float(cr.max()), 3),
           "hungarian_ms_max": round(max(stats["t_hung_ms"]), 3), "greedy_ms_max": round(max(stats["t_greedy_ms"]), 3),
           "example_where_greedy_worse": example}
    (OUT / "allocator_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "example_where_greedy_worse"}, indent=1))
    print("example:", json.dumps(example, default=str)[:600])


if __name__ == "__main__":
    main()
