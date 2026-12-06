"""DARP-style area partition + boustrophedon sweep paths + NFZ-safe transits.

Ported and cleaned from spikes/coordination/src/cov.py (own code). Method (docs/research/04-coordination.md
section 2): balanced geodesic Voronoi partition of the cells still to image (BFS over reachable cells),
cell -> argmin_k d_bfs(seed_k, cell) + w_k, with the additive weights tuned until workloads are balanced.
Additive weights on a geodesic distance keep every region connected (ties aside).

Sweep on the simulator's 10 m grid: the camera images a cell when its centre is within cover_r (15 m) of
the scout, so a scout does not visit every cell. Visit cells are chosen per region by a greedy cover:
  1. lane cells: fly cells on global lanes every lane_cells (3) rows, or columns, that image >= 1 target
     (lanes 30 m apart; the footprint across-track is 48.4 m, so neighbouring lanes overlap by 18 m);
  2. every target still not imaged gets the fly cell within cover_r that images the most remaining targets.
Lane orientation (rows or columns) is chosen per region: fewer runs wins (ties -> rows). Runs are visited
greedily (nearest run end first); transits use BFS through FLY cells only, so consecutive waypoints are
centres of 4-adjacent fly cells and the planned path keeps >= nfz_margin (15 m) from every NFZ polygon
(gridmap.py explains the margin arithmetic).

Replanning after a failure or rejoin uses ONE strategy fixed in advance ("global"): repartition all
uncovered reachable cells among the alive scouts, seeded at their current cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .gridmap import INF, GridMap

LANE_CELLS = 3            # lane spacing in cells (30 m on the 10 m grid); requires cover_r >= 1 cell


@dataclass
class Plan:
    """Per-scout cell paths and the partition that produced them."""
    paths: dict              # scout_id -> list of cells (4-adjacent consecutive)
    labels: np.ndarray       # int (n_rows, n_cols): index into `order`, -1 for cells not in todo
    order: list              # scout ids in label order
    info: dict


# ---------------------------------------------------------------------- partition
def balanced_partition(grid: GridMap, todo: np.ndarray, seeds: list, offsets=None, iters=400, tol=0.01):
    """Assign every `todo` cell to one of len(seeds) agents. Returns (labels, info)."""
    k = len(seeds)
    offsets = np.zeros(k) if offsets is None else np.asarray(offsets, float)
    idx = np.nonzero(todo)
    T = len(idx[0])
    L = np.full(grid.shape, -1, dtype=np.int64)
    if T == 0 or k == 0:
        return L, {"imbalance": 0.0, "iters": 0, "loads": [0.0] * k, "n_components": [0] * k}
    D = np.stack([grid.bfs_reach(s)[idx].astype(float) for s in seeds])   # k x T
    D[D >= INF] = 1e7
    target = (T + offsets.sum()) / k
    w = np.zeros(k)
    step = 0.5 * np.sqrt(T)
    best = None
    for it in range(iters):
        lab = np.argmin(D + w[:, None], axis=0)
        load = np.bincount(lab, minlength=k) + offsets
        err = (load - target) / max(target, 1.0)
        imb = float(np.abs(err).max())
        if best is None or imb < best[0]:
            best = (imb, lab.copy(), it)
        if imb <= tol:
            break
        w += step * err
        step *= 0.995
    imb, lab, it = best
    L[idx] = lab
    load = np.bincount(lab, minlength=k) + offsets
    comps = [int(ndimage.label(L == a, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])[1]) for a in range(k)]
    return L, {"imbalance": imb, "iters": int(it), "loads": [float(v) for v in load], "n_components": comps}


def kmeans_seeds(grid: GridMap, k: int, rng=None, iters: int = 8, mask=None, first=None) -> list:
    """Farthest-point init on geodesic distance, then snap each region's centroid to its nearest cell.
    mask: cells to spread over (default: all reachable). first: initial cell (default: random from rng)."""
    reach = grid.reach if mask is None else (mask & grid.reach)
    cells = np.argwhere(reach)
    if first is None:
        first = tuple(int(v) for v in cells[rng.integers(len(cells))])
    seeds = [tuple(first)]
    dmin = grid.bfs_reach(seeds[0]).astype(float)
    for _ in range(k - 1):
        dm = np.where(reach, dmin, -1)
        nxt = tuple(int(v) for v in np.unravel_index(np.argmax(dm), dm.shape))
        seeds.append(nxt)
        dmin = np.minimum(dmin, grid.bfs_reach(nxt))
    for _ in range(iters):
        L, _ = balanced_partition(grid, reach, seeds)
        new = []
        for a in range(k):
            pts = np.argwhere(L == a)
            if len(pts) == 0:
                new.append(seeds[a])
                continue
            cen = pts.mean(axis=0)
            new.append(tuple(int(v) for v in pts[np.argmin(((pts - cen) ** 2).sum(1))]))
        if new == seeds:
            break
        seeds = new
    return seeds


def assign_regions_hungarian(grid: GridMap, starts: list, seeds: list) -> dict:
    """Match agents (at `starts`) to region seeds minimising total geodesic transit (scipy Hungarian)."""
    C = np.array([[grid.bfs_reach(s)[sd] for sd in seeds] for s in starts], dtype=float)
    r, c = linear_sum_assignment(C)
    return dict(zip(r.tolist(), c.tolist()))


# ---------------------------------------------------------------------- sweep paths
def select_visit_cells(grid: GridMap, targets: np.ndarray, orient: str = "rows") -> tuple:
    """Greedy cover of `targets` (bool mask) by fly cells. Returns (visit mask, n_targets_not_coverable)."""
    fly = grid.fly
    T = targets & grid.coverable
    K = grid.cover_kernel
    lane = np.zeros(grid.shape, bool)
    if orient == "rows":
        lane[1::LANE_CELLS, :] = True
    else:
        lane[:, 1::LANE_CELLS] = True
    visit = fly & lane & ndimage.binary_dilation(T, structure=K)
    rem = T & ~ndimage.binary_dilation(visit, structure=K)
    offs = grid.cover_offsets
    n, m = grid.shape
    for r, c in np.argwhere(rem):
        if not rem[r, c]:
            continue
        best = None
        for dr, dc in offs:
            a, b = r + dr, c + dc
            if not (0 <= a < n and 0 <= b < m) or not fly[a, b]:
                continue
            gain = sum(1 for er, ec in offs if 0 <= a + er < n and 0 <= b + ec < m and rem[a + er, b + ec])
            key = (-gain, not lane[a, b], a, b)
            if best is None or key < best:
                best = key
        _, _, a, b = best
        visit[a, b] = True
        for er, ec in offs:
            if 0 <= a + er < n and 0 <= b + ec < m:
                rem[a + er, b + ec] = False
    return visit, int((targets & ~grid.coverable).sum())


def runs_of(mask: np.ndarray, orient: str = "rows") -> list:
    """Maximal straight runs of True cells along rows (orient "rows") or columns: list of cell lists."""
    runs = []
    M = mask if orient == "rows" else mask.T
    for i in range(M.shape[0]):
        row = M[i]
        j, m = 0, len(row)
        while j < m:
            if row[j]:
                j0 = j
                while j + 1 < m and row[j + 1]:
                    j += 1
                runs.append([(i, k) if orient == "rows" else (k, i) for k in range(j0, j + 1)])
            j += 1
    return runs


def boustrophedon_path(grid: GridMap, visit: np.ndarray, start, orient: str = "rows") -> list:
    """Lawnmower over the `visit` cells from `start`. Next run = unvisited run whose nearer end is
    geodesically closest (ties -> lower cell index). Transits use BFS through fly cells only."""
    start = tuple(start)
    runs = runs_of(visit, orient)
    done = np.zeros(len(runs), bool)
    path = [start]
    visited = {start}
    cur = start
    while not done.all():
        d = grid.bfs(cur)
        best = None
        for i, run in enumerate(runs):
            if done[i]:
                continue
            for rv in (False, True):
                end = run[-1] if rv else run[0]
                key = (int(d[end]), end)
                if best is None or key < best[0]:
                    best = (key, i, rv)
        (dist, _), i, rv = best
        done[i] = True
        if dist >= INF:
            continue                                   # not connected through fly cells (should not happen)
        run = runs[i][::-1] if rv else runs[i]
        seg = grid.bfs_path(cur, run[0])[1:]
        path += seg + run[1:]
        visited.update(seg)
        visited.update(run)
        cur = run[-1]
        for j, other in enumerate(runs):
            if not done[j] and all(c in visited for c in other):
                done[j] = True
    return path


def region_path(grid: GridMap, targets: np.ndarray, start) -> tuple:
    """Visit cells + lawnmower for one region, orientation chosen by fewer runs. Returns (path, info)."""
    best = None
    for orient in ("rows", "cols"):
        visit, n_unc = select_visit_cells(grid, targets, orient)
        n_runs = len(runs_of(visit, orient))
        key = (n_runs, orient != "rows")
        if best is None or key < best[0]:
            best = (key, orient, visit, n_unc)
    _, orient, visit, n_unc = best
    path = boustrophedon_path(grid, visit, start, orient) if visit.any() else [tuple(start)]
    return path, {"orient": orient, "n_visit": int(visit.sum()), "n_runs": best[0][0], "n_not_coverable": n_unc}


def compress(cells: list) -> list:
    """Drop interior cells of straight runs; keep turning points (and both ends)."""
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    for prev, cur, nxt in zip(cells, cells[1:], cells[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            out.append(cur)
    out.append(cells[-1])
    return out


def cells_to_waypoints(grid: GridMap, cells: list, z: float) -> tuple:
    """Compressed cell path -> ((x, y, z), ...) at cell centres."""
    return tuple((*grid.center(c), float(z)) for c in compress(cells))


def plan_transit(grid: GridMap, from_xy, to_xy, z: float) -> list:
    """NFZ-safe route from from_xy to to_xy: nearest fly cell centre -> BFS cell path over fly cells -> to_xy.

    Middle legs join 4-adjacent fly cell centres. to_xy itself is appended only if it is a safe point (inside
    a fly cell and >= fly_clear_m from every NFZ); otherwise the route ends at the nearest fly cell centre."""
    a = grid.nearest_fly_cell(*from_xy[:2])
    b = grid.nearest_fly_cell(*to_xy[:2])
    cells = grid.bfs_path(a, b)
    wps = [(*grid.center(c), float(z)) for c in compress(cells)]
    if grid.cell_of(*to_xy[:2]) == b and grid.safe_point(float(to_xy[0]), float(to_xy[1])):
        wps.append((float(to_xy[0]), float(to_xy[1]), float(z)))
    return wps


# ---------------------------------------------------------------------- full plans
TURN_COST_STEPS = 2.0      # a 90-degree turn costs about 2.5 s at 8 m/s, 4 m/s^2 = 2 cell steps of 1.25 s


def path_cost(path: list) -> float:
    """Flight-time proxy of a 4-adjacent cell path in cell steps (10 m = 1.25 s): steps + turn penalty."""
    steps = max(len(path) - 1, 0)
    turns = sum(1 for p, q, r in zip(path, path[1:], path[2:])
                if (q[0] - p[0], q[1] - p[1]) != (r[0] - q[0], r[1] - q[1]))
    return steps + TURN_COST_STEPS * turns


def _balanced_plan(grid, todo, seeds, starts, offsets, iters, tol, outer=5, tol_cost=0.05):
    """Partition balanced on cell counts (inner loop), then re-weighted on the resulting path costs (outer
    loop): a region whose lawnmower costs more than the mean gets a positive load offset, so it shrinks.
    Keeps the plan with the smallest makespan (max path cost)."""
    k = len(seeds)
    T = int(todo.sum())
    off = np.asarray(offsets, float)
    best = None
    for it in range(outer):
        L, info = balanced_partition(grid, todo, seeds, offsets=off, iters=iters, tol=tol)
        paths, reg = [], []
        for a in range(k):
            if (L == a).any():
                pth, ri = region_path(grid, L == a, starts[a])
            else:
                pth, ri = [tuple(starts[a])], {"n_visit": 0}
            paths.append(pth)
            reg.append(ri)
        costs = np.array([path_cost(p) for p in paths])
        mk = float(costs.max())
        if best is None or mk < best[0]:
            best = (mk, L, dict(info, outer_iters=it + 1), paths, reg, costs)
        mean = float(costs.mean())
        if k < 2 or (mk - mean) / max(mean, 1.0) <= tol_cost:
            break
        rho = T / max(float(costs.sum()), 1.0)            # target cells imaged per cell step
        off = off + 0.7 * rho * (costs - mean)
    return best


def plan_initial(grid: GridMap, starts: dict, rng: np.random.Generator, iters=400, tol=0.01) -> Plan:
    """Partition all coverable reachable cells among scouts starting at `starts` (scout_id -> (x, y))."""
    ids = list(starts)
    start_cells = [grid.nearest_fly_cell(*starts[s][:2]) for s in ids]
    todo = grid.coverable
    seeds = kmeans_seeds(grid, len(ids), rng)
    match = assign_regions_hungarian(grid, start_cells, seeds)
    seeds = [seeds[match[a]] for a in range(len(ids))]
    mk, L, info, paths, reg, costs = _balanced_plan(grid, todo, seeds, start_cells, np.zeros(len(ids)), iters, tol)
    info = dict(info, n_todo=int(todo.sum()), regions=dict(zip(ids, reg)), path_cost=[float(c) for c in costs],
                n_reach_not_coverable=int((grid.reach & ~grid.coverable).sum()))
    return Plan(paths=dict(zip(ids, paths)), labels=L, order=ids, info=info)


def plan_global_replan(grid: GridMap, todo: np.ndarray, positions: dict, iters=400, tol=0.01) -> Plan:
    """The fixed failure/rejoin/rebalance strategy: repartition ALL uncovered coverable cells (`todo`) among
    the alive scouts in `positions` (scout_id -> (x, y)). Region seeds are k-means centres of `todo` (seeding
    at the scouts' own cells cannot balance when two scouts are close: on a BFS grid the distance difference
    to two nearby seeds takes only a few integer values); scouts are matched to regions by Hungarian on
    transit distance, and the outer loop balances the resulting path costs, transit included."""
    ids = list(positions)
    cells = [grid.nearest_fly_cell(*positions[s][:2]) for s in ids]
    todo = todo & grid.coverable
    if not todo.any():
        L = np.full(grid.shape, -1, dtype=np.int64)
        return Plan(paths={s: [c] for s, c in zip(ids, cells)}, labels=L, order=ids,
                    info={"imbalance": 0.0, "loads": [0.0] * len(ids), "n_todo": 0, "path_cost": [0.0] * len(ids),
                          "regions": {s: {"n_visit": 0} for s in ids}})
    tc = np.argwhere(todo)
    d0 = grid.bfs_reach(cells[0])[todo]
    first = tuple(int(v) for v in tc[int(np.argmin(d0))])          # deterministic: todo cell nearest scout 0
    k = min(len(ids), len(tc))
    seeds = kmeans_seeds(grid, k, mask=todo, first=first)
    if k < len(ids):
        seeds = seeds + [cells[a] for a in range(k, len(ids))]
    match = assign_regions_hungarian(grid, cells, seeds)
    seeds = [seeds[match[a]] for a in range(len(ids))]
    mk, L, info, paths, reg, costs = _balanced_plan(grid, todo, seeds, cells, np.zeros(len(ids)), iters, tol)
    info = dict(info, n_todo=int(todo.sum()), regions=dict(zip(ids, reg)), path_cost=[float(c) for c in costs])
    return Plan(paths=dict(zip(ids, paths)), labels=L, order=ids, info=info)


def check_path(grid: GridMap, path: list) -> tuple:
    """(all consecutive cells 4-adjacent, all cells flyable)."""
    ok_adj = all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(path, path[1:]))
    ok_fly = all(bool(grid.fly[p]) for p in path)
    return ok_adj, ok_fly
