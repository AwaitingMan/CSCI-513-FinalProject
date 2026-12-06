"""Coverage spike library (own code, no third-party planner code).

Grid conventions: cell (r, c); value codes in `grid`:
  0 = free, 1 = obstacle (building), 2 = no-fly zone (NFZ).
Reachable cells = free cells 4-connected to the base cell. Only reachable cells must be covered
and only reachable cells may be flown through (NFZ compliance by construction).

Partition method: "balanced geodesic Voronoi" (DARP-like):
  cell c -> argmin_k  d_geo(seed_k, c) + w_k
with additive weights w_k tuned iteratively so workloads are balanced. With *additive* weights on a
geodesic (BFS) distance every region is connected (each cell's shortest path back to its seed stays in
the same region, ties aside), which is the property DARP enforces with its connectivity multiplier.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon

FREE, OBST, NFZ = 0, 1, 2
NBRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
INF = 10**9


# ----------------------------------------------------------------------------- map generation
@dataclass
class World:
    grid: np.ndarray            # int8 codes
    reach: np.ndarray           # bool, reachable cells
    base: tuple                 # (r, c) launch cell
    nfz_polys: list = field(default_factory=list)


def make_world(n: int, seed: int, obstacle_density=0.10, n_nfz=3) -> World:
    rng = np.random.default_rng(seed)
    grid = np.zeros((n, n), dtype=np.int8)
    # rectangular "buildings" until density reached
    target = obstacle_density * n * n
    while (grid == OBST).sum() < target:
        h, w = rng.integers(2, max(3, n // 8), size=2)
        r, c = rng.integers(0, n - h), rng.integers(0, n - w)
        grid[r:r + h, c:c + w] = OBST
    # NFZ: random convex polygons (shapely), rasterised by cell centre
    polys = []
    for _ in range(n_nfz):
        cx, cy = rng.uniform(0.2 * n, 0.8 * n, size=2)
        rad = rng.uniform(0.06 * n, 0.12 * n)
        k = rng.integers(5, 8)
        ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
        pts = [(cx + rad * np.cos(a) * rng.uniform(0.7, 1.0), cy + rad * np.sin(a) * rng.uniform(0.7, 1.0)) for a in ang]
        poly = Polygon(pts).convex_hull
        polys.append(poly)
        minx, miny, maxx, maxy = (int(v) for v in poly.bounds)
        for r in range(max(0, miny - 1), min(n, maxy + 2)):
            for c in range(max(0, minx - 1), min(n, maxx + 2)):
                if poly.intersects(Point(c + 0.5, r + 0.5).buffer(0.5, cap_style=3)):
                    grid[r, c] = NFZ
    base = (n - 1, 0)
    grid[n - 3:, :3] = FREE  # clear launch pad area (bottom-left corner)
    free = grid == FREE
    lab, _ = ndimage.label(free)
    reach = lab == lab[base]
    return World(grid=grid, reach=reach, base=base, nfz_polys=polys)


# ----------------------------------------------------------------------------- geodesic tools
def bfs(reach: np.ndarray, src) -> np.ndarray:
    """4-connected BFS distance (in cells) over reachable cells; INF elsewhere."""
    n, m = reach.shape
    d = np.full((n, m), INF, dtype=np.int64)
    if not reach[src]:
        raise ValueError(f"source {src} not reachable")
    d[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        nd = d[r, c] + 1
        for dr, dc in NBRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < m and reach[rr, cc] and d[rr, cc] > nd:
                d[rr, cc] = nd
                q.append((rr, cc))
    return d


def bfs_path(reach, src, dst):
    """Shortest 4-connected path src->dst through reachable cells (list incl. both ends)."""
    if src == dst:
        return [src]
    d = bfs(reach, dst)
    if d[src] >= INF:
        raise ValueError("unreachable")
    path = [src]
    cur = src
    while cur != dst:
        r, c = cur
        for dr, dc in NBRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < d.shape[0] and 0 <= cc < d.shape[1] and d[rr, cc] == d[r, c] - 1:
                cur = (rr, cc)
                break
        path.append(cur)
    return path


# ----------------------------------------------------------------------------- partition
def balanced_partition(reach, todo, seeds, offsets=None, iters=400, tol=0.01):
    """Assign every `todo` cell to one of len(seeds) agents.

    todo    : bool mask of cells that still need covering (subset of reach)
    seeds   : list of (r, c) region seeds (current agent positions or k-means seeds)
    offsets : extra fixed workload per agent (e.g. transit to the seed), in cells
    Returns (label array with -1 for non-todo cells, info dict).
    """
    k = len(seeds)
    offsets = np.zeros(k) if offsets is None else np.asarray(offsets, float)
    D = np.stack([bfs(reach, s) for s in seeds]).astype(float)   # k x n x m
    idx = np.nonzero(todo)
    Dt = D[:, idx[0], idx[1]]                                       # k x T
    T = Dt.shape[1]
    target = (T + offsets.sum()) / k
    w = np.zeros(k)
    step = 0.5 * np.sqrt(T)
    best = None
    for it in range(iters):
        lab = np.argmin(Dt + w[:, None], axis=0)
        load = np.bincount(lab, minlength=k) + offsets
        err = (load - target) / max(target, 1)
        imb = np.abs(err).max()
        if best is None or imb < best[0]:
            best = (imb, lab.copy(), it)
        if imb <= tol:
            break
        w += step * err
        step *= 0.995
    imb, lab, it = best
    L = np.full(reach.shape, -1, dtype=np.int64)
    L[idx] = lab
    load = np.bincount(lab, minlength=k) + offsets
    connected = [int(ndimage.label(L == a)[1]) for a in range(k)]
    return L, {"imbalance": float(imb), "iters": it, "loads": load.tolist(), "n_components": connected}


def kmeans_seeds(reach, k, rng, iters=8):
    """Geodesic-ish k-means seeds: farthest-point init, then snap Euclidean centroid of each region
    to its nearest region cell (cheap medoid approximation)."""
    cells = np.argwhere(reach)
    first = tuple(cells[rng.integers(len(cells))])
    seeds = [first]
    dmin = bfs(reach, first).astype(float)
    for _ in range(k - 1):
        dm = np.where(reach, dmin, -1)
        nxt = tuple(np.unravel_index(np.argmax(dm), dm.shape))
        seeds.append(nxt)
        dmin = np.minimum(dmin, bfs(reach, nxt))
    for _ in range(iters):
        L, _ = balanced_partition(reach, reach, seeds)
        new = []
        for a in range(k):
            pts = np.argwhere(L == a)
            cen = pts.mean(axis=0)
            new.append(tuple(pts[np.argmin(((pts - cen) ** 2).sum(1))]))
        if new == seeds:
            break
        seeds = new
    return seeds


def assign_regions_hungarian(reach, starts, seeds):
    """Match agents (at `starts`) to region seeds minimising total geodesic transit (scipy Hungarian)."""
    C = np.array([[bfs(reach, s)[sd] for sd in seeds] for s in starts], dtype=float)
    r, c = linear_sum_assignment(C)
    return dict(zip(r.tolist(), c.tolist())), C


# ----------------------------------------------------------------------------- sweep paths
def row_runs(mask):
    """Maximal horizontal runs of True cells: list of (row, c0, c1) inclusive."""
    runs = []
    for r in range(mask.shape[0]):
        row = mask[r]
        c = 0
        m = len(row)
        while c < m:
            if row[c]:
                c0 = c
                while c + 1 < m and row[c + 1]:
                    c += 1
                runs.append((r, c0, c))
            c += 1
    return runs


def boustrophedon_path(reach, region, start):
    """Lawnmower over `region` (bool mask) starting at `start`.

    Sweep lines are horizontal row runs. Next run = the unvisited run whose nearer endpoint is
    geodesically closest (ties -> lower row); transits use BFS through reachable cells only, so the
    path never enters an obstacle or NFZ cell. Returns list of cells (4-adjacent consecutive).
    """
    runs = row_runs(region)
    done = np.zeros(len(runs), bool)
    path = [start]
    cur = start
    while not done.all():
        d = bfs(reach, cur)
        best = None
        for i, (r, c0, c1) in enumerate(runs):
            if done[i]:
                continue
            for end, other in (((r, c0), (r, c1)), ((r, c1), (r, c0))):
                key = (d[end], r)
                if best is None or key < best[0]:
                    best = (key, i, end, other)
        _, i, entry, exitc = best
        seg = bfs_path(reach, cur, entry)[1:]
        r = entry[0]
        step = 1 if exitc[1] >= entry[1] else -1
        sweep = [(r, c) for c in range(entry[1], exitc[1] + step, step)][1:]
        path += seg + sweep
        cur = exitc
        done[i] = True
        # runs fully covered incidentally by transit are also done
        visited = set(path)
        for j, (rr, a, b) in enumerate(runs):
            if not done[j] and all((rr, cc) in visited for cc in range(a, b + 1)):
                done[j] = True
    return path


def check_path(reach, path):
    ok_adj = all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(path, path[1:]))
    ok_reach = all(reach[p] for p in path)
    return ok_adj, ok_reach


# ----------------------------------------------------------------------------- mission simulation
def plan_initial(world, k, rng, n_pads=None):
    """Return pads (start cells), seeds, labels, per-agent paths (pad -> region sweep)."""
    reach = world.reach
    br, bc = world.base
    pads = [(br, bc + 2 * a) if reach[br, bc + 2 * a] else world.base for a in range(k)]  # pads 2 cells apart
    seeds = kmeans_seeds(reach, k, rng)
    match, _ = assign_regions_hungarian(reach, pads, seeds)
    seeds = [seeds[match[a]] for a in range(k)]
    offsets = [bfs(reach, pads[a])[seeds[a]] for a in range(k)]
    L, info = balanced_partition(reach, reach, seeds, offsets=offsets)
    paths = [boustrophedon_path(reach, L == a, pads[a]) for a in range(k)]
    return pads, seeds, L, paths, info


def simulate(world, paths, kill=None, detect_delay=0, strategy="global"):
    """Discrete-time simulation, 1 step = 1 cell move.

    kill = (agent, t_kill): agent stops at step t_kill (crash). The coordinator learns it at
    t_kill + detect_delay (heartbeat timeout) and replans.
    strategy: "global" = repartition ALL uncovered reachable cells among survivors from their
              current positions; "orphan" = only the dead agent's uncovered cells are split among
              survivors and appended after their own remaining sweep.
    Returns dict with coverage curve, makespan, final paths, replan info.
    """
    reach = world.reach
    k = len(paths)
    paths = [list(p) for p in paths]
    covered = np.zeros_like(reach)
    pos = [p[0] for p in paths]
    for p in pos:
        covered[p] = True
    alive = [True] * k
    ptr = [0] * k
    curve = []
    t = 0
    total = reach.sum()
    replan = None
    trail = [[p[0]] for p in paths]
    Lafter = None
    while True:
        if kill is not None and t == kill[1]:
            alive[kill[0]] = False
        if kill is not None and replan is None and t == kill[1] + detect_delay:
            surv = [a for a in range(k) if alive[a]]
            dead = kill[0]
            if not (reach & ~covered).any():
                replan = {"t": t, "survivors": surv, "noop": True}
            elif strategy == "global":
                todo = reach & ~covered
                seeds = [pos[a] for a in surv]
                L, info = balanced_partition(reach, todo, seeds)
                for j, a in enumerate(surv):
                    paths[a] = paths[a][:ptr[a] + 1] + boustrophedon_path(reach, (L == j), pos[a])[1:]
            else:  # orphan
                remaining_dead = set(paths[dead][ptr[dead] + 1:])
                todo = np.zeros_like(reach)
                for c in remaining_dead:
                    if not covered[c]:
                        todo[c] = True
                if not todo.any():
                    todo = None
            if replan is None and strategy == "orphan" and todo is None:
                replan = {"t": t, "survivors": surv, "noop": True}
            elif replan is None and strategy == "orphan":
                ends = [paths[a][-1] for a in surv]
                offsets = [len(paths[a]) - 1 - ptr[a] for a in surv]
                L, info = balanced_partition(reach, todo, ends, offsets=offsets)
                for j, a in enumerate(surv):
                    if (L == j).any():
                        paths[a] = paths[a] + boustrophedon_path(reach, (L == j), paths[a][-1])[1:]
            if replan is None:
                Lafter = L
                replan = {"t": t, "survivors": surv, **info}
        moved = False
        for a in range(k):
            if alive[a] and ptr[a] + 1 < len(paths[a]):
                ptr[a] += 1
                pos[a] = paths[a][ptr[a]]
                covered[pos[a]] = True
                trail[a].append(pos[a])
                moved = True
        curve.append(covered[reach].sum() / total)
        t += 1
        if not moved and (kill is None or replan is not None or t > kill[1] + detect_delay):
            break
        if t > 50 * total:
            raise RuntimeError("did not terminate")
    return {"curve": np.array(curve), "makespan": t, "final_cov": curve[-1], "trail": trail,
            "replan": replan, "L_after": Lafter, "paths": paths}
