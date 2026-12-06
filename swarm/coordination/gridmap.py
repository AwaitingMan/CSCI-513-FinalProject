"""Mission grid: the shared reachable-cell definition, the NFZ-safe flyable mask, and geodesic (BFS) tools.

Ported and cleaned from spikes/coordination/src/cov.py (own code; DARP idea cited, no DARP code).

Frame and grid conventions are the simulator's (swarm/sim/scenario.py, docs/PLAN.md section 5): ENU metres,
origin at the map's south-west corner; cell (r, c) covers x in [c*cell_m, (c+1)*cell_m) and
y in [r*cell_m, (r+1)*cell_m); row 0 is the south edge; codes FREE = 0, OBST = 1, NFZ = 2 with a
conservative NFZ raster; cell_m = 10 m in the simulator.

Three cell sets, each with one job:
  reach      = swarm.sim.scenario.reachable_cells(codes, base_cell). THE coverage denominator, used by the
               coordinator's coverage map and by the scorer (one definition, imported, never re-implemented).
  fly        = reach cells whose CENTRE is at least nfz_margin_m + nfz_extra_m from every NFZ polygon, then the
               4-connected component containing the base cell. Every planned waypoint and transit joins centres
               of 4-adjacent fly cells (or ends at a point checked against the same margin), so the planned path
               keeps >= nfz_margin_m (15 m, coordinator requirement: the autopilot steers on GNSS with 2.12 m per
               axis slowly varying error). nfz_extra_m (2 m) pays for the dip of a 10 m segment between two
               centres (sqrt(17^2 - 5^2) = 16.2 m) and for corner cutting at the 1.5 m arrival radius.
  coverable  = reach cells whose centre lies within cover_r_m of some fly cell centre: the cells the camera can
               be planned to image without entering the NFZ margin. Reach cells that are not coverable are
               reported, never silently dropped from the denominator.
Obstacles are blocked for scouts (they are taller than the survey altitude) but get no extra margin: the
simulator does not model obstacle collisions (stated limitation).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
from scipy import ndimage
from shapely.geometry import Point, Polygon, box

from swarm.sim.scenario import FREE, NFZ, OBST
from swarm.sim.scenario import reachable_cells as sim_reachable_cells

INF = 10**9
NBRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class GridMap:
    """Static mission map known to the coordinator and to every scout (pre-loaded public mission data)."""
    cell_m: float
    n_rows: int                      # along y (north)
    n_cols: int                      # along x (east)
    codes: np.ndarray                # int8 (n_rows, n_cols): FREE / OBST / NFZ (simulator codes)
    base_xy: tuple                   # launch point (x, y) of the coordinator; its cell defines reachability
    nfz_polys: tuple = ()            # NFZ polygons as tuples of (x, y) vertices, metres
    nfz_margin_m: float = 15.0       # required clearance of planned paths from NFZ polygons
    nfz_extra_m: float = 2.0         # extra centre clearance for segment dip and corner cutting (see module doc)
    cover_r_m: float = 15.0          # planning footprint radius at survey altitude (see params.cover_r_m)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_public(pub, nfz_margin_m: float = 15.0, nfz_extra_m: float = 2.0, cover_r_m: float = 15.0) -> "GridMap":
        """From the simulator's PublicScenario (public map data only; never touches swarm.sim.truth)."""
        from swarm.interfaces import COORD_ID
        n_rows, n_cols = pub.grid.shape
        g = GridMap(cell_m=float(pub.cell_m), n_rows=int(n_rows), n_cols=int(n_cols),
                    codes=np.asarray(pub.grid, dtype=np.int8).copy(),
                    base_xy=tuple(float(v) for v in pub.launch[COORD_ID][:2]),
                    nfz_polys=tuple(tuple((float(x), float(y)) for x, y in z.vertices) for z in pub.nfz),
                    nfz_margin_m=nfz_margin_m, nfz_extra_m=nfz_extra_m, cover_r_m=cover_r_m)
        if tuple(g.base_cell) != tuple(pub.base_cell):
            raise ValueError(f"base cell mismatch {g.base_cell} vs {pub.base_cell}")
        if not np.array_equal(g.reach, pub.reachable):
            raise ValueError("reachable set differs from PublicScenario.reachable")
        return g

    @staticmethod
    def from_polygons(width_m: float, height_m: float, cell_m: float, base_xy: Sequence[float],
                      nfz_polys: Iterable = (), obstacle_polys: Iterable = (),
                      obstacle_cells: Optional[np.ndarray] = None, nfz_margin_m: float = 15.0,
                      nfz_extra_m: float = 2.0, cover_r_m: float = 15.0) -> "GridMap":
        """Unit-test constructor: rasterise polygons with the simulator's conservative rule (any cell whose
        closed square touches a polygon gets the code)."""
        n_cols = int(np.ceil(width_m / cell_m - 1e-9))
        n_rows = int(np.ceil(height_m / cell_m - 1e-9))
        nfz_polys = list(nfz_polys)
        codes = np.full((n_rows, n_cols), FREE, dtype=np.int8)
        codes[_raster(obstacle_polys, n_rows, n_cols, cell_m)] = OBST
        if obstacle_cells is not None:
            if obstacle_cells.shape != (n_rows, n_cols):
                raise ValueError(f"obstacle_cells shape {obstacle_cells.shape} != {(n_rows, n_cols)}")
            codes[obstacle_cells.astype(bool)] = OBST
        codes[_raster(nfz_polys, n_rows, n_cols, cell_m)] = NFZ
        polys = tuple(tuple((float(x), float(y)) for x, y in _coords(p)) for p in nfz_polys)
        return GridMap(cell_m=float(cell_m), n_rows=n_rows, n_cols=n_cols, codes=codes,
                       base_xy=(float(base_xy[0]), float(base_xy[1])), nfz_polys=polys,
                       nfz_margin_m=nfz_margin_m, nfz_extra_m=nfz_extra_m, cover_r_m=cover_r_m)

    # ------------------------------------------------------------------ geometry
    @property
    def shape(self):
        return (self.n_rows, self.n_cols)

    @property
    def blocked(self) -> np.ndarray:
        return self.codes == OBST

    @property
    def nfz(self) -> np.ndarray:
        return self.codes == NFZ

    def cell_of(self, x: float, y: float) -> tuple:
        """Cell containing (x, y), clipped to the map (same rule as PublicScenario.cell_of)."""
        c = int(np.clip(np.floor(x / self.cell_m), 0, self.n_cols - 1))
        r = int(np.clip(np.floor(y / self.cell_m), 0, self.n_rows - 1))
        return (r, c)

    def in_map(self, x: float, y: float) -> bool:
        return 0.0 <= x < self.n_cols * self.cell_m and 0.0 <= y < self.n_rows * self.cell_m

    def center(self, cell) -> tuple:
        r, c = cell
        return ((c + 0.5) * self.cell_m, (r + 0.5) * self.cell_m)

    @property
    def base_cell(self) -> tuple:
        return self.cell_of(*self.base_xy)

    # ------------------------------------------------------------------ the three cell sets
    @property
    def reach(self) -> np.ndarray:
        if "reach" not in self._cache:
            self._cache["reach"] = reachable_cells(self)
        return self._cache["reach"]

    @property
    def nfz_dist(self) -> np.ndarray:
        """Signed distance (m) from each cell centre to the nearest NFZ polygon (negative inside; inf if none)."""
        if "nfz_dist" not in self._cache:
            d = np.full(self.shape, np.inf)
            if self.nfz_polys:
                polys = [Polygon(p) for p in self.nfz_polys]
                for r in range(self.n_rows):
                    for c in range(self.n_cols):
                        d[r, c] = _signed_dist(polys, *self.center((r, c)))
            self._cache["nfz_dist"] = d
        return self._cache["nfz_dist"]

    @property
    def fly_clear_m(self) -> float:
        return self.nfz_margin_m + self.nfz_extra_m

    @property
    def fly(self) -> np.ndarray:
        if "fly" not in self._cache:
            ok = self.reach & (self.nfz_dist >= self.fly_clear_m)
            b = self.base_cell
            if not ok[b]:
                raise ValueError(f"base cell {b} is not flyable (NFZ margin)")
            lab, _ = ndimage.label(ok, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
            self._cache["fly"] = lab == lab[b]
        return self._cache["fly"]

    @property
    def cover_kernel(self) -> np.ndarray:
        """bool (2k+1, 2k+1): cell offsets whose centre distance is <= cover_r_m."""
        if "kernel" not in self._cache:
            k = int(np.floor(self.cover_r_m / self.cell_m + 1e-9))
            dr, dc = np.mgrid[-k:k + 1, -k:k + 1]
            self._cache["kernel"] = np.hypot(dr, dc) * self.cell_m <= self.cover_r_m + 1e-9
        return self._cache["kernel"]

    @property
    def cover_offsets(self) -> list:
        K = self.cover_kernel
        k = K.shape[0] // 2
        return [(int(a) - k, int(b) - k) for a, b in np.argwhere(K)]

    @property
    def coverable(self) -> np.ndarray:
        if "coverable" not in self._cache:
            self._cache["coverable"] = self.reach & ndimage.binary_dilation(self.fly, structure=self.cover_kernel)
        return self._cache["coverable"]

    def safe_point(self, x: float, y: float) -> bool:
        """True if (x, y) may be a planned waypoint: inside a fly cell and >= fly_clear_m from every NFZ."""
        if not self.in_map(x, y) or not self.fly[self.cell_of(x, y)]:
            return False
        return nfz_signed_distance(self, x, y) >= self.fly_clear_m

    # ------------------------------------------------------------------ geodesic tools
    def bfs(self, src) -> np.ndarray:
        """4-connected BFS distance (cells) over FLY cells from `src` (navigation); INF elsewhere. Cached."""
        return self._bfs("fly", self.fly, src)

    def bfs_reach(self, src) -> np.ndarray:
        """4-connected BFS distance (cells) over REACH cells (partition geometry). Cached."""
        return self._bfs("reach", self.reach, src)

    def _bfs(self, name, mask, src) -> np.ndarray:
        src = (int(src[0]), int(src[1]))
        cache = self._cache.setdefault("bfs_" + name, {})
        d = cache.get(src)
        if d is None:
            d = _bfs(mask, src)
            if len(cache) > 4096:
                cache.clear()
            cache[src] = d
        return d

    def bfs_path(self, src, dst) -> list:
        """Shortest 4-connected cell path src -> dst through FLY cells (both ends included).
        Deterministic tie-break: neighbour order NBRS."""
        src, dst = tuple(src), tuple(dst)
        if src == dst:
            return [src]
        d = self.bfs(dst)
        if d[src] >= INF:
            raise ValueError(f"{dst} unreachable from {src}")
        path, cur = [src], src
        while cur != dst:
            r, c = cur
            for dr, dc in NBRS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.n_rows and 0 <= cc < self.n_cols and d[rr, cc] == d[r, c] - 1:
                    cur = (rr, cc)
                    break
            path.append(cur)
        return path

    def nearest_fly_cell(self, x: float, y: float) -> tuple:
        """Fly cell nearest (Euclidean, centre to point) to (x, y). Ties -> lowest (r, c)."""
        cell = self.cell_of(x, y)
        if self.in_map(x, y) and self.fly[cell]:
            return cell
        rc = self._cache.get("fly_rc")
        if rc is None:
            rc = self._cache["fly_rc"] = np.argwhere(self.fly)
        cx = (rc[:, 1] + 0.5) * self.cell_m
        cy = (rc[:, 0] + 0.5) * self.cell_m
        i = int(np.argmin((cx - x) ** 2 + (cy - y) ** 2))
        return (int(rc[i, 0]), int(rc[i, 1]))

    def cells_on_segment(self, a, b) -> list:
        """Cells touched by the segment a -> b (sampled at cell/4), in order, without repeats."""
        a = np.asarray(a[:2], float)
        b = np.asarray(b[:2], float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / (self.cell_m / 4.0))))
        out = []
        for k in range(n + 1):
            p = a + (b - a) * k / n
            if not self.in_map(p[0], p[1]):
                continue
            cell = self.cell_of(p[0], p[1])
            if not out or out[-1] != cell:
                out.append(cell)
        return out

    def cells_near_segment(self, a, b, r_m: float) -> tuple:
        """(rows, cols) of cells whose centre is within r_m of segment a -> b (a == b: a disk)."""
        a = np.asarray(a[:2], float)
        b = np.asarray(b[:2], float)
        lo = np.minimum(a, b) - r_m
        hi = np.maximum(a, b) + r_m
        c0, c1 = max(0, int(np.floor(lo[0] / self.cell_m))), min(self.n_cols - 1, int(np.floor(hi[0] / self.cell_m)))
        r0, r1 = max(0, int(np.floor(lo[1] / self.cell_m))), min(self.n_rows - 1, int(np.floor(hi[1] / self.cell_m)))
        if c1 < c0 or r1 < r0:
            return np.zeros(0, int), np.zeros(0, int)
        rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
        P = np.c_[(cc.ravel() + 0.5) * self.cell_m, (rr.ravel() + 0.5) * self.cell_m]
        ab = b - a
        L2 = float(ab @ ab)
        s = np.zeros(len(P)) if L2 < 1e-12 else np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
        d = np.linalg.norm(P - (a + s[:, None] * ab), axis=1)
        keep = d <= r_m + 1e-9
        return rr.ravel()[keep], cc.ravel()[keep]


def reachable_cells(grid: GridMap) -> np.ndarray:
    """THE shared definition of reachable cells (planner, coordinator, scorer): delegates to
    swarm.sim.scenario.reachable_cells(codes, base_cell) (free cells 4-connected to the launch cell)."""
    base = grid.cell_of(*grid.base_xy)
    if grid.codes[base] != FREE:
        raise ValueError(f"base cell {base} is blocked")
    return sim_reachable_cells(grid.codes, base)


def coverage_fraction(covered: np.ndarray, reach: np.ndarray) -> float:
    """Covered reachable cells / reachable cells (the T-COORD-2 quantity)."""
    total = int(reach.sum())
    return float((covered & reach).sum()) / total if total else 1.0


def nfz_signed_distance(grid: GridMap, x: float, y: float) -> float:
    """Distance (m) from (x, y) to the nearest NFZ polygon; negative inside. inf if no NFZ."""
    if not grid.nfz_polys:
        return float("inf")
    polys = grid._cache.get("nfz_shapely")
    if polys is None:
        polys = grid._cache["nfz_shapely"] = [Polygon(p) for p in grid.nfz_polys]
    return _signed_dist(polys, x, y)


# ---------------------------------------------------------------------- internals
def _signed_dist(polys, x, y) -> float:
    p = Point(x, y)
    best = float("inf")
    for P in polys:
        best = min(best, -P.exterior.distance(p) if P.contains(p) else P.distance(p))
    return best


def _coords(p):
    if isinstance(p, Polygon):
        return list(p.exterior.coords)[:-1]
    return list(p)


def _raster(polys, n_rows, n_cols, cell_m) -> np.ndarray:
    out = np.zeros((n_rows, n_cols), dtype=bool)
    for p in polys:
        P = p if isinstance(p, Polygon) else Polygon(p)
        minx, miny, maxx, maxy = P.bounds
        c0 = max(0, int(np.floor(minx / cell_m)) - 1)
        c1 = min(n_cols - 1, int(np.floor(maxx / cell_m)) + 1)
        r0 = max(0, int(np.floor(miny / cell_m)) - 1)
        r1 = min(n_rows - 1, int(np.floor(maxy / cell_m)) + 1)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if P.intersects(box(c * cell_m, r * cell_m, (c + 1) * cell_m, (r + 1) * cell_m)):
                    out[r, c] = True
    return out


def _bfs(mask: np.ndarray, src) -> np.ndarray:
    n, m = mask.shape
    d = np.full((n, m), INF, dtype=np.int64)
    if not mask[src]:
        raise ValueError(f"source {src} not in mask")
    d[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        nd = d[r, c] + 1
        for dr, dc in NBRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < m and mask[rr, cc] and d[rr, cc] > nd:
                d[rr, cc] = nd
                q.append((rr, cc))
    return d
