"""Public scenario: the map knowledge every drone may have before takeoff (no ground truth in here).

Contents: map extent, coverage grid, obstacles, no-fly zones (NFZ), reachable cells, launch pads, sun direction.
Victims and distractors live in swarm/sim/truth.py, which perception must never import.

Grid conventions (shared by the planner and the coverage scorer, docs/research/04-coordination.md section 2):
  cell (r, c) covers x in [c*cell, (c+1)*cell), y in [r*cell, (r+1)*cell); row 0 is the SOUTH edge.
  codes: FREE = 0, OBST = 1, NFZ = 2. NFZ rasterisation is conservative (any cell whose square touches an NFZ
  polygon is NFZ). Reachable = free cells 4-connected to the launch cell. `reachable_cells()` is the one function
  the planner and the scorer must both use.

Obstacles are synthetic (the photo is flat; there is no height data, so the ground is flat at z = 0):
rectangular blocks of cells with heights between survey altitude + 5 m and coordinator altitude - 5 m, so they
block scouts but not the coordinator. They are not drawn into the imagery (a stated limitation).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from swarm.interfaces import COORD_ID, SCOUT_IDS, ScenarioConfig
from swarm.sim.imagery import SUN_AZIMUTH_RAD, SUN_ELEVATION_RAD, map_extent
from swarm.sim.rng import stream

FREE, OBST, NFZ = 0, 1, 2
CELL_M = 10.0                 # coverage / planning cell size (m); footprint at 40 m is 48.4 x 36.3 m
LAUNCH_CLEAR_M = 40.0         # no obstacle or NFZ within this distance of any launch pad


@dataclass(frozen=True)
class Obstacle:
    x0: float
    y0: float
    x1: float
    y1: float
    height_m: float


@dataclass(frozen=True)
class NoFlyZone:
    vertices: tuple            # ((x, y), ...) convex, counter-clockwise, metres


@dataclass
class PublicScenario:
    cfg: ScenarioConfig        # victim / distractor counts hidden (-1)
    width_m: float
    height_m: float
    cell_m: float
    grid: np.ndarray           # (ny, nx) int8 codes
    reachable: np.ndarray      # (ny, nx) bool
    obstacles: list = field(default_factory=list)
    nfz: list = field(default_factory=list)
    launch: dict = field(default_factory=dict)       # drone id -> (x, y, 0.0)
    base_cell: tuple = (0, 0)
    sun_azimuth_rad: float = 0.0                     # direction TO the sun, from East, counter-clockwise
    sun_elevation_rad: float = 0.8

    @property
    def shape(self) -> tuple:
        return self.grid.shape

    def cell_of(self, x: float, y: float) -> tuple:
        ny, nx = self.grid.shape
        return (min(max(int(y // self.cell_m), 0), ny - 1), min(max(int(x // self.cell_m), 0), nx - 1))

    def cell_center(self, r: int, c: int) -> tuple:
        return ((c + 0.5) * self.cell_m, (r + 0.5) * self.cell_m)

    def to_json(self) -> dict:
        return {
            "width_m": self.width_m, "height_m": self.height_m, "cell_m": self.cell_m,
            "grid_shape": list(self.grid.shape), "n_reachable_cells": int(self.reachable.sum()),
            "n_obstacle_cells": int((self.grid == OBST).sum()), "n_nfz_cells": int((self.grid == NFZ).sum()),
            "obstacles": [[o.x0, o.y0, o.x1, o.y1, o.height_m] for o in self.obstacles],
            "nfz": [[list(v) for v in z.vertices] for z in self.nfz],
            "launch": {k: list(v) for k, v in self.launch.items()}, "base_cell": list(self.base_cell),
            "sun_azimuth_rad": self.sun_azimuth_rad, "sun_elevation_rad": self.sun_elevation_rad,
        }


def reachable_cells(grid: np.ndarray, base_cell: tuple) -> np.ndarray:
    """Free cells 4-connected to base_cell. The single definition used by planner and scorer."""
    free = grid == FREE
    if not free[base_cell]:
        return np.zeros_like(free)
    lab, _ = ndimage.label(free)          # default structure = 4-connectivity
    return lab == lab[base_cell]


def launch_pads(width_m: float) -> dict:
    """Coordinator pad at the south edge centre; scouts 10 m north of it, 15 m apart."""
    cx = width_m / 2.0
    return {COORD_ID: (cx, 5.0, 0.0), SCOUT_IDS[0]: (cx - 15.0, 15.0, 0.0),
            SCOUT_IDS[1]: (cx, 15.0, 0.0), SCOUT_IDS[2]: (cx + 15.0, 15.0, 0.0)}


def _convex_polygon(rng, cx, cy, rad):
    from shapely.geometry import Polygon
    k = int(rng.integers(5, 8))
    ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
    rr = rad * rng.uniform(0.7, 1.0, size=k)
    poly = Polygon(np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang)]).convex_hull
    xy = np.asarray(poly.exterior.coords)[:-1]
    if poly.exterior.is_ccw is False:
        xy = xy[::-1]
    return poly, tuple((float(x), float(y)) for x, y in xy)


def sanitize_for_controller(cfg: ScenarioConfig) -> ScenarioConfig:
    """Hide counts the coordinator must not know (it would make T-COORD-1 trivial)."""
    return replace(cfg, n_victims=-1, n_distractors=-1)


def generate_public(cfg: ScenarioConfig, cell_m: float = CELL_M) -> PublicScenario:
    from shapely.geometry import Point, box
    rng = stream(cfg.seed, "scenario")
    W, H = map_extent(cfg.map_size)
    nx, ny = int(round(W / cell_m)), int(round(H / cell_m))
    grid = np.zeros((ny, nx), dtype=np.int8)
    launch = launch_pads(W)
    pads = np.array([v[:2] for v in launch.values()])
    cc = (np.arange(nx) + 0.5) * cell_m
    rc = (np.arange(ny) + 0.5) * cell_m
    CX, RY = np.meshgrid(cc, rc)
    dpad = np.min(np.hypot(CX[..., None] - pads[:, 0], RY[..., None] - pads[:, 1]), axis=-1)
    protected = dpad < LAUNCH_CLEAR_M

    # obstacles: rectangular blocks of 1-3 x 1-3 cells until the blocked fraction reaches the density
    obstacles = []
    target = cfg.obstacle_density * nx * ny
    lo_h, hi_h = cfg.camera.survey_alt_m + 5.0, max(cfg.camera.survey_alt_m + 5.0, cfg.coord_alt_m - 5.0)
    tries = 0
    while (grid == OBST).sum() < target and tries < 10000:
        tries += 1
        h, w = (int(v) for v in rng.integers(1, 4, size=2))
        r, c = int(rng.integers(0, ny - h + 1)), int(rng.integers(0, nx - w + 1))
        height = float(rng.uniform(lo_h, hi_h))
        if protected[r:r + h, c:c + w].any():
            continue
        grid[r:r + h, c:c + w] = OBST
        obstacles.append(Obstacle(c * cell_m, r * cell_m, (c + w) * cell_m, (r + h) * cell_m, height))

    # NFZ: random convex polygons, conservative raster, kept away from the launch pads
    nfz = []
    tries = 0
    while len(nfz) < cfg.n_nfz and tries < 1000:
        tries += 1
        rad = float(rng.uniform(0.06, 0.12) * min(W, H))
        cx, cy = float(rng.uniform(0.15 * W, 0.85 * W)), float(rng.uniform(0.15 * H, 0.85 * H))
        poly, verts = _convex_polygon(rng, cx, cy, rad)
        if poly.distance(Point(*pads.mean(0))) < LAUNCH_CLEAR_M + 20.0:
            continue
        r0, c0 = max(0, int(poly.bounds[1] // cell_m) - 1), max(0, int(poly.bounds[0] // cell_m) - 1)
        r1, c1 = min(ny, int(poly.bounds[3] // cell_m) + 2), min(nx, int(poly.bounds[2] // cell_m) + 2)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if poly.intersects(box(c * cell_m, r * cell_m, (c + 1) * cell_m, (r + 1) * cell_m)):
                    grid[r, c] = NFZ
        nfz.append(NoFlyZone(verts))

    pub = PublicScenario(cfg=sanitize_for_controller(cfg), width_m=W, height_m=H, cell_m=cell_m, grid=grid,
                         reachable=np.zeros_like(grid, dtype=bool), obstacles=obstacles, nfz=nfz, launch=launch,
                         sun_azimuth_rad=SUN_AZIMUTH_RAD, sun_elevation_rad=SUN_ELEVATION_RAD)
    pub.base_cell = pub.cell_of(*launch[COORD_ID][:2])
    pub.reachable = reachable_cells(grid, pub.base_cell)
    return pub
