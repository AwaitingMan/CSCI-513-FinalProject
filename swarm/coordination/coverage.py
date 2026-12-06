"""Coordinator coverage map on the simulator's 10 m grid.

The scorer's definition is the simulator's (swarm/sim/README.md, PLAN section 5): a reachable cell is covered
once its centre falls inside the TRUE ground footprint of a frame from a live airborne scout; denominator =
swarm.sim.scenario.reachable_cells (GridMap.reach). The coordinator cannot see true footprints, so its map
is a conservative estimate from telemetry: a reachable cell is marked once its centre is within
cover_r_m (15 m) of a reported scout position, or of the segment between two consecutive reports, while the
scout is at survey altitude (|z - survey_alt| <= alt_tol). 15 m < 18.2 m (half the SHORT side of the
footprint at 40 m) minus GNSS error, so whatever the coordinator marks the camera really imaged (up to
large GNSS excursions); the planner uses the same radius, so its plans and this map agree on "done".

`fraction()` uses GridMap.reach (the honest denominator). `uncovered()` returns only coverable cells
(GridMap.coverable): cells the planner cannot image without entering the NFZ margin are not re-planned forever.
"""
from __future__ import annotations

import numpy as np

from .gridmap import GridMap, coverage_fraction


class CoverageMap:
    def __init__(self, grid: GridMap, survey_alt_m: float, alt_tol_m: float = 5.0, cover_r_m: float | None = None):
        self.grid = grid
        self.survey_alt_m = survey_alt_m
        self.alt_tol_m = alt_tol_m
        self.cover_r_m = grid.cover_r_m if cover_r_m is None else cover_r_m
        self.covered = np.zeros(grid.shape, dtype=bool)

    def at_survey_alt(self, z: float) -> bool:
        return abs(z - self.survey_alt_m) <= self.alt_tol_m

    def _mark(self, rr, cc) -> int:
        if len(rr) == 0:
            return 0
        new = int((~self.covered[rr, cc] & self.grid.reach[rr, cc]).sum())
        self.covered[rr, cc] = True
        return new

    def mark_point(self, x: float, y: float, z: float) -> int:
        """Mark cells within cover_r of (x, y) if at survey altitude. Returns number of newly covered cells."""
        if not self.at_survey_alt(z):
            return 0
        return self._mark(*self.grid.cells_near_segment((x, y), (x, y), self.cover_r_m))

    def mark_segment(self, a, b) -> int:
        """Mark cells within cover_r of segment a -> b (both (x, y, z), counted only if both ends are at
        survey altitude)."""
        if not (self.at_survey_alt(a[2]) and self.at_survey_alt(b[2])):
            return 0
        return self._mark(*self.grid.cells_near_segment(a, b, self.cover_r_m))

    def fraction(self) -> float:
        return coverage_fraction(self.covered, self.grid.reach)

    def uncovered(self) -> np.ndarray:
        return self.grid.coverable & ~self.covered
