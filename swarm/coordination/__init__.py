"""Swarm coordination: tag fusion, coverage, partition + sweeps, allocation, heartbeat, CBF separation.

Public API (see README.md for the per-tick contract with the simulator)."""
from .cbf import cbf_filter
from .controller import ControlOutput, CoordinatorController, Outbound, ScoutController
from .coverage import CoverageMap
from .gridmap import GridMap, coverage_fraction, nfz_signed_distance, reachable_cells
from .heartbeat import HeartbeatMonitor
from .params import CoordParams, footprint_half_short_m
from .planner import plan_global_replan, plan_initial, plan_transit
from .scoring import score_victims
from .tagstore import TagStore, Track, TrackState

__all__ = [
    "cbf_filter", "ControlOutput", "CoordinatorController", "Outbound", "ScoutController", "CoverageMap",
    "GridMap", "coverage_fraction", "nfz_signed_distance", "reachable_cells",
    "HeartbeatMonitor", "CoordParams", "footprint_half_short_m", "plan_global_replan", "plan_initial",
    "plan_transit", "score_victims", "TagStore", "Track", "TrackState",
]
