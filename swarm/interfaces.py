"""Shared data formats for every part of the swarm. Plain dataclasses, JSON-serialisable.

Owned by the coordinator. Build agents code against this file and must not change it without asking.
World frame: ENU metres, origin at the map's south-west corner, z up. Time: simulation seconds from takeoff.

Sources for the schemas: docs/research/03-geotagging.md section 8 (Tag), 04-coordination.md section 4.2
(messages), 05-formal.md section 5 (trace). Defaults use the team decisions in docs/PLAN.md section 9 and
docs/BUILD_PLAN.md. Failure levels and d_min use the planner's proposal as adopted defaults (2026-12-05).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Literal, Optional

SCHEMA_VERSION = 1
SCOUT_IDS = ("s0", "s1", "s2")
COORD_ID = "c"
DRONE_IDS = SCOUT_IDS + (COORD_ID,)


# ---------------------------------------------------------------- configuration

@dataclass(frozen=True)
class CameraSpec:
    """One camera spec used by the simulator, geotagging and perception (docs/PLAN.md section 2)."""
    width_px: int = 1280
    height_px: int = 960
    hfov_deg: float = 62.4          # f = 1057 px
    survey_alt_m: float = 40.0      # scouts; ground sample distance 3.78 cm/px, footprint 48 x 36 m
    rate_hz: float = 1.0            # fixed-rate video stream per scout; every frame goes to the detector.
                                    # Evaluation 1 Hz, demo mission 10 Hz. Frozen at gate G3 before held-out runs.


@dataclass(frozen=True)
class NoiseProfile:
    """Team decision 3: consumer GNSS + AHRS-class attitude (spikes/geotag/noise_profiles.py 'consumer_ahrs')."""
    gnss_sigma_xy_m: float = 2.5 / 1.1774   # 2.12 m per axis (NEO-M8N 2.5 m CEP)
    gnss_tau_s: float = 60.0                 # time-correlated (first-order Gauss-Markov), per scout
    baro_sigma_m: float = 0.5
    roll_pitch_sigma_deg: float = 1.0
    yaw_sigma_deg: float = 2.0


@dataclass(frozen=True)
class CommsConfig:
    loss: float = 0.0                # i.i.d. packet loss probability per message
    delay_mean_s: float = 0.05
    delay_jitter_s: float = 0.02
    range_m: float = 1500.0          # coordinator link range; beyond it messages drop
    telemetry_hz: float = 5.0        # telemetry doubles as heartbeat
    heartbeat_timeout_s: float = 3.0


@dataclass(frozen=True)
class FaultConfig:
    """Failure level for the evaluation matrix (adopted defaults, 2026-12-05)."""
    level: Literal["none", "low", "high"] = "none"
    kill_scout: Optional[str] = None         # scout id killed during the run; a killed scout lands (decision 2)
    kill_time_s: Optional[float] = None
    blackout_start_s: Optional[float] = None # coordinator link down for every scout
    blackout_len_s: float = 0.0
    silent_drift: bool = False               # falsification only: failed scout keeps flying, stops talking

    @staticmethod
    def preset(level: str) -> dict:
        """Failure-level presets. Times are drawn per seed by the scenario maker."""
        return {
            "none": dict(loss=0.0, blackout_len_s=0.0, kill=False),
            "low": dict(loss=0.10, blackout_len_s=10.0, kill=False),
            "high": dict(loss=0.30, blackout_len_s=30.0, kill=True),
        }[level]


@dataclass(frozen=True)
class ScenarioConfig:
    seed: int
    map_size: Literal["small", "medium", "large"] = "medium"   # small = part of one LINZ tile, medium = 1 tile, large = 2x2
    obstacle_density: float = 0.02         # fraction of cells blocked
    n_victims: int = 20
    n_distractors: int = 20                # pasted non-person objects (debris, clothing)
    n_nfz: int = 2
    n_scouts: int = 3                      # decision 1
    coord_alt_m: float = 60.0              # coordinator flies above the scouts (altitude layering)
    v_max_mps: float = 8.0
    a_max_mps2: float = 4.0
    t_max_s: Optional[float] = None        # T_max per map size, set on tuning seeds before evaluation
    d_min_m: float = 2.0                   # minimum separation for the STL spec (adopted default)
    victim_match_radius_m: float = 5.0     # decision 5 (T-COORD-1 scoring)
    camera: CameraSpec = field(default_factory=CameraSpec)
    noise: NoiseProfile = field(default_factory=NoiseProfile)
    comms: CommsConfig = field(default_factory=CommsConfig)
    faults: FaultConfig = field(default_factory=FaultConfig)
    frames: bool = True                    # False = fast mode, no camera rendering (falsification)


# ---------------------------------------------------------------- perception

@dataclass(frozen=True)
class Frame:
    """What a scout's camera hands to perception. No ground truth in here, ever (T-PER-1)."""
    scout_id: str
    frame_idx: int
    t: float
    image_path: Optional[str]              # PNG/JPEG on disk, or None when the image is passed in memory
    # Estimated pose (noisy, what the drone believes), not the true pose.
    est_x: float
    est_y: float
    est_z: float
    est_roll_rad: float
    est_pitch_rad: float
    est_yaw_rad: float
    camera: CameraSpec = field(default_factory=CameraSpec)


@dataclass(frozen=True)
class Detection:
    frame_idx: int
    x1: float
    y1: float
    x2: float
    y2: float                              # pixels
    score: float                           # raw detector score in [0, 1]


@dataclass(frozen=True)
class Tag:
    """Scout -> coordinator, one per look (03-geotagging.md section 8, trimmed)."""
    tag_id: str                            # f"{scout_id}-{seq}", unique, for dedup over lossy comms
    scout_id: str
    t_first: float
    t_last: float
    est_x: float
    est_y: float
    cov_xx: float
    cov_xy: float
    cov_yy: float                          # m^2, positive semi-definite
    confidence: float                      # [0, 1] (T-PER-4)
    n_hits: int
    n_frames_in_view: int
    task_id: Optional[str] = None          # set if this look answers a confirmation task
    schema_version: int = SCHEMA_VERSION


# ---------------------------------------------------------------- coordination messages

class Status(str, Enum):
    IDLE = "IDLE"; TAKEOFF = "TAKEOFF"; TRANSIT = "TRANSIT"; SWEEP = "SWEEP"; CONFIRM = "CONFIRM"
    HOLD_NO_LINK = "HOLD_NO_LINK"; LANDING = "LANDING"; LANDED = "LANDED"; FAILED = "FAILED"


@dataclass(frozen=True)
class Telemetry:
    """Scout -> coordinator at 5 Hz. Doubles as the heartbeat."""
    drone_id: str
    t: float
    seq: int
    est_x: float
    est_y: float
    est_z: float
    vx: float
    vy: float
    vz: float
    status: Status
    task_id: Optional[str]
    path_index: int                        # lets the coordinator rebuild covered cells


@dataclass(frozen=True)
class Task:
    """Coordinator -> scout, resent until acknowledged. Scouts ignore tasks with an older epoch."""
    task_id: str
    epoch: int
    kind: Literal["search", "confirm"]
    assigned_scout: str
    issued_at: float
    waypoints: tuple = ()                  # ((x, y, z), ...) in ENU metres
    target_xy: Optional[tuple] = None      # confirm tasks: tag position
    target_track_id: Optional[str] = None


@dataclass(frozen=True)
class TaskAck:
    task_id: str
    epoch: int
    drone_id: str
    t: float


@dataclass(frozen=True)
class Event:
    """One line of the JSONL event log."""
    t: float
    type: str          # scout_fail, hb_timeout, reassigned, task_assigned, tag_created, tag_confirmed,
                       # tag_rejected, blackout_start, blackout_end, nfz_violation, mission_complete
    actor: str
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------- trace (10 Hz, 05-formal.md section 5)

SEP_PAIRS = ("s0s1", "s0s2", "s0c", "s1s2", "s1c", "s2c")
TRACE_DT_S = 0.1


def trace_columns() -> list[str]:
    """Exact CSV column order of the trace file. The STL monitors read these names."""
    cols = ["t"]
    for d in DRONE_IDS:
        cols += [f"x_{d}", f"y_{d}", f"z_{d}", f"vx_{d}", f"vy_{d}", f"vz_{d}", f"alive_{d}", f"nfz_sd_{d}"]
    cols += [f"sep_{p}" for p in SEP_PAIRS]          # closest approach over each step; 1000 if not airborne
    cols += ["cov", "fault_det", "orphans", "orphan_age", "blackout", "pkt_loss", "link_age_max", "since_blk_end"]
    for s in SCOUT_IDS:
        cols += [f"declared_failed_{s}", f"truly_failed_{s}"]
    return cols


# ---------------------------------------------------------------- helpers

def to_json(obj) -> str:
    """Serialise any dataclass here (enums become their value)."""
    def default(o):
        if isinstance(o, Enum):
            return o.value
        raise TypeError(type(o))
    return json.dumps(asdict(obj), default=default, sort_keys=True)
