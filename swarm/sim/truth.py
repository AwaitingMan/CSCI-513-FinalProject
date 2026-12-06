"""GROUND-TRUTH SIDE CHANNEL. Perception (swarm/perception) must never import this module, directly or through
another module (T-PER-1); swarm/tests/test_sim_truth_isolation.py enforces it. Controllers must not import it
either. Only the simulator engine, scoring scripts and evaluation code read ground truth.

Victims and distractors: world positions, yaw, size and which crop is pasted. Placement (seeded, stream "truth"):
inside reachable cells only, at least 10 m from the map edge, victims at least 2 x victim_match_radius_m (10 m)
apart so scoring matches are unambiguous, distractors at least 3 m from any other object. Placement does not look
at the photo (no roof or water mask): a stated limitation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from swarm.interfaces import ScenarioConfig
from swarm.sim.rng import stream
from swarm.sim.scenario import PublicScenario

EDGE_MARGIN_M = 10.0
DISTRACTOR_GAP_M = 3.0
PERSON_LENGTH_M = (1.5, 1.8)          # body length range (docs/research/01-simulator.md section 4)
DISTRACTOR_LENGTH_M = (0.6, 2.5)      # debris, clothing, tarps (assumed range)
PERSON_HEIGHT_M = (0.15, 0.35)        # lying person, for the shadow length (assumed)
DISTRACTOR_HEIGHT_M = (0.05, 0.40)    # (assumed)


@dataclass(frozen=True)
class TruthObject:
    obj_id: str           # "v03" or "d07"
    kind: str             # "victim" | "distractor"
    x: float
    y: float
    yaw: float            # direction of the crop's long axis (head end for persons), from East, CCW, rad
    length_m: float       # long side of the pasted crop on the ground
    height_m: float       # object height used for its shadow
    crop_u: float         # uniform [0, 1): crop index = int(crop_u * pool_size), keeps truth independent of pool


@dataclass
class GroundTruth:
    victims: list = field(default_factory=list)
    distractors: list = field(default_factory=list)

    @property
    def objects(self) -> list:
        return self.victims + self.distractors

    def to_json(self) -> dict:
        return {"victims": [asdict(v) for v in self.victims], "distractors": [asdict(d) for d in self.distractors]}


def generate_truth(cfg: ScenarioConfig, pub: PublicScenario) -> GroundTruth:
    rng = stream(cfg.seed, "truth")
    cells = np.argwhere(pub.reachable)
    if len(cells) == 0:
        raise ValueError("no reachable cells")
    placed: list[TruthObject] = []

    def sample(kind: str, n: int, gap_same: float, gap_any: float, lens, heights, prefix: str):
        out = []
        tries = 0
        while len(out) < n and tries < 200000:
            tries += 1
            r, c = cells[int(rng.integers(len(cells)))]
            x = (c + rng.random()) * pub.cell_m
            y = (r + rng.random()) * pub.cell_m
            yaw = float(rng.uniform(0, 2 * np.pi))
            length = float(rng.uniform(*lens))
            height = float(rng.uniform(*heights))
            cu = float(rng.random())
            if not (EDGE_MARGIN_M <= x <= pub.width_m - EDGE_MARGIN_M and EDGE_MARGIN_M <= y <= pub.height_m - EDGE_MARGIN_M):
                continue
            ok = True
            for o in placed + out:
                d = np.hypot(o.x - x, o.y - y)
                if d < gap_any or (o.kind == kind and d < gap_same):
                    ok = False
                    break
            if ok:
                out.append(TruthObject(f"{prefix}{len(out):02d}", kind, float(x), float(y), yaw, length, height, cu))
        if len(out) < n:
            raise ValueError(f"could only place {len(out)} of {n} {kind}s")
        return out

    gap_v = 2.0 * cfg.victim_match_radius_m
    victims = sample("victim", cfg.n_victims, gap_v, DISTRACTOR_GAP_M, PERSON_LENGTH_M, PERSON_HEIGHT_M, "v")
    placed.extend(victims)
    distractors = sample("distractor", cfg.n_distractors, DISTRACTOR_GAP_M, DISTRACTOR_GAP_M,
                         DISTRACTOR_LENGTH_M, DISTRACTOR_HEIGHT_M, "d")
    return GroundTruth(victims=victims, distractors=distractors)


def object_quad(o: TruthObject, width_m: float) -> np.ndarray:
    """World corners (4, 2) of the pasted crop: head-left, head-right, foot-right, foot-left."""
    ax = np.array([np.cos(o.yaw), np.sin(o.yaw)])
    pr = np.array([-ax[1], ax[0]])
    c = np.array([o.x, o.y])
    L, Wd = o.length_m / 2, width_m / 2
    return np.array([c + ax * L + pr * Wd, c + ax * L - pr * Wd, c - ax * L - pr * Wd, c - ax * L + pr * Wd])


def objects_in_view(objs: list, widths: dict, H: np.ndarray, w_px: int, h_px: int) -> list:
    """Per-frame ground truth: objects whose centre projects inside the image, with their pixel box."""
    out = []
    for o in objs:
        p = H @ np.array([o.x, o.y, 1.0])
        if p[2] <= 0:
            continue
        u, v = p[0] / p[2], p[1] / p[2]
        if not (0 <= u < w_px and 0 <= v < h_px):
            continue
        q = object_quad(o, widths[o.obj_id])
        qq = (H @ np.c_[q, np.ones(4)].T).T
        qq = qq[:, :2] / qq[:, 2:]
        x0, y0 = np.clip(qq.min(0), 0, [w_px, h_px])
        x1, y1 = np.clip(qq.max(0), 0, [w_px, h_px])
        out.append({"id": o.obj_id, "kind": o.kind, "center_px": [round(float(u), 2), round(float(v), 2)],
                    "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)]})
    return out
