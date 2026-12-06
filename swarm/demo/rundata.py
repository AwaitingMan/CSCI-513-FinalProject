"""Load one simulator run directory into plain arrays for the demo renderer.

Reads only files the simulator (and the perception integration) write into a run dir:
trace.csv, events.jsonl, meta.json, frames/<scout>_<idx>.jpg, truth/ground_truth.json, truth/frames_gt.jsonl,
optional detections.jsonl and score.json. The renderer is a visualisation tool, so it may read truth/ (true victims
and true camera poses for the coverage shading); nothing here feeds back into perception or coordination.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCOUTS = ("s0", "s1", "s2")
DRONES = SCOUTS + ("c",)


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _cam_footprint(pose, cam: dict) -> np.ndarray:
    """World (x, y) of the image corners on z = 0. Same maths as swarm.sim.camera.footprint."""
    from swarm.sim.camera import footprint
    from swarm.interfaces import CameraSpec
    spec = CameraSpec(**{k: cam[k] for k in ("width_px", "height_px", "hfov_deg", "survey_alt_m", "rate_hz") if k in cam})
    x, y, z, r, p, yw = pose
    if z < 0.3:                      # on the pad: degenerate footprint
        return np.empty((0, 2))
    return footprint(spec, (x, y, z), r, p, yw)


def _cells_inside(fp: np.ndarray, cell: float, ny: int, nx: int):
    """Cells whose centre lies inside the convex footprint (same test as swarm.sim.engine._mark_coverage)."""
    if len(fp) < 3:
        return np.empty(0, int), np.empty(0, int)
    c0, r0 = np.floor(fp.min(0) / cell - 0.5).astype(int)
    c1, r1 = np.ceil(fp.max(0) / cell - 0.5).astype(int)
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, nx - 1), min(r1, ny - 1)
    if c1 < c0 or r1 < r0:
        return np.empty(0, int), np.empty(0, int)
    cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
    X = np.c_[(cc.ravel() + 0.5) * cell, (rr.ravel() + 0.5) * cell]
    e = np.roll(fp, -1, axis=0) - fp
    cr = e[None, :, 0] * (X[:, None, 1] - fp[None, :, 1]) - e[None, :, 1] * (X[:, None, 0] - fp[None, :, 0])
    inside = np.all(cr >= 0, axis=1) | np.all(cr <= 0, axis=1)
    return rr.ravel()[inside], cc.ravel()[inside]


@dataclass
class RunData:
    run_dir: Path
    meta: dict
    cols: dict                       # trace column name -> 1-D array
    t: np.ndarray                    # trace time (10 Hz)
    events: list
    width_m: float
    height_m: float
    cell_m: float
    grid_shape: tuple
    reachable: np.ndarray            # (ny, nx) bool
    nfz: list                        # list of (k, 2) arrays
    obstacles: list                  # [x0, y0, x1, y1, h]
    victims: list                    # [(x, y)] true victims (truth side channel)
    frames_gt: list                  # rows of truth/frames_gt.jsonl sorted by t
    frame_times: dict                # scout -> sorted list of frame times
    frame_rows: dict                 # scout -> list of frames_gt rows aligned with frame_times
    detections: dict                 # (scout, frame_idx) -> [[x1, y1, x2, y2, score], ...]
    has_detections: bool
    cover_t: np.ndarray              # (ny, nx) first time a cell centre fell in a true footprint (inf = never)
    cover_by: np.ndarray             # (ny, nx) index into SCOUTS of the first coverer (-1 = never)
    score: dict | None
    camera: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- helpers
    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def row_at(self, t: float) -> int:
        return int(min(max(np.searchsorted(self.t, t + 1e-6) - 1, 0), len(self.t) - 1))

    def col(self, name: str, t: float) -> float:
        return float(self.cols[name][self.row_at(t)])

    def latest_frame(self, scout: str, t: float):
        """frames_gt row of the newest frame of `scout` at or before t (None if none yet)."""
        ts = self.frame_times.get(scout, [])
        i = bisect.bisect_right(ts, t + 1e-6) - 1
        return self.frame_rows[scout][i] if i >= 0 else None

    def frame_path(self, scout: str, idx: int) -> Path:
        return self.run_dir / "frames" / f"{scout}_{idx:05d}.jpg"

    def events_of(self, *types) -> list:
        return [e for e in self.events if e.get("type") in types]

    def coverage_fraction(self, t: float) -> float:
        n = int(self.reachable.sum())
        return float(((self.cover_t <= t + 1e-6) & self.reachable).sum()) / max(n, 1)


def _public_grid(meta: dict):
    """Reachable cells: regenerate the public scenario from the run's config (deterministic) and check it against
    the counts in meta.json; fall back to 'every cell not under an obstacle or NFZ' if that is not possible."""
    ps = meta.get("public_scenario", {})
    ny, nx = ps.get("grid_shape", [0, 0])
    try:
        from swarm.sim.run import config_from_dict
        from swarm.sim.scenario import generate_public
        pub = generate_public(config_from_dict(meta["config"]))
        if list(pub.grid.shape) == [ny, nx] and int(pub.reachable.sum()) == int(ps.get("n_reachable_cells", -1)):
            return pub.reachable.copy(), True
    except Exception:
        pass
    cell = float(ps.get("cell_m", 10.0))
    reach = np.ones((ny, nx), bool)
    for x0, y0, x1, y1, *_ in ps.get("obstacles", []):
        reach[int(y0 // cell):int(math.ceil(y1 / cell)), int(x0 // cell):int(math.ceil(x1 / cell))] = False
    from matplotlib.path import Path as MPath
    yy, xx = np.mgrid[0:ny, 0:nx]
    pts = np.c_[(xx.ravel() + 0.5) * cell, (yy.ravel() + 0.5) * cell]
    for poly in ps.get("nfz", []):
        reach[MPath(np.asarray(poly)).contains_points(pts).reshape(ny, nx)] = False
    return reach, False


def load_run(run_dir) -> RunData:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    with open(run_dir / "trace.csv") as f:
        header = f.readline().strip().split(",")
    arr = np.loadtxt(run_dir / "trace.csv", delimiter=",", skiprows=1, ndmin=2)
    cols = {h: arr[:, i] for i, h in enumerate(header)}
    events = sorted(_read_jsonl(run_dir / "events.jsonl"), key=lambda e: e.get("t", 0.0))

    ps = meta["public_scenario"]
    ny, nx = ps["grid_shape"]
    cell = float(ps.get("cell_m", 10.0))
    reach, _exact = _public_grid(meta)

    gt = {}
    gt_path = run_dir / "truth" / "ground_truth.json"
    if gt_path.exists():
        gt = json.loads(gt_path.read_text())
    victims = [(float(v["x"]), float(v["y"])) for v in gt.get("victims", [])]

    cam = dict(meta.get("config", {}).get("camera", {}))
    frames_gt = sorted(_read_jsonl(run_dir / "truth" / "frames_gt.jsonl"), key=lambda r: (r["t"], r["scout_id"]))
    frame_times: dict = {s: [] for s in SCOUTS}
    frame_rows: dict = {s: [] for s in SCOUTS}
    cover_t = np.full((ny, nx), np.inf)
    cover_by = np.full((ny, nx), -1, int)
    for r in frames_gt:
        s = r["scout_id"]
        frame_times.setdefault(s, []).append(float(r["t"]))
        frame_rows.setdefault(s, []).append(r)
        if cam:
            rr, cc = _cells_inside(_cam_footprint(r["true_pose"], cam), cell, ny, nx)
            new = cover_t[rr, cc] == np.inf
            cover_t[rr[new], cc[new]] = float(r["t"])
            cover_by[rr[new], cc[new]] = SCOUTS.index(s) if s in SCOUTS else -1

    dets: dict = {}
    det_rows = _read_jsonl(run_dir / "detections.jsonl")
    for d in det_rows:
        dets[(d["scout_id"], int(d["frame_idx"]))] = d.get("dets", [])

    score = None
    if (run_dir / "score.json").exists():
        try:
            score = json.loads((run_dir / "score.json").read_text())
        except json.JSONDecodeError:
            score = None

    return RunData(run_dir=run_dir, meta=meta, cols=cols, t=cols["t"], events=events,
                   width_m=float(ps["width_m"]), height_m=float(ps["height_m"]), cell_m=cell, grid_shape=(ny, nx),
                   reachable=reach, nfz=[np.asarray(p, float) for p in ps.get("nfz", [])],
                   obstacles=list(ps.get("obstacles", [])), victims=victims, frames_gt=frames_gt,
                   frame_times=frame_times, frame_rows=frame_rows, detections=dets,
                   has_detections=(run_dir / "detections.jsonl").exists(), cover_t=cover_t, cover_by=cover_by,
                   score=score, camera=cam)
