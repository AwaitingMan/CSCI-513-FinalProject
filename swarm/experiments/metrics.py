"""One results row per run, computed by script from logged files (never typed by hand).

Inputs in a run directory: trace.csv (+ meta.json), robustness.json (swarm.formal.monitor), and score.json if the
coordination/perception scoring wrote one. score.json keys read: recall, precision, false_victim_rate, matched, n_true,
n_reported (as returned
by swarm.coordination.scoring.score_victims) and geotag_err_median_m (T-PER-3). Missing -> empty cell and
score_source = "missing".
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from swarm.formal.specs import COVERAGE_GOAL, FAULT_DEADLINE_FACTOR, SPEC_IDS

BASE_COLUMNS = ["run_id", "split", "map_size", "failure_level", "seed", "t_max_s", "deadline_s", "t_end_s",
                "t95_s", "cov_at_deadline", "cov_final", "coverage_ok", "victim_recall", "victim_precision",
                "false_victim_rate", "victim_matched", "victim_n_true", "victim_n_reported", "geotag_err_median_m", "score_source", "t_form_2_pass"]
SPEC_COLUMNS = [f"{p}_{s}" for s in SPEC_IDS for p in ("rho", "status")]
TAIL_COLUMNS = ["trace_sha256", "robustness_json", "config_sha256"]
COLUMNS = BASE_COLUMNS + SPEC_COLUMNS + TAIL_COLUMNS


def t_reach(t: np.ndarray, cov: np.ndarray, goal: float = COVERAGE_GOAL) -> float:
    """First time coverage reaches the goal; NaN if never."""
    idx = np.nonzero(np.asarray(cov) >= goal)[0]
    return float(t[idx[0]]) if len(idx) else math.nan


def deadline_for(level: str, t_max: float | None) -> float:
    if t_max is None:
        return math.nan
    return round((1.0 if level == "none" else FAULT_DEADLINE_FACTOR) * t_max, 1)


def row_for(run_dir: str | Path, *, run_id: str, split: str, map_size: str, failure_level: str, seed: int,
            t_max: float | None, trace: dict, robustness: dict, config_sha: str = "") -> dict:
    run_dir = Path(run_dir)
    t, cov = np.asarray(trace["t"]), np.asarray(trace["cov"])
    dl = deadline_for(failure_level, t_max)
    cov_dl = float(np.max(cov[t <= dl + 1e-9])) if not math.isnan(dl) else math.nan
    row = {"run_id": run_id, "split": split, "map_size": map_size, "failure_level": failure_level, "seed": seed,
           "t_max_s": t_max if t_max is not None else math.nan, "deadline_s": dl, "t_end_s": float(t[-1]),
           "t95_s": t_reach(t, cov), "cov_at_deadline": cov_dl, "cov_final": float(cov[-1]),
           "coverage_ok": (int(cov_dl >= COVERAGE_GOAL) if not math.isnan(cov_dl) else ""),
           "t_form_2_pass": int(bool(robustness["summary"]["t_form_2_pass"]))}
    score_p = run_dir / "score.json"
    if score_p.exists():
        sc = json.loads(score_p.read_text())
        row.update(victim_recall=sc.get("recall", math.nan), victim_precision=sc.get("precision", math.nan),
                   false_victim_rate=sc.get("false_victim_rate", math.nan),
                   victim_matched=sc.get("matched", math.nan), victim_n_true=sc.get("n_true", math.nan),
                   victim_n_reported=sc.get("n_reported", math.nan),
                   geotag_err_median_m=sc.get("geotag_err_median_m", math.nan), score_source=str(score_p.name))
    else:
        row.update(victim_recall=math.nan, victim_precision=math.nan, false_victim_rate=math.nan,
                   victim_matched=math.nan, victim_n_true=math.nan, victim_n_reported=math.nan,
                   geotag_err_median_m=math.nan, score_source="missing")
    for sid in SPEC_IDS:
        r = robustness["specs"].get(sid, {})
        row[f"rho_{sid}"] = math.nan if r.get("robustness") is None else float(r["robustness"])
        row[f"status_{sid}"] = r.get("status", "missing") + ("" if r.get("applicable", True) else "(n/a)")
    row.update(trace_sha256=robustness.get("trace_sha256", ""), robustness_json=str(run_dir / "robustness.json"),
               config_sha256=config_sha)
    return row
