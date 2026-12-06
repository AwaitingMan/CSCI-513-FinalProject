"""T_max calibration per map size, on TUNING seeds only, failure level 'none' (T-COORD-2: fixed before evaluation).

    .venv/bin/python -m swarm.experiments.calibrate --sim swarm.formal.sim_adapter:run_config --procs 4
    .venv/bin/python -m swarm.experiments.calibrate --reuse      # from existing runs_root/calib/<map>_none_s<seed>/

T_max(map) = round_up(factor x max over tuning seeds of t95), t95 = first time cov >= 0.95. If any tuning run never
reaches 0.95, T_max for that map size is left unset (null) and the reason recorded: held-out runs then refuse to
start for that size, because the target cannot be checked against an invented deadline.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

from swarm.experiments import config as xcfg
from swarm.experiments.metrics import t_reach
from swarm.experiments.runner import load_runner
from swarm.formal import trace_io


def _job(args):
    cfg_path, run, sim_ref, root, reuse, frames = args
    cfg = xcfg.load(cfg_path)
    d = Path(root) / run.run_id
    tp = d / "trace.csv"
    if not (reuse and tp.exists()):
        if sim_ref is None:
            raise FileNotFoundError(f"{tp} missing and no --sim given")
        scen = xcfg.scenario_for(cfg, run, None, require_t_max=False, frames=frames)
        tp = Path(load_runner(sim_ref)(scen, d))
    tr = trace_io.read_trace(tp)
    return {"map_size": run.map_size, "seed": run.seed, "t95_s": t_reach(tr["t"], tr["cov"],
                                                                          cfg["calibration"]["coverage_goal"]),
            "t_end_s": float(tr["t"][-1]), "cov_final": float(tr["cov"][-1]), "trace": str(tp),
            "trace_sha256": trace_io.sha256_file(tp)}


def compute(cfg: dict, rows: list[dict]) -> dict:
    cal = cfg["calibration"]
    tun = set(xcfg.seeds(cfg, "tuning"))
    out = {}
    for m in cfg["matrix"]["map_sizes"]:
        rs = [r for r in rows if r["map_size"] == m]
        bad = sorted(set(r["seed"] for r in rs) - tun)
        if bad:
            raise xcfg.ConfigError(f"calibration rows for {m} use non-tuning seeds {bad}")
        t95 = [r["t95_s"] for r in rs]
        rec = {"seeds": sorted(r["seed"] for r in rs), "t95_s": {str(r["seed"]): r["t95_s"] for r in rs},
               "factor": cal["factor"], "round_up_to_s": cal["round_up_to_s"]}
        if not rs:
            rec.update(t_max_s=None, reason="no tuning runs")
        elif any(math.isnan(x) for x in t95):
            rec.update(t_max_s=None, reason="a tuning run never reached the coverage goal: "
                                            + ", ".join(str(r["seed"]) for r in rs if math.isnan(r["t95_s"])))
        else:
            q = cal["round_up_to_s"]
            # round(.., 9) so float noise (1.1 x 200 = 220.00000000000003) does not push T_max up one step
            rec.update(t_max_s=math.ceil(round(cal["factor"] * max(t95) / q, 9)) * q, slowest_t95_s=max(t95))
        out[m] = rec
    return out


def clean(x):
    """NaN -> None recursively, so the JSON file is valid JSON."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(xcfg.DEFAULT_CONFIG))
    ap.add_argument("--sim")
    ap.add_argument("--runs-root", help="default: <output.runs_root>/calib")
    ap.add_argument("--out", help="default: calibration.t_max_file from the config")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--no-frames", action="store_true",
                    help="fast mode; coverage does not depend on the detector, so T_max may be calibrated without frames")
    a = ap.parse_args(argv)
    cfg = xcfg.load(a.config)
    root = Path(a.runs_root or Path(cfg["output"]["runs_root"]) / "calib")
    runs = [xcfg.RunSpec(m, "none", s, "tuning") for m in cfg["matrix"]["map_sizes"] for s in xcfg.seeds(cfg, "tuning")]
    jobs = [(cfg["_path"], r, a.sim, str(root), a.reuse, False if a.no_frames else None) for r in runs]
    t0 = time.time()
    if a.procs > 1:
        with Pool(a.procs) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
    else:
        rows = [_job(j) for j in jobs]
    doc = {"t_max": compute(cfg, rows), "runs": rows, "config": cfg["_path"], "config_sha256": cfg["_sha256"],
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_head": git_head(),
           "wall_s": round(time.time() - t0, 1), "split": "tuning"}
    out = Path(a.out) if a.out else xcfg.t_max_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(doc), indent=1))
    for m, rec in doc["t_max"].items():
        print(f"{m:7s} T_max = {rec['t_max_s']}  (t95 per tuning seed: {rec['t95_s']}){'  ' + rec.get('reason', '')}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
