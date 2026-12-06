"""Run (or ingest) the evaluation matrix and write one results-CSV row per run.

    .venv/bin/python -m swarm.experiments.runner --split held_out --sim swarm.formal.sim_adapter:run_config --procs 4
    .venv/bin/python -m swarm.experiments.runner --split held_out --reuse     # monitor + score existing runs only

For every run: simulate (unless --reuse finds runs_root/<run_id>/trace.csv), monitor all STL specs
(robustness.json + robustness_signals.csv next to the trace), score victims (swarm.experiments.score -> score.json,
when the run logged tags.jsonl, i.e. perception was wired: --sim swarm.sim.run:run_config_onnx or run_config_sensor),
compute the metrics row. Then write the CSV, the plots
and the offline dashboard. Held-out runs require a calibrated T_max for every map size and `frozen = true` in the
config (or --allow-unfrozen, which is recorded in every row's split column as "held_out_UNFROZEN").
"""
from __future__ import annotations

import argparse
import csv
import importlib
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from swarm.experiments import config as xcfg
from swarm.experiments.metrics import COLUMNS, row_for
from swarm.formal import monitor, trace_io


def load_runner(ref: str):
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def _job(args) -> dict:
    cfg_path, run, t_max, sim_ref, runs_root, reuse, frames, split_label = args
    cfg = xcfg.load(cfg_path)
    run_dir = Path(runs_root) / run.run_id
    trace_p = run_dir / "trace.csv"
    t0 = time.perf_counter()
    if not (reuse and trace_p.exists()):
        if sim_ref is None:
            raise FileNotFoundError(f"{trace_p} missing and no --sim given")
        scen = xcfg.scenario_for(cfg, run, t_max, frames=frames)
        os.environ["SWARM_EXPERIMENT_CONFIG"] = str(cfg["_path"])     # perception entries read [perception] here
        trace_p = Path(load_runner(sim_ref)(scen, run_dir))
    t_sim = time.perf_counter() - t0
    if (run_dir / "tags.jsonl").exists() and (run_dir / "truth" / "ground_truth.json").exists():
        from swarm.experiments import score as xscore
        xscore.score_run(run_dir)
    tm = t_max.get(run.map_size)
    doc = monitor.run(trace_p, run_dir / "robustness.json", d_min=float(cfg["scenario"]["d_min_m"]), t_max=tm,
                      fault_level=run.failure_level)
    trace = trace_io.read_trace(trace_p)
    row = row_for(run_dir, run_id=run.run_id, split=split_label, map_size=run.map_size,
                  failure_level=run.failure_level, seed=run.seed, t_max=tm, trace=trace, robustness=doc,
                  config_sha=cfg["_sha256"])
    row["_sim_s"] = round(t_sim, 2)
    return row


def write_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["map_size"], r["failure_level"], r["seed"]))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else (repr(v) if isinstance(v, float) else v))
                        for k, v in r.items()})
    return path


def run_matrix(cfg_path, split: str, sim_ref: str | None, runs_root, results_csv, *, procs: int = 4,
               reuse: bool = False, frames: bool | None = None, allow_unfrozen: bool = False,
               t_max_file: str | None = None, make_plots: bool = True, plots_dir=None, dashboard=None) -> dict:
    cfg = xcfg.load(cfg_path)
    t_max = xcfg.load_t_max(cfg, t_max_file)
    label = split
    if split == "held_out":
        missing = [m for m in cfg["matrix"]["map_sizes"] if m not in t_max]
        if missing:
            raise xcfg.ConfigError(f"held-out runs need calibrated T_max; missing for {missing}")
        if not cfg.get("frozen"):
            if not allow_unfrozen:
                raise xcfg.ConfigError("config.toml is not frozen (pending decisions); pass --allow-unfrozen to run anyway")
            label = "held_out_UNFROZEN"
    runs = xcfg.matrix_runs(cfg, split)
    pre = getattr(load_runner(sim_ref), "preflight", None) if sim_ref and not reuse else None
    if pre is not None:                 # fitted-perception guard (swarm.sim.run) once, before any run starts
        pre(cfg["_path"])
    jobs = [(cfg["_path"], r, t_max, sim_ref, str(runs_root), reuse, frames, label) for r in runs]
    t0 = time.time()
    if procs > 1:
        with Pool(procs) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
    else:
        rows = [_job(j) for j in jobs]
    out = write_csv(rows, results_csv)
    res = {"results_csv": str(out), "n_runs": len(rows), "wall_s": round(time.time() - t0, 1)}
    if make_plots:
        from swarm.experiments import dashboard as dash
        from swarm.experiments import plots
        pdir = Path(plots_dir or Path(results_csv).parent / "plots")
        res["plots"] = [str(p) for p in plots.make_all(out, Path(runs_root), pdir)]
        res["dashboard"] = str(dash.build(out, Path(runs_root), Path(dashboard or Path(results_csv).parent /
                                                                          "dashboard.html")))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(xcfg.DEFAULT_CONFIG))
    ap.add_argument("--split", choices=list(xcfg.SPLITS), default="held_out")
    ap.add_argument("--sim", help="simulator runner module:function taking (ScenarioConfig, out_dir) -> trace.csv path")
    ap.add_argument("--runs-root")
    ap.add_argument("--results")
    ap.add_argument("--t-max-file")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="reuse existing traces; only monitor and score")
    ap.add_argument("--no-frames", action="store_true", help="fast mode (not for reported perception numbers)")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    cfg = xcfg.load(a.config)
    out = cfg["output"]
    res = run_matrix(a.config, a.split, a.sim, a.runs_root or out["runs_root"], a.results or out["results_csv"],
                     procs=a.procs, reuse=a.reuse, frames=False if a.no_frames else None,
                     allow_unfrozen=a.allow_unfrozen, t_max_file=a.t_max_file, make_plots=not a.no_plots,
                     plots_dir=out["plots_dir"] if not a.results else None,
                     dashboard=out["dashboard"] if not a.results else None)
    for k, v in res.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
