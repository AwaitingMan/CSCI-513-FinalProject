"""Robustness-guided falsification (T-FORM-3): PSY-TaLiRo with Optuna TPE vs a uniform-random baseline.

    .venv/bin/python -m swarm.formal.falsify --sim swarm.formal.toy_sim --out runs/falsify_toy \
        --budget 200 --repeats 5 --procs 4

The simulator is a module exposing
    BOUNDS: dict[name -> (low, high)]                      search space (categoricals encoded as ranges)
    simulate(params: dict, seed: int) -> trace dict        exactly swarm.interfaces.trace_columns() at 10 Hz
    config(params: dict | None, seed: int) -> ScenarioConfig   used for monitor parameters (d_min, T_max, ...)
    monitor_overrides(params) -> dict                      optional, e.g. {"fault_level": "high"}
`swarm.formal.toy_sim` is a toy for testing; `swarm.formal.sim_adapter` plugs in the project simulator.

Per (spec, method, repeat) one PSY-TaLiRo campaign of exactly `budget` simulations (no early stop) minimises
that spec's RTAMT robustness. Both methods search the same box with the same budget. Every simulated trace is
monitored against *all* specs and logged (evals.jsonl). Every evaluation with robustness <= 0 on any spec is a
counterexample: its params, simulator seed and robustness are saved as JSON (replay with swarm.formal.replay);
the trace CSV is kept for the first and the most negative counterexample per (campaign, spec).
The scenario seed is fixed per campaign (`--sim-seed`) unless the simulator searches it (swarm.formal.sim_adapter
maps its `scenario_u` variable onto tuning seeds); use tuning seeds only (TARGETS rule 3).

Evaluation cache (`--cache-dir`, optional): the simulator is deterministic (checked by re-simulating every kept
counterexample, and by swarm.formal.replay), so the monitor result of (simulator, settings, seed, params) is stored
once and reused. Uniform-random campaigns with the same optimizer seed draw the same samples for every spec, so with
the cache they cost one set of simulations instead of one per spec. Budget accounting is unchanged: every campaign
still spends exactly `budget` evaluations, and cache hits are marked `"cached": true` in evals.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import staliro
from staliro import optimizers as sopt

from swarm.formal import trace_io
from swarm.formal.monitor import monitor_trace
from swarm.formal.specs import MonitorParams

DEFAULT_SPECS = ("separation", "nfz", "coverage_fault", "reassign", "detection", "comms_recovery",
                 "no_false_failure")
METHODS = ("tpe", "random")


def load_simulator(ref: str):
    mod = importlib.import_module(ref.split(":")[0])
    for name in ("BOUNDS", "simulate", "config"):
        if not hasattr(mod, name):
            raise AttributeError(f"simulator module {ref} must define {name}")
    return mod


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()
    except Exception:
        return None


def sim_settings(sim, fresh: bool = False) -> dict:
    """Simulator settings outside `params` (controller, map, T_max, code hash), if the module reports them.
    They are part of the evaluation-cache key."""
    if not hasattr(sim, "settings"):
        return {}
    return sim.settings(fresh=True) if fresh else sim.settings()


def monitor_params_for(sim, params: dict, seed: int) -> MonitorParams:
    """Monitor parameters for one simulated run; a simulator module may add `monitor_overrides(params)`."""
    over = getattr(sim, "monitor_overrides", lambda p: {})(params)
    return MonitorParams.from_config(sim.config(params, seed), **over)


class TPE(sopt.Optimizer):
    """Optuna TPE sampler as a PSY-TaLiRo optimizer; spends exactly params.budget evaluations."""

    def optimize(self, func, params):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        bounds = params.input_bounds
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=params.seed))

        def objective(trial):
            x = [trial.suggest_float(f"x{i}", iv.start, iv.end) for i, iv in enumerate(bounds)]
            return float(func.eval_sample(staliro.Sample(x)))

        study.optimize(objective, n_trials=params.budget)
        return {"best_value": study.best_value}


def make_optimizer(method: str):
    if method == "tpe":
        return TPE()
    if method == "random":
        return sopt.UniformRandom()
    raise ValueError(method)


@dataclass
class CampaignSpec:
    spec_id: str
    method: str
    repeat: int
    budget: int
    opt_seed: int
    sim_seed: int
    simulator: str
    out_dir: str
    names: list = field(default_factory=list)
    cache_dir: str | None = None

    @property
    def tag(self) -> str:
        return f"{self.spec_id}/{self.method}_r{self.repeat}"


class SwarmCost(staliro.CostFunc):
    """Simulate, monitor every spec, log, save counterexamples; return the target spec's robustness."""

    def __init__(self, camp: CampaignSpec):
        self.c = camp
        self.sim = load_simulator(camp.simulator)
        self.dir = Path(camp.out_dir) / camp.spec_id / f"{camp.method}_r{camp.repeat}"
        (self.dir / "cex").mkdir(parents=True, exist_ok=True)
        self.log = self.dir / "evals.jsonl"
        self.log.write_text("")
        self.i = 0
        self.keep = {}      # spec -> {"first": (name, params, rho), "best": (...)}
        self.git = git_head()
        self.settings = sim_settings(self.sim)
        self.cache = Path(camp.cache_dir) if camp.cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, params: dict) -> Path | None:
        if not self.cache:
            return None
        key = json.dumps({"sim": self.c.simulator, "settings": self.settings, "seed": self.c.sim_seed,
                          "params": params}, sort_keys=True)
        return self.cache / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def _simulate_and_monitor(self, params: dict, mparams: MonitorParams):
        cp = self._cache_path(params)
        if cp is not None and cp.exists():
            c = json.loads(cp.read_text())
            return None, {"specs": c["specs"]}, c["sim_s"], c["monitor_s"], True
        t0 = time.perf_counter()
        trace = self.sim.simulate(params, self.c.sim_seed)
        t_sim = time.perf_counter() - t0
        res = monitor_trace(trace, mparams)
        t_mon = time.perf_counter() - t0 - t_sim
        if cp is not None:
            keep = ("robustness", "status", "applicable", "formula", "units", "vacuous")
            c = {"params": params, "seed": self.c.sim_seed, "sim_s": round(t_sim, 4), "monitor_s": round(t_mon, 4),
                 "specs": {k: {f: v.get(f) for f in keep} for k, v in res["specs"].items()}}
            tmp = cp.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(c))
            os.replace(tmp, cp)
        return trace, res, t_sim, t_mon, False

    def evaluate(self, inputs):
        params = {k: float(v) for k, v in inputs.static.items()}
        mparams = monitor_params_for(self.sim, params, self.c.sim_seed)
        trace, res, t_sim, t_mon, cached = self._simulate_and_monitor(params, mparams)
        rob = {k: v["robustness"] for k, v in res["specs"].items()}
        status = {k: v["status"] for k, v in res["specs"].items()}
        target = rob[self.c.spec_id]
        if not res["specs"][self.c.spec_id]["applicable"]:
            raise RuntimeError(f"spec {self.c.spec_id} does not apply to this simulator's runs "
                               f"(failure level {mparams.fault_level})")
        if target is None:
            raise RuntimeError(f"spec {self.c.spec_id} is not evaluable: {res['specs'][self.c.spec_id]}")
        self.i += 1
        rec = {"i": self.i, "params": params, "robustness": rob, "status": status, "target": target,
               "sim_s": round(t_sim, 4), "monitor_s": round(t_mon, 4), "cached": cached}
        with self.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        for sid, st in status.items():
            if st == "fail" and res["specs"][sid]["applicable"]:   # e.g. coverage_tmax does not apply to fault runs
                self._save_cex(sid, params, rob, res, trace, mparams)
        return staliro.Result(target, {"robustness": rob})

    def _save_cex(self, sid, params, rob, res, trace, mparams):
        r = rob[sid]
        name = f"{sid}_i{self.i:04d}"
        cex = {
            "kind": "counterexample", "spec": sid, "robustness": r, "formula": res["specs"][sid]["formula"],
            "units": res["specs"][sid]["units"], "found_while_falsifying": self.c.spec_id,
            "method": self.c.method, "repeat": self.c.repeat, "eval_index": self.i, "opt_seed": self.c.opt_seed,
            "simulator": self.c.simulator, "sim_seed": self.c.sim_seed, "params": params,
            "monitor_params": {"d_min_m": mparams.d_min_m, "t_max_s": mparams.t_max_s,
                               "fault_level": mparams.fault_level, "detect_bound_s": mparams.detect_bound_s},
            "all_robustness": rob, "git_head": self.git, "simulator_settings": self.settings,
            "replay": f".venv/bin/python -m swarm.formal.replay {self.dir / 'cex' / (name + '.json')}",
        }
        (self.dir / "cex" / f"{name}.json").write_text(json.dumps(cex, indent=1))
        k = self.keep.setdefault(sid, {})
        if "first" not in k:
            k["first"] = (name, params, r)
        if r < k.get("best", (None, None, np.inf))[2]:
            k["best"] = (name, params, r)

    def finalize(self) -> dict:
        """Re-simulate the first and the most negative counterexample per spec and keep their traces.

        The re-simulation doubles as a determinism check (robustness must be bit-identical)."""
        report = {}
        for sid, k in self.keep.items():
            for role in ("first", "best"):
                name, params, r = k[role]
                cp = self.dir / "cex" / f"{name}.json"
                cex = json.loads(cp.read_text())
                if "trace" in cex:          # same counterexample is both first and best
                    cex["saved_as"] = sorted(set(cex.get("saved_as", [])) | {role})
                    cp.write_text(json.dumps(cex, indent=1))
                    report.setdefault(sid, {})[role] = {"cex": str(cp), "robustness": r,
                                                        "resim_identical": cex["resim_identical"]}
                    continue
                trace = self.sim.simulate(params, self.c.sim_seed)
                res = monitor_trace(trace, monitor_params_for(self.sim, params, self.c.sim_seed))
                r2 = res["specs"][sid]["robustness"]
                tp = self.dir / "cex" / f"{name}.trace.csv"
                trace_io.write_trace(trace, tp)
                cex.update(trace=str(tp), resim_robustness=r2, resim_identical=bool(r2 == r),
                           saved_as=sorted(set(cex.get("saved_as", [])) | {role}))
                cp.write_text(json.dumps(cex, indent=1))
                report.setdefault(sid, {})[role] = {"cex": str(cp), "robustness": r, "resim_identical": r2 == r}
        return report


def run_campaign(camp: CampaignSpec) -> dict:
    logging.getLogger("staliro").setLevel(logging.WARNING)
    sim = load_simulator(camp.simulator)
    names = list(sim.BOUNDS)
    cost = SwarmCost(camp)
    opts = staliro.TestOptions(runs=1, iterations=camp.budget, seed=camp.opt_seed, tspan=(0.0, 1.0),
                               static_inputs={n: tuple(sim.BOUNDS[n]) for n in names})
    t0 = time.perf_counter()
    run = staliro.test(cost, make_optimizer(camp.method), opts)[0]
    wall = time.perf_counter() - t0
    kept = cost.finalize()
    costs = [float(e.cost) for e in run.evaluations]
    first = next((k + 1 for k, c in enumerate(costs) if c <= 0), None)
    n_cex = sum(c <= 0 for c in costs)
    best_i = int(np.argmin(costs))
    out = {"spec": camp.spec_id, "method": camp.method, "repeat": camp.repeat, "opt_seed": camp.opt_seed,
           "sim_seed": camp.sim_seed, "n_sims": len(costs), "falsified": first is not None,
           "sims_to_first_cex": first, "n_cex": int(n_cex), "best_robustness": float(costs[best_i]),
           "best_eval_index": best_i + 1, "kept_traces": kept, "wall_s": round(wall, 2), "log": str(cost.log),
           "simulator_settings": cost.settings,
           "code_sha256": cost.settings.get("code_sha256"),
           "code_changed_during_campaign": sim_settings(sim, fresh=True).get("code_sha256") != cost.settings.get("code_sha256"),
           "best_so_far": np.minimum.accumulate(costs).tolist()}
    (cost.dir / "campaign.json").write_text(json.dumps(out, indent=1))
    return out


def summarise(results: list[dict]) -> dict:
    summ = {}
    for sid in sorted({r["spec"] for r in results}):
        summ[sid] = {}
        for m in METHODS:
            rs = [r for r in results if r["spec"] == sid and r["method"] == m]
            if not rs:
                continue
            firsts = [r["sims_to_first_cex"] for r in rs if r["falsified"]]
            summ[sid][m] = {
                "campaigns_falsified": f"{len(firsts)}/{len(rs)}",
                "n_falsified": len(firsts), "n_campaigns": len(rs),
                "median_sims_to_first_cex": float(np.median(firsts)) if firsts else None,
                "sims_to_first_cex": [r["sims_to_first_cex"] for r in rs],
                "total_cex_evals": int(sum(r["n_cex"] for r in rs)),
                "median_best_robustness": float(np.median([r["best_robustness"] for r in rs])),
                "min_best_robustness": float(np.min([r["best_robustness"] for r in rs])),
                "sims_per_campaign": sorted({r["n_sims"] for r in rs}),
            }
    return summ


def write_csvs(results: list[dict], summ: dict, meta: dict, out: Path) -> None:
    """summary.csv (one row per spec x method) and campaigns.csv (one row per campaign), for the stats check."""
    import csv
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spec", "method", "budget", "n_campaigns", "n_falsified", "median_sims_to_first_cex",
                    "total_cex_evals", "median_best_robustness", "min_best_robustness"])
        for sid, by in summ.items():
            for m, s in by.items():
                w.writerow([sid, m, meta["budget"], s["n_campaigns"], s["n_falsified"],
                            "" if s["median_sims_to_first_cex"] is None else repr(s["median_sims_to_first_cex"]),
                            s["total_cex_evals"], repr(s["median_best_robustness"]), repr(s["min_best_robustness"])])
    with (out / "campaigns.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = ["spec", "method", "repeat", "opt_seed", "sim_seed", "n_sims", "falsified", "sims_to_first_cex",
                "n_cex", "best_robustness", "best_eval_index", "wall_s", "log"]
        w.writerow(cols)
        for r in results:
            w.writerow([("" if r[c] is None else (int(r[c]) if isinstance(r[c], bool) else r[c])) for c in cols])


def summary_markdown(summ: dict, meta: dict) -> str:
    lines = [f"Falsification summary (simulator `{meta['simulator']}`, budget {meta['budget']} sims per campaign, "
             f"{meta['repeats']} campaigns per spec and method, sim seed {meta['sim_seed']}).", "",
             "| spec | method | campaigns falsified | median sims to 1st cex | counterexample evals | median best rho | min best rho |",
             "|---|---|---|---|---|---|---|"]
    for sid, by in summ.items():
        for m, s in by.items():
            med = "-" if s["median_sims_to_first_cex"] is None else f"{s['median_sims_to_first_cex']:g}"
            lines.append(f"| {sid} | {m} | {s['campaigns_falsified']} | {med} | {s['total_cex_evals']} | "
                         f"{s['median_best_robustness']:.4g} | {s['min_best_robustness']:.4g} |")
    return "\n".join(lines) + "\n"


def plot_curves(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = sorted({r["spec"] for r in results})
    ncol = min(4, len(specs))
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    colors = {"tpe": "#1f6feb", "random": "#d1242f"}
    for ax, sid in zip(axes.ravel(), specs):
        for m in METHODS:
            curves = [np.array(r["best_so_far"]) for r in results if r["spec"] == sid and r["method"] == m]
            if not curves:
                continue
            L = min(len(c) for c in curves)
            C = np.stack([c[:L] for c in curves])
            x = np.arange(1, L + 1)
            ax.plot(x, np.median(C, 0), color=colors[m], label=f"{m} (median of {len(curves)})")
            ax.fill_between(x, C.min(0), C.max(0), color=colors[m], alpha=0.15)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(sid, fontsize=10)
        ax.set_xlabel("simulations")
        ax.set_ylabel("best robustness so far")
        lo = min(np.min(r["best_so_far"]) for r in results if r["spec"] == sid)
        hi = np.percentile([r["best_so_far"][0] for r in results if r["spec"] == sid], 75)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(specs):]:
        ax.axis("off")
    fig.suptitle("Falsification: best robustness vs simulations (band = min..max over campaigns)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", default="swarm.formal.toy_sim", help="simulator module (BOUNDS, simulate, config)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--specs", nargs="*", default=list(DEFAULT_SPECS))
    ap.add_argument("--methods", nargs="*", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--budget", type=int, default=200, help="simulations per campaign")
    ap.add_argument("--repeats", type=int, default=1, help="independent campaigns per spec and method")
    ap.add_argument("--sim-seed", type=int, default=0, help="scenario seed, fixed per campaign (tuning seeds only)")
    ap.add_argument("--opt-seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cache-dir", default=None, help="evaluation cache for the deterministic simulator (optional)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    camps = [CampaignSpec(s, m, r, a.budget, a.opt_seed0 + r, a.sim_seed, a.sim, str(out), cache_dir=a.cache_dir)
             for s in a.specs for m in a.methods for r in range(a.repeats)]
    t0 = time.time()
    if a.procs > 1:
        with Pool(a.procs, maxtasksperchild=1) as pool:      # fresh process per campaign: code hash = code run
            results = pool.map(run_campaign, camps, chunksize=1)
    else:
        results = [run_campaign(c) for c in camps]
    code_now = sim_settings(load_simulator(a.sim), fresh=True).get("code_sha256")
    hashes = sorted({json.dumps(r.get("code_sha256"), sort_keys=True) for r in results})
    meta = {"code_sha256_per_campaign_distinct": [json.loads(h) for h in hashes],
            "code_consistent": len(hashes) == 1 and not any(r.get("code_changed_during_campaign") for r in results)
                               and json.loads(hashes[0]) == code_now,
            "code_sha256_at_end": code_now,
            "simulator": a.sim, "budget": a.budget, "repeats": a.repeats, "sim_seed": a.sim_seed,
            "specs": a.specs, "methods": a.methods, "opt_seeds": [a.opt_seed0 + r for r in range(a.repeats)],
            "wall_s": round(time.time() - t0, 1), "git_head": git_head(),
            "simulator_settings": sim_settings(load_simulator(a.sim)), "cache_dir": a.cache_dir,
            "bounds": {k: list(v) for k, v in load_simulator(a.sim).BOUNDS.items()}}
    summ = summarise(results)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summ, "campaigns": [
        {k: v for k, v in r.items() if k != "best_so_far"} for r in results]}, indent=1))
    (out / "curves.json").write_text(json.dumps([{k: r[k] for k in ("spec", "method", "repeat", "best_so_far")}
                                                 for r in results]))
    write_csvs(results, summ, meta, out)
    md = summary_markdown(summ, meta)
    (out / "summary.md").write_text(md)
    plot_curves(results, out / "falsification_curves.png")
    print(md)
    print(f"wall {meta['wall_s']} s; logs under {out}; plot {out / 'falsification_curves.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
