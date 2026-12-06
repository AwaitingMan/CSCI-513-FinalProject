"""Falsification spike: PSY-TaLiRo (v3 API) + RTAMT robustness over the toy 4-drone model.

Optimizers compared at equal budget (200 simulations per run, N_SEEDS independent runs each):
  random  : staliro.optimizers.UniformRandom      (built in)
  annealing: staliro.optimizers.DualAnnealing     (built in, scipy dual_annealing)
  cmaes   : custom staliro Optimizer wrapping pycma (bounds-normalised, IPOP restarts)
  tpe     : custom staliro Optimizer wrapping optuna TPESampler
Usage: D_MIN=1.0 python falsify_toy.py <outdir> [n_seeds] [budget]
"""
import sys, json, time, math, logging, os
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import staliro
from staliro import optimizers as sopt, models
from staliro.specifications import rtamt as srtamt
import toy_swarm as ts

D_MIN = float(os.environ.get("D_MIN", "1.0"))
PHI = "always(" + " and ".join(f"(sep_{i}{j} >= {D_MIN})" for i, j in ts.PAIRS) + ")"
NAMES = list(ts.BOUNDS)


@staliro.blackbox(step_size=0.1)   # step_size only matters for time-varying input signals (none here)
def toy_model(inputs):
    s = inputs.static
    t, P, sep = ts.simulate(*(s[n] for n in NAMES))
    states = [{k: float(v[i]) for k, v in sep.items()} for i in range(len(t))]
    return models.Trace(times=t.tolist(), states=states)


class CMAES(sopt.Optimizer):
    """pycma in the unit cube with IPOP restarts; spends exactly params.budget evaluations."""

    def optimize(self, func, params):
        import cma
        lo = np.array([b.start for b in params.input_bounds]); hi = np.array([b.end for b in params.input_bounds])
        rng = np.random.default_rng(params.seed)
        left, popsize, restarts = params.budget, None, 0
        while left > 0:
            opts = {"bounds": [0, 1], "seed": int(rng.integers(1, 2**31 - 1)), "verbose": -9}
            if popsize:
                opts["popsize"] = popsize
            es = cma.CMAEvolutionStrategy(rng.random(len(lo)), 0.3, opts)
            while not es.stop() and left > 0:
                X = es.ask()[:left]
                f = [func.eval_sample(staliro.Sample(lo + (hi - lo) * np.asarray(x))) for x in X]
                left -= len(X)
                if len(X) == es.popsize:
                    es.tell(X, f)
            popsize = 2 * es.popsize; restarts += 1
        return {"restarts": restarts - 1}


class TPE(sopt.Optimizer):
    def optimize(self, func, params):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        b = params.input_bounds
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=params.seed))
        def obj(trial):
            x = [trial.suggest_float(f"x{i}", iv.start, iv.end) for i, iv in enumerate(b)]
            return func.eval_sample(staliro.Sample(x))
        study.optimize(obj, n_trials=params.budget)
        return None


OPTIMIZERS = {
    "random": lambda: sopt.UniformRandom(),
    "annealing": lambda: sopt.DualAnnealing(),
    "cmaes": lambda: CMAES(),
    "tpe": lambda: TPE(),
}


def job(args):
    name, seed, budget = args
    spec = srtamt.parse_discrete(PHI)
    opts = staliro.TestOptions(runs=1, iterations=budget, seed=seed, tspan=(0, ts.T_END),
                               static_inputs={n: ts.BOUNDS[n] for n in NAMES})
    t0 = time.perf_counter()
    run = staliro.test(toy_model, spec, OPTIMIZERS[name](), opts)[0]
    costs = [float(e.cost) for e in run.evaluations]
    xs = [list(map(float, e.inputs.static.values())) for e in run.evaluations]
    return {"optimizer": name, "seed": seed, "seconds": time.perf_counter() - t0, "costs": costs, "inputs": xs}


if __name__ == "__main__":
    out = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    budget = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    jobs = [(n, 1000 + s, budget) for n in OPTIMIZERS for s in range(n_seeds)]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"total wall {time.time() - t0:.1f}s for {len(jobs)} runs x {budget} sims; spec: {PHI}")
    json.dump({"phi": PHI, "d_min": D_MIN, "bounds": ts.BOUNDS, "budget": budget, "runs": res},
              open(f"{out}/falsification_runs_dmin{D_MIN}.json", "w"))
    summary = {}
    for n in OPTIMIZERS:
        rs = [r for r in res if r["optimizer"] == n]
        firsts = [next((k + 1 for k, c in enumerate(r["costs"]) if c < 0), None) for r in rs]
        found = [f for f in firsts if f is not None]
        best = [min(r["costs"]) for r in rs]
        summary[n] = {"falsified_runs": f"{len(found)}/{len(rs)}",
                      "median_sims_to_first_cex": float(np.median(found)) if found else None,
                      "mean_sims_to_first_cex": float(np.mean(found)) if found else None,
                      "median_best_rob": float(np.median(best)), "min_best_rob": float(np.min(best)),
                      "n_evals_each": sorted({len(r["costs"]) for r in rs}),
                      "mean_run_seconds": float(np.mean([r["seconds"] for r in rs]))}
        print(n, summary[n])
    json.dump(summary, open(f"{out}/falsification_summary_dmin{D_MIN}.json", "w"), indent=1)
