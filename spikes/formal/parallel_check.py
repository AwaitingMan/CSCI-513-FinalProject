"""Check that psy-taliro evaluates a CMA-ES population in parallel (TestOptions.processes)."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import staliro
from staliro import optimizers as sopt
from staliro.specifications import rtamt as srtamt
import falsify_toy as ft, toy_swarm as ts

class CMAESBatch(sopt.Optimizer):
    def optimize(self, func, params):
        import cma
        lo = np.array([b.start for b in params.input_bounds]); hi = np.array([b.end for b in params.input_bounds])
        rng = np.random.default_rng(params.seed); left = params.budget
        es = cma.CMAEvolutionStrategy(rng.random(len(lo)), 0.3, {"bounds": [0, 1], "seed": params.seed, "verbose": -9})
        while left > 0 and not es.stop():
            X = es.ask()[:left]
            f = func.eval_samples([staliro.Sample(lo + (hi - lo) * np.asarray(x)) for x in X])   # batch -> parallel
            left -= len(X)
            if len(X) == es.popsize: es.tell(X, list(f))

if __name__ == "__main__":
    for procs in [None, 4]:
        opts = staliro.TestOptions(runs=1, iterations=72, seed=7, tspan=(0, ts.T_END), processes=procs,
                                   static_inputs={n: ts.BOUNDS[n] for n in ft.NAMES})
        t0 = time.perf_counter()
        run = staliro.test(ft.toy_model, srtamt.parse_discrete(ft.PHI), CMAESBatch(), opts)[0]
        print(f"processes={procs}: {len(run.evaluations)} sims in {time.perf_counter()-t0:.1f}s, best rho={min(e.cost for e in run.evaluations):.4f}")
