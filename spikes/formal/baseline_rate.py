"""Monte Carlo estimate of the violation probability of the toy model under uniform sampling (numpy, no STL)."""
import sys, json, os
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_swarm as ts
lo = np.array([b[0] for b in ts.BOUNDS.values()]); hi = np.array([b[1] for b in ts.BOUNDS.values()])
def f(seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(1000):
        x = lo + (hi - lo) * rng.random(7); _, _, sep = ts.simulate(*x)
        out.append(min(v.min() for v in sep.values()))
    return out
if __name__ == "__main__":
    with Pool(4) as p: ms = np.concatenate(p.map(f, range(8)))
    res = {"n": len(ms), "quantiles": {q: float(np.quantile(ms, q)) for q in [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.5]}}
    for d in [0.25, 0.5, 0.75, 1.0]:
        p = float((ms < d).mean()); res[f"P(minsep<{d})"] = p; res[f"P(random finds in 200 | d_min={d})"] = 1 - (1 - p) ** 200
    print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[1], "w"), indent=1)
