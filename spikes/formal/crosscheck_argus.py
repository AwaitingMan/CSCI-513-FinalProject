"""Independent second monitor: argus-temporal-logic (Rust) on the same traces, sep + nfz + coverage specs."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argus
from monitor_rtamt import load, PAIRS, DRONES
F = sys.argv[1]
out = {}
for sc in ["nominal_nearmiss", "nominal_violation", "fault", "comms"]:
    s = load(f"{F}/traces/trace_{sc}.csv")
    specs = {
        "sep": "G(" + " & ".join(f"(sep_{i}{j} >= 2.0)" for i, j in PAIRS) + ")",
        "nfz": "G(" + " & ".join(f"(nfz_sd_{d} >= 0.0)" for d in DRONES) + ")",
        "cov by T_max": "F[0,300](cov >= 0.95)",
    }
    out[sc] = {}
    for name, f in specs.items():
        try:
            e = argus.parse_expr(f)
            used = [k for k in s if k != "t" and k in f]
            tr = argus.Trace({k: argus.FloatSignal.from_samples(list(zip(s["t"].tolist(), s[k].tolist())), interpolation_method="constant") for k in used})
            r = argus.eval_robust_semantics(e, tr, interpolation_method="constant").at(0)
        except Exception as ex:
            r = f"ERROR {type(ex).__name__}: {ex}"
        out[sc][name] = r
        print(f"{sc:18s} {name:13s} argus rho = {r}")
json.dump(out, open(f"{F}/crosscheck_argus.json", "w"), indent=1)
