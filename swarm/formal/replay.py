"""Replay a saved counterexample: re-simulate with the logged params and seed, re-monitor, compare robustness.

    .venv/bin/python -m swarm.formal.replay runs/falsify_toy/separation/tpe_r0/cex/separation_i0042.json [--plot]

Writes <cex>.replay.json (and <cex>.replay.png with --plot). Exit code 0 only if the replayed robustness of the
counterexample's spec is bit-identical to the logged one and still <= 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from swarm.formal import trace_io
from swarm.formal.falsify import load_simulator, monitor_params_for
from swarm.formal.monitor import monitor_trace
from swarm.interfaces import DRONE_IDS, SEP_PAIRS


def replay(cex_path: str | Path, plot: bool = False) -> dict:
    cex_path = Path(cex_path)
    cex = json.loads(cex_path.read_text())
    sim = load_simulator(cex["simulator"])
    trace = sim.simulate(cex["params"], cex["sim_seed"])
    res = monitor_trace(trace, monitor_params_for(sim, cex["params"], cex["sim_seed"]))
    r = res["specs"][cex["spec"]]["robustness"]
    out = {"cex": str(cex_path), "spec": cex["spec"], "logged_robustness": cex["robustness"],
           "replayed_robustness": r, "identical": r == cex["robustness"], "still_violated": r <= 0,
           "all_replayed_robustness": {k: v["robustness"] for k, v in res["specs"].items()},
           "simulator": cex["simulator"], "sim_seed": cex["sim_seed"], "params": cex["params"]}
    tp = cex_path.with_suffix(".replay.trace.csv")
    trace_io.write_trace(trace, tp)
    out["trace"] = str(tp)
    if plot:
        out["plot"] = str(plot_replay(trace, cex, cex_path.with_suffix(".replay.png")))
    cex_path.with_suffix(".replay.json").write_text(json.dumps(out, indent=1))
    return out


def plot_replay(trace: dict, cex: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = trace["t"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for d in DRONE_IDS:
        alive = trace[f"alive_{d}"] >= 0.5
        a1.plot(trace[f"x_{d}"][alive], trace[f"y_{d}"][alive], label=d, lw=1.2)
        a1.plot(trace[f"x_{d}"][0], trace[f"y_{d}"][0], "o", ms=4, color=a1.lines[-1].get_color())
    a1.set_aspect("equal")
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    a1.legend(fontsize=8)
    a1.set_title("drone paths (airborne part)")
    sid = cex["spec"]
    if sid == "separation":
        for p in SEP_PAIRS:
            s = np.where(trace[f"sep_{p}"] >= 999, np.nan, trace[f"sep_{p}"])
            a2.plot(t, s, lw=1, label=p)
        a2.axhline(cex["monitor_params"]["d_min_m"], color="k", ls="--", lw=0.8, label="d_min")
        a2.set_ylim(0, 30)
        a2.set_ylabel("separation [m]")
    elif sid == "nfz":
        for d in DRONE_IDS:
            a2.plot(t, trace[f"nfz_sd_{d}"], lw=1, label=d)
        a2.axhline(0, color="k", ls="--", lw=0.8)
        a2.set_ylim(-10, 40)
        a2.set_ylabel("signed distance to NFZ [m]")
    else:
        for c in ("orphan_age", "link_age_max", "cov", "blackout", "fault_det"):
            a2.plot(t, trace[c], lw=1, label=c)
        a2.set_ylabel("signal")
    a2.set_xlabel("t [s]")
    a2.legend(fontsize=7)
    a2.set_title(f"{sid}: robustness {cex['robustness']:.4g} {cex['units']}")
    fig.suptitle(f"Counterexample replay ({cex['simulator']}, sim seed {cex['sim_seed']}, {cex['method']})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cex", nargs="+", help="counterexample JSON file(s)")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)
    ok = True
    for c in a.cex:
        r = replay(c, plot=a.plot)
        ok &= r["identical"] and r["still_violated"]
        print(f"{c}: spec {r['spec']} logged {r['logged_robustness']!r} replayed {r['replayed_robustness']!r} "
              f"identical={r['identical']} still_violated={r['still_violated']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
