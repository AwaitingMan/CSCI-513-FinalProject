"""Plot robustness-vs-iteration for the falsification runs and replay the best counterexample."""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_swarm as ts
import rtamt

F = sys.argv[1]
COL = {"random": "#7f7f7f", "annealing": "#1f77b4", "cmaes": "#d62728", "tpe": "#2ca02c"}
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
for row, dmin in enumerate(["1.0", "0.15"]):
    D = json.load(open(f"{F}/falsification_runs_dmin{dmin}.json"))
    for name, c in COL.items():
        rs = [r for r in D["runs"] if r["optimizer"] == name]
        best = np.array([np.minimum.accumulate(r["costs"]) for r in rs])
        it = np.arange(1, best.shape[1] + 1)
        med, q1, q3 = np.median(best, 0), np.quantile(best, 0.25, 0), np.quantile(best, 0.75, 0)
        axs[row, 0].plot(it, med, color=c, label=f"{name} (median of {len(rs)})")
        axs[row, 0].fill_between(it, q1, q3, color=c, alpha=0.15)
        first = [next((k + 1 for k, v in enumerate(r["costs"]) if v < 0), np.inf) for r in rs]
        axs[row, 1].step(it, [(np.array(first) <= k).mean() for k in it], color=c, where="post", label=name)
    axs[row, 0].axhline(0, color="k", lw=0.8)
    axs[row, 0].set_ylim(-1.0 if dmin == "1.0" else -0.2, 3.0)
    axs[row, 0].set_title(f"d_min = {dmin} m: best-so-far robustness (median, IQR band)")
    axs[row, 0].set_xlabel("simulations"); axs[row, 0].set_ylabel("min robustness so far [m]"); axs[row, 0].legend(fontsize=8)
    axs[row, 1].set_title(f"d_min = {dmin} m: fraction of runs falsified vs simulations")
    axs[row, 1].set_xlabel("simulations"); axs[row, 1].set_ylabel("fraction of 20 runs with rho < 0"); axs[row, 1].legend(fontsize=8)
    axs[row, 1].set_ylim(0, 1.02)
plt.tight_layout(); plt.savefig(f"{F}/falsification_robustness_vs_iteration.png", dpi=110)

# --- replay the most negative counterexample (hard instance) and re-monitor it from scratch ---
D = json.load(open(f"{F}/falsification_runs_dmin0.15.json"))
best = min(((r["costs"][k], r["inputs"][k], r["optimizer"], r["seed"]) for r in D["runs"] for k in range(len(r["costs"]))), key=lambda z: z[0])
rob_logged, x, opt, seed = best
names = list(ts.BOUNDS)
t, P, sep = ts.simulate(*x)
spec = rtamt.StlDiscreteTimeSpecification(); spec.unit = "s"; spec.set_sampling_period(100, "ms", 0.1)
for k in sep: spec.declare_var(k, "float")
spec.spec = D["phi"]; spec.parse()
rob_replay = spec.evaluate({"time": t.tolist(), **{k: v.tolist() for k, v in sep.items()}})[0][1]
cex = {"found_by": opt, "seed": seed, "inputs": dict(zip(names, x)), "phi": D["phi"],
       "robustness_logged": rob_logged, "robustness_replayed": rob_replay,
       "replay_identical": abs(rob_logged - rob_replay) < 1e-9,
       "worst_pair": min(sep, key=lambda k: sep[k].min()), "t_of_min": float(t[np.argmin(sep[min(sep, key=lambda k: sep[k].min())])])}
json.dump(cex, open(f"{F}/counterexample_best.json", "w"), indent=1)
print(json.dumps(cex, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
for i, (nm, c) in enumerate(zip(["s0", "s1", "s2", "c"], ["C0", "C1", "C2", "k"])):
    ax[0].plot(P[:, i, 0], P[:, i, 1], c, lw=1, label=nm); ax[0].plot(*P[0, i], "o", color=c)
k = np.argmin(sep[cex["worst_pair"]]); i, j = int(cex["worst_pair"][4]), int(cex["worst_pair"][5])
ax[0].plot([P[k, i, 0], P[k, j, 0]], [P[k, i, 1], P[k, j, 1]], "m*", ms=14, label=f"min {cex['worst_pair']} at t={t[k]:.1f}s")
ax[0].set_aspect("equal"); ax[0].legend(fontsize=8); ax[0].set_title(f"Replayed counterexample ({opt}), rho={rob_replay:.3f} m")
for kk, v in sep.items(): ax[1].plot(t, v, lw=0.8, label=kk)
ax[1].axhline(float(D["phi"].split(">= ")[1].split(")")[0]), color="r", ls="--", label="d_min")
ax[1].set_ylim(0, 30); ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("distance [m]"); ax[1].legend(fontsize=7, ncol=2)
ax[1].set_title("pairwise separation in the counterexample")
plt.tight_layout(); plt.savefig(f"{F}/counterexample_replay.png", dpi=110)
