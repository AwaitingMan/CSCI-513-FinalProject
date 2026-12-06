"""Plots for the synthetic traces + a negative test of the reassignment specs (late reassignment)."""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1])
from monitor_rtamt import load, rtamt_eval, SPEC_REASSIGN_EVT, SPEC_REASSIGN_AGE, PAIRS, DRONES

F = sys.argv[1]
fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for ax, sc in zip(axs[:2], ["nominal_nearmiss", "nominal_violation"]):
    s = load(f"{F}/traces/trace_{sc}.csv")
    meta = json.load(open(f"{F}/traces/trace_{sc}.meta.json"))
    for d, c in zip(DRONES, ["C0", "C1", "C2", "k"]):
        ax.plot(s[f"x_{d}"], s[f"y_{d}"], c, lw=0.6, label=d)
    for poly in meta["nfz"]:
        p = np.array(poly + [poly[0]]); ax.fill(p[:, 0], p[:, 1], color="red", alpha=0.4)
    k = np.argmin(s["sep_12"])
    ax.plot([s["x_s1"][k], s["x_s2"][k]], [s["y_s1"][k], s["y_s2"][k]], "m*", ms=12, label=f"min sep_12={s['sep_12'][k]:.2f} m")
    ax.set_title(f"{sc}: XY paths (red = NFZ)"); ax.set_aspect("equal"); ax.legend(fontsize=7, loc="upper right")
s = load(f"{F}/traces/trace_nominal_violation.csv")
for i, j in PAIRS:
    axs[2].plot(s["t"], s[f"sep_{i}{j}"], lw=0.7, label=f"sep_{i}{j}")
axs[2].axhline(2.0, color="r", ls="--", label="d_min=2 m"); axs[2].set_ylim(0, 40); axs[2].set_xlim(130, 170)
axs[2].set_xlabel("t [s]"); axs[2].set_ylabel("pairwise distance [m]"); axs[2].legend(fontsize=7, ncol=2)
axs[2].set_title("nominal_violation: pairwise separation around the near-miss")
plt.tight_layout(); plt.savefig(f"{F}/synthetic_traces.png", dpi=110)

# negative test: reassignment happens 14 s after detection instead of 5 s
s = load(f"{F}/traces/trace_fault.csv")
det = s["since_det"]
s["orphans"] = np.where((det >= 0) & (det < 14.0), 3.0, 0.0)
s["orphan_age"] = np.where(s["orphans"] > 0, det, 0.0)
for name, f in [("event form", SPEC_REASSIGN_EVT), ("age form", SPEC_REASSIGN_AGE)]:
    print(f"late reassignment (14 s) {name:10s}: rho = {rtamt_eval(f, s)[0]:.4f}")
