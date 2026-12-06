"""Monte-Carlo single-detection geotag error vs altitude / attitude noise / GPS noise."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geotag_core import Intrinsics, pixel_to_ground, geotag_covariance

I = Intrinsics()
D = np.radians
from noise_profiles import PROFILES


def simulate(h, prof, n=20000, seed=0, only=None):
    """Single detections uniformly over the image. `only` = name of the one noise source to keep."""
    rng = np.random.default_rng(seed)
    P = dict(prof)
    if only is not None:
        keep = {"gps": ["sigma_xy"], "alt": ["sigma_z"], "rollpitch": ["sigma_rp"], "yaw": ["sigma_yaw"],
                "pixel": ["sigma_px"], "timing": ["sigma_t"]}[only]
        for k in ("sigma_xy", "sigma_z", "sigma_rp", "sigma_yaw", "sigma_px", "sigma_t"):
            if k not in keep:
                P[k] = 0.0
    uv = np.c_[rng.uniform(0, I.width, n), rng.uniform(0, I.height, n)]
    yaw = rng.uniform(-np.pi, np.pi, n)
    roll, pitch = D(rng.normal(0, 3, n)), D(rng.normal(0, 3, n))       # true flight wobble (known exactly in truth)
    C = np.c_[np.zeros(n), np.zeros(n), np.full(n, float(h))]
    truth = pixel_to_ground(uv, C, roll, pitch, yaw, I)
    # estimated pose = truth + noise; timing error = along-track position offset
    t_off = rng.normal(0, P["sigma_t"], n) * P["speed"]
    Ce = C + np.c_[rng.normal(0, P["sigma_xy"], n) + t_off * np.cos(yaw),
                   rng.normal(0, P["sigma_xy"], n) + t_off * np.sin(yaw),
                   rng.normal(0, P["sigma_z"], n)]
    est = pixel_to_ground(uv + rng.normal(0, P["sigma_px"], (n, 2)), Ce,
                          roll + rng.normal(0, P["sigma_rp"], n), pitch + rng.normal(0, P["sigma_rp"], n),
                          yaw + rng.normal(0, P["sigma_yaw"], n), I)
    err = np.linalg.norm(est - truth, axis=1)
    return err, uv, C, roll, pitch, yaw, est, truth


results = {}
alts = np.arange(20, 85, 5)
fig, ax = plt.subplots(figsize=(7, 4.5))
for name, prof in PROFILES.items():
    med, p90 = [], []
    for h in alts:
        e, *_ = simulate(h, prof)
        med.append(np.median(e)); p90.append(np.percentile(e, 90))
    results[name] = {"alt_m": alts.tolist(), "median_m": np.round(med, 3).tolist(), "p90_m": np.round(p90, 3).tolist()}
    c = {"nominal": "C0", "consumer_ahrs": "C1", "pessimistic": "C3"}[name]
    ax.plot(alts, med, "-o", color=c, label=f"{name}: median")
    ax.plot(alts, p90, "--", color=c, label=f"{name}: 90th pct")
ax.axhline(3.0, color="k", lw=1, ls=":", label="T-PER-3 bound (median 3.0 m)")
ax.set_xlabel("altitude above ground (m)"); ax.set_ylabel("single-detection geotag error (m)")
ax.set_title("Monte Carlo geotag error vs altitude (20k detections / point)")
ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig("mc_error_vs_altitude.png", dpi=130)

# --- error budget (one source at a time) at 40 m and 80 m
budget = {}
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
srcs = ["gps", "alt", "rollpitch", "yaw", "pixel", "timing"]
for ax, name in zip(axs, PROFILES):
    budget[name] = {}
    for j, h in enumerate((40, 80)):
        vals = [np.median(simulate(h, PROFILES[name], only=s)[0]) for s in srcs] + [np.median(simulate(h, PROFILES[name])[0])]
        budget[name][f"{h}m"] = dict(zip(srcs + ["all"], np.round(vals, 3).tolist()))
        ax.bar(np.arange(7) + (j - 0.5) * 0.38, vals, width=0.38, label=f"{h} m")
    ax.set_xticks(range(7)); ax.set_xticklabels(srcs + ["ALL"], rotation=30)
    ax.set_title(f"{name}: median error, one source at a time"); ax.grid(alpha=.3, axis="y"); ax.legend()
axs[0].set_ylabel("median geotag error (m)")
fig.tight_layout(); fig.savefig("mc_error_budget.png", dpi=130)
results["budget"] = budget

# --- sweep attitude noise (yaw sigma = 2 x roll/pitch sigma) and GPS sigma at 40 m
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
att = np.arange(0, 3.25, 0.25)
results["att_sweep"] = {}
for gps in (0.0, 1.0, 2.12):
    for h, ls in ((40, "-"), (80, "--")):
        med = []
        for a in att:
            prof = dict(PROFILES["nominal"], sigma_xy=gps, sigma_rp=D(a), sigma_yaw=D(2 * a))
            med.append(np.median(simulate(h, prof, n=10000)[0]))
        results["att_sweep"][f"gps{gps}_h{h}"] = np.round(med, 3).tolist()
        axs[0].plot(att, med, ls, marker=".", label=f"GPS sigma {gps} m, {h} m")
axs[0].axhline(3, color="k", ls=":"); axs[0].set_xlabel("roll/pitch sigma (deg); yaw sigma = 2x")
axs[0].set_ylabel("median error (m)"); axs[0].set_title("vs attitude noise"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
results["att_sweep"]["att_deg"] = att.tolist()
g = np.arange(0, 3.25, 0.25)
results["gps_sweep"] = {"gps_sigma": g.tolist()}
for h, c in ((20, "C0"), (40, "C1"), (60, "C2"), (80, "C3")):
    med = [np.median(simulate(h, dict(PROFILES["nominal"], sigma_xy=s), n=10000)[0]) for s in g]
    results["gps_sweep"][f"h{h}"] = np.round(med, 3).tolist()
    axs[1].plot(g, med, "-o", ms=3, color=c, label=f"{h} m")
axs[1].axhline(3, color="k", ls=":"); axs[1].set_xlabel("GPS horizontal sigma per axis (m)")
axs[1].set_title("vs GPS noise (other sources nominal)"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("mc_error_sweeps.png", dpi=130)

# --- covariance consistency: Jacobian-predicted 2x2 cov vs empirical (NEES should average ~2)
nees = {}
for name, prof in PROFILES.items():
    for h in (40, 80):
        e, uv, C, r, p, y, est, truth = simulate(h, dict(prof, sigma_t=0.0), n=3000, seed=7)
        vals = []
        for i in range(len(e)):
            S = geotag_covariance(uv[i], C[i], r[i], p[i], y[i], I, prof)
            d = est[i] - truth[i]
            vals.append(d @ np.linalg.solve(S, d))
        vals = np.array(vals)
        nees[f"{name}_{h}m"] = {"mean_NEES": round(float(vals.mean()), 3),
                                "frac_inside_chi2_99(9.21)": round(float((vals < 9.21).mean()), 4)}
results["covariance_consistency"] = nees
json.dump(results, open("mc_results.json", "w"), indent=1)
print(json.dumps(results, indent=1))
