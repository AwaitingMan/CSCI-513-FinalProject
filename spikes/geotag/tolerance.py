"""Tolerance table: altitude x sensor-grade scenario -> median / p95 geotag error for
1 observation, N=7 frames of one pass (shared GPS bias + half of yaw error shared),
and N=3 independent observations (3 different scouts). Plus non-flat terrain: flat-ground vs DEM ray cast."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from geotag_core import Intrinsics, pixel_to_ground, R_BODY_CAM_NADIR

I = Intrinsics()
D = np.radians
CEP2SIG = 1 / 1.1774          # circular normal: CEP = 1.1774 sigma
SCEN = {
    # name: (gps sigma/axis m, alt sigma m, roll/pitch sigma deg, yaw sigma deg, pixel sigma px)
    "RTK + gimbal-IMU 0.3deg":     (0.025 * CEP2SIG, 0.05, 0.3, 0.3, 3.0),
    "RTK + AHRS 1/2deg":           (0.025 * CEP2SIG, 0.05, 1.0, 2.0, 3.0),
    "SIM nominal (PX4-SITL GPS)":  (1.0, 0.5, 1.0, 2.0, 3.0),
    "Consumer GNSS + AHRS 1/2deg": (2.5 * CEP2SIG, 0.5, 1.0, 2.0, 3.0),
    "Consumer GNSS + low-cost 2/5deg": (2.5 * CEP2SIG, 1.0, 2.0, 5.0, 6.0),
}
ALTS = [20, 30, 40, 60, 80]
TIMING = 0.020 * 5.0          # 20 ms sigma at 5 m/s -> 0.1 m along-track (assumption)


def observe(rng, n, h, sc, gps_err=None, yaw_bias=None):
    """n detections of victims at random image positions. Returns estimate - truth (n,2)."""
    sg, sz, srp, syaw, spx = sc
    uv = np.c_[rng.uniform(0, I.width, n), rng.uniform(0, I.height, n)]
    yaw = rng.uniform(-np.pi, np.pi, n)
    roll, pitch = D(rng.normal(0, 3, n)), D(rng.normal(0, 3, n))
    C = np.c_[np.zeros(n), np.zeros(n), np.full(n, float(h))]
    truth = pixel_to_ground(uv, C, roll, pitch, yaw, I)
    if gps_err is None:
        gps_err = rng.normal(0, sg, (n, 2))
    if yaw_bias is None:
        yaw_bias = rng.normal(0, D(syaw) / np.sqrt(2), n)
    t = rng.normal(0, TIMING, n)
    Ce = C + np.c_[gps_err + np.c_[t * np.cos(yaw), t * np.sin(yaw)], rng.normal(0, sz, n)]
    est = pixel_to_ground(uv + rng.normal(0, spx, (n, 2)), Ce, roll + rng.normal(0, D(srp), n),
                          pitch + rng.normal(0, D(srp), n), yaw + yaw_bias + rng.normal(0, D(syaw) / np.sqrt(2), n), I)
    return est - truth


def table(M=6000, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for name, sc in SCEN.items():
        out[name] = {}
        for h in ALTS:
            e1 = np.linalg.norm(observe(rng, M, h, sc), axis=1)
            # N=7 frames of one pass: GPS error and yaw bias identical across the 7 frames
            g = np.repeat(rng.normal(0, sc[0], (M, 2)), 7, axis=0)
            yb = np.repeat(rng.normal(0, D(sc[3]) / np.sqrt(2), M), 7)
            e7 = np.linalg.norm(observe(rng, 7 * M, h, sc, g, yb).reshape(M, 7, 2).mean(axis=1), axis=1)
            # N=3 independent observations (3 scouts, independent receivers / IMUs)
            e3 = np.linalg.norm(observe(rng, 3 * M, h, sc).reshape(M, 3, 2).mean(axis=1), axis=1)
            # N=3 scouts x 7 frames each
            g = np.repeat(rng.normal(0, sc[0], (3 * M, 2)), 7, axis=0)
            yb = np.repeat(rng.normal(0, D(sc[3]) / np.sqrt(2), 3 * M), 7)
            e21 = np.linalg.norm(observe(rng, 21 * M, h, sc, g, yb).reshape(M, 21, 2).mean(axis=1), axis=1)
            out[name][h] = {k: (round(float(np.median(v)), 2), round(float(np.percentile(v, 95)), 2))
                            for k, v in (("N1", e1), ("N7_one_pass", e7), ("N3_indep", e3), ("N3x7", e21))}
    return out


# ---------------- terrain ----------------
def terrain(x, y, A, lam=60.0):
    return A * np.sin(2 * np.pi * x / lam) * np.cos(2 * np.pi * y / lam)


def ray_cast_dem(uv, C, roll, pitch, yaw, dem, step=0.5, s_max=400.0):
    """First intersection of each pixel ray with a height field dem(x,y): coarse march + bisection."""
    n = len(uv)
    d_c = (np.linalg.inv(I.K) @ np.c_[uv, np.ones(n)].T).T
    R = Rot.from_euler("ZYX", np.c_[yaw, pitch, roll]).as_matrix() @ R_BODY_CAM_NADIR
    d = np.einsum("nij,nj->ni", R, d_c)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    f = lambda s: C[:, 2] + s * d[:, 2] - dem(C[:, 0] + s * d[:, 0], C[:, 1] + s * d[:, 1])
    lo = np.zeros(n); hi = np.full(n, np.nan); s = 0.0
    while s < s_max and np.isnan(hi).any():
        s += step
        crossed = np.isnan(hi) & (f(np.full(n, s)) < 0)
        hi[crossed] = s
        lo[np.isnan(hi)] = s
    for _ in range(40):
        mid = (lo + hi) / 2
        neg = f(mid) < 0
        hi = np.where(neg, mid, hi); lo = np.where(neg, lo, mid)
    s = (lo + hi) / 2
    return np.c_[C[:, 0] + s * d[:, 0], C[:, 1] + s * d[:, 1]]


def terrain_study(M=6000, seed=2, h=40.0, sc=SCEN["SIM nominal (PX4-SITL GPS)"]):
    rng = np.random.default_rng(seed)
    sg, sz, srp, syaw, spx = sc
    res = {}
    for A in (0.0, 1.0, 2.5, 5.0, 10.0):
        dem = lambda x, y: terrain(x, y, A)
        # truth: drone at altitude h above datum z=0 (altitude AGL of take-off point), victim on terrain
        uv = np.c_[rng.uniform(0, I.width, M), rng.uniform(0, I.height, M)]
        yaw = rng.uniform(-np.pi, np.pi, M); roll, pitch = D(rng.normal(0, 3, M)), D(rng.normal(0, 3, M))
        C = np.c_[rng.uniform(0, 60, M), rng.uniform(0, 60, M), np.full(M, h)]
        truth = ray_cast_dem(uv, C, roll, pitch, yaw, dem)
        Ce = C + np.c_[rng.normal(0, sg, (M, 2)), rng.normal(0, sz, M)]
        uvn = uv + rng.normal(0, spx, (M, 2))
        rn, pn, yn = roll + rng.normal(0, D(srp), M), pitch + rng.normal(0, D(srp), M), yaw + rng.normal(0, D(syaw), M)
        flat = pixel_to_ground(uvn, Ce, rn, pn, yn, I, ground_z=0.0)
        demx = ray_cast_dem(uvn, Ce, rn, pn, yn, dem)
        bias = rng.normal(0, 1.0, M)                                              # per-sample DEM error, sigma 1 m
        dem_err = lambda x, y: terrain(x, y, A) + bias
        demb = ray_cast_dem(uvn, Ce, rn, pn, yn, dem_err)
        # noise-free flat-ground error alone (pure terrain effect)
        flat0 = pixel_to_ground(uv, C, roll, pitch, yaw, I, ground_z=0.0)
        res[A] = {k: (round(float(np.median(v)), 2), round(float(np.percentile(v, 95)), 2)) for k, v in (
            ("flat_ground_noise_free", np.linalg.norm(flat0 - truth, axis=1)),
            ("flat_ground_with_noise", np.linalg.norm(flat - truth, axis=1)),
            ("dem_raycast_exact_dem", np.linalg.norm(demx - truth, axis=1)),
            ("dem_raycast_dem_bias_1m", np.linalg.norm(demb - truth, axis=1)))}
    return res


if __name__ == "__main__":
    tab = table()
    ter = terrain_study()
    json.dump({"table": {k: {str(h): v for h, v in d.items()} for k, d in tab.items()},
               "terrain_40m_nominal": {str(a): v for a, v in ter.items()}}, open("tolerance_results.json", "w"), indent=1)
    # markdown table
    lines = ["| Altitude | " + " | ".join(SCEN) + " |", "|---" * (len(SCEN) + 1) + "|"]
    for h in ALTS:
        cells = []
        for name in SCEN:
            c = tab[name][h]
            mark = lambda m: "**" if m <= 3.0 else ""
            cells.append("<br>".join(f"{lab}: {mark(c[k][0])}{c[k][0]:.2f}{mark(c[k][0])} / {c[k][1]:.2f}"
                                     for lab, k in (("1", "N1"), ("7p", "N7_one_pass"), ("3s", "N3_indep"), ("3x7", "N3x7"))))
        lines.append(f"| {h} m | " + " | ".join(cells) + " |")
    open("tolerance_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({str(a): v for a, v in ter.items()}, indent=1))
    # plot
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, name in enumerate(SCEN):
        axs[0].plot(ALTS, [tab[name][h]["N1"][0] for h in ALTS], "-o", color=f"C{i}", label=f"{name} (N=1)")
        axs[0].plot(ALTS, [tab[name][h]["N3x7"][0] for h in ALTS], ":", marker=".", color=f"C{i}")
    axs[0].axhline(3, color="k", lw=1, ls="--"); axs[0].set_yscale("log")
    axs[0].set_xlabel("altitude AGL (m)"); axs[0].set_ylabel("median geotag error (m), log")
    axs[0].set_title("solid: single observation; dotted: 3 scouts x 7 frames fused"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3, which="both")
    As = list(ter)
    for k, c in (("flat_ground_noise_free", "C3"), ("flat_ground_with_noise", "C1"), ("dem_raycast_exact_dem", "C0"), ("dem_raycast_dem_bias_1m", "C2")):
        axs[1].plot(As, [ter[a][k][0] for a in As], "-o", color=c, label=f"{k} median")
        axs[1].plot(As, [ter[a][k][1] for a in As], "--", color=c, alpha=.6)
    axs[1].axhline(3, color="k", lw=1, ls="--")
    axs[1].set_xlabel("terrain relief amplitude A (m), wavelength 60 m"); axs[1].set_ylabel("geotag error (m); dashed = p95")
    axs[1].set_title("non-flat terrain at 40 m, SIM nominal noise"); axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig("tolerance_and_terrain.png", dpi=130)
