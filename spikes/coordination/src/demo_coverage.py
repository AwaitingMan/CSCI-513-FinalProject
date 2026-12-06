"""Single-scenario demo: partition + boustrophedon for 3 scouts, kill one, reassign, save PNGs."""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cov  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

N, SEED, K = 50, 7, 3
KILL_AGENT, KILL_FRAC, DETECT = 1, 0.35, 3   # kill scout 1 at 35% of nominal makespan; 3-step detection


def draw_base(ax, world, L=None, title=""):
    g = world.grid
    bg = np.ones((*g.shape, 3))
    bg[g == cov.OBST] = (0.15, 0.15, 0.15)
    bg[g == cov.NFZ] = (0.95, 0.75, 0.75)
    bg[(g == cov.FREE) & ~world.reach] = (0.6, 0.6, 0.6)
    ax.imshow(bg, origin="upper")
    if L is not None:
        for a in range(L.max() + 1):
            m = np.ma.masked_where(L != a, np.ones_like(L))
            ax.imshow(m, cmap=ListedColormap([COLORS[a % 4]]), alpha=0.35, origin="upper")
    for p in world.nfz_polys:
        x, y = p.exterior.xy
        ax.plot(np.array(x) - 0.5, np.array(y) - 0.5, color="red", lw=1.2)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def draw_paths(ax, paths, ids, lw=0.9, ls="-"):
    for a, p in zip(ids, paths):
        arr = np.array(p)
        ax.plot(arr[:, 1], arr[:, 0], color=COLORS[a % 4], lw=lw, ls=ls)
        ax.plot(arr[0, 1], arr[0, 0], "o", color=COLORS[a % 4], ms=4)


def main():
    rng = np.random.default_rng(SEED)
    world = cov.make_world(N, SEED)
    t0 = time.perf_counter()
    pads, seeds, L, paths, info = cov.plan_initial(world, K, rng)
    t_plan = time.perf_counter() - t0
    checks = [cov.check_path(world.reach, p) for p in paths]
    nominal = cov.simulate(world, paths)
    t_kill = int(KILL_FRAC * nominal["makespan"])
    res = {}
    for strat in ("global", "orphan"):
        t0 = time.perf_counter()
        r = cov.simulate(world, paths, kill=(KILL_AGENT, t_kill), detect_delay=DETECT, strategy=strat)
        r["wall_s"] = time.perf_counter() - t0
        res[strat] = r

    # figure 1: partition + paths before failure
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
    draw_base(ax[0], world, L, f"Balanced geodesic partition, {K} scouts ({N}x{N} grid)\n"
              f"loads={[int(x) for x in info['loads']]}  components/region={info['n_components']}")
    for a, s in enumerate(seeds):
        ax[0].plot(s[1], s[0], "k*", ms=9)
    draw_base(ax[1], world, L, f"Boustrophedon sweep paths (lengths {[len(p) - 1 for p in paths]})")
    draw_paths(ax[1], paths, range(K))
    fig.tight_layout(); fig.savefig(OUT / "coverage_before_failure.png", dpi=130); plt.close(fig)

    # figure 2: after failure (global replan)
    g = res["global"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
    surv = g["replan"]["survivors"]
    Lg = g["L_after"]
    Lplot = np.full_like(Lg, -1)
    for j, a in enumerate(surv):
        Lplot[Lg == j] = a
    draw_base(ax[0], world, None, f"Scout {KILL_AGENT} killed at t={t_kill}, detected t={t_kill + DETECT}\n"
              "remaining uncovered cells repartitioned among survivors")
    for a in range(K):
        m = np.ma.masked_where(Lplot != a, np.ones_like(Lplot))
        ax[0].imshow(m, cmap=ListedColormap([COLORS[a]]), alpha=0.45, origin="upper")
    for a in range(K):
        tr = np.array(g["trail"][a])
        ax[0].plot(tr[:, 1], tr[:, 0], color=COLORS[a], lw=0.6, alpha=0.5)
    dead_pos = g["trail"][KILL_AGENT][-1]
    ax[0].plot(dead_pos[1], dead_pos[0], "rx", ms=12, mew=3)
    draw_base(ax[1], world, None, "Flown trails after failure (global replan)")
    for a in range(K):
        tr = np.array(g["trail"][a])
        ax[1].plot(tr[:, 1], tr[:, 0], color=COLORS[a], lw=0.8)
    ax[1].plot(dead_pos[1], dead_pos[0], "rx", ms=12, mew=3)
    fig.tight_layout(); fig.savefig(OUT / "coverage_after_failure.png", dpi=130); plt.close(fig)

    # figure 3: coverage curves
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(nominal["curve"], label=f"no fault (makespan {nominal['makespan']})", color="black")
    for strat, ls in (("global", "-"), ("orphan", "--")):
        ax.plot(res[strat]["curve"], ls=ls, label=f"kill+{strat} replan (makespan {res[strat]['makespan']})")
    ax.axvline(t_kill, color="red", lw=0.8, ls=":")
    ax.axhline(0.95, color="grey", lw=0.6)
    ax.set_xlabel("steps (1 step = 1 cell move)"); ax.set_ylabel("fraction of reachable cells covered")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "coverage_curves.png", dpi=130); plt.close(fig)

    summary = {
        "grid": N, "seed": SEED, "scouts": K, "reachable_cells": int(world.reach.sum()),
        "obstacle_cells": int((world.grid == cov.OBST).sum()), "nfz_cells": int((world.grid == cov.NFZ).sum()),
        "initial_plan_wall_s": round(t_plan, 3), "partition": info,
        "path_checks_(adjacent,all_reachable)": checks,
        "nominal_makespan": nominal["makespan"], "nominal_final_cov": nominal["final_cov"],
        "t_kill": t_kill, "detect_delay": DETECT,
        **{f"{s}_makespan": res[s]["makespan"] for s in res},
        **{f"{s}_final_cov": res[s]["final_cov"] for s in res},
        **{f"{s}_ratio": round(res[s]["makespan"] / nominal["makespan"], 3) for s in res},
        **{f"{s}_replan_info": {k: v for k, v in res[s]["replan"].items()} for s in res},
        **{f"{s}_sim_wall_s": round(res[s]["wall_s"], 3) for s in res},
        "nfz_violations_in_trails": int(sum(not world.reach[c] for s in res for tr in res[s]["trail"] for c in tr)),
    }
    (OUT / "coverage_demo_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
