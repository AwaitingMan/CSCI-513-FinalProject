"""Sweep: map size x seed x n_scouts x kill time x reassignment strategy.

Reports time-to-95%-coverage (t95) for no-fault and one-scout-killed runs and the ratio
fault_t95 / nominal_t95, which is what T-FAULT-2 (>=95% within 1.5 x T_max) depends on.
"""
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cov  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"
SIZES = {"small": 30, "medium": 50, "large": 80}
SEEDS = range(100, 110)
DETECT = 3          # steps between crash and coordinator detection (heartbeat timeout)
KILLS_PER = 3


def t95(curve):
    idx = np.nonzero(curve >= 0.95)[0]
    return int(idx[0]) + 1 if len(idx) else None


def job(args):
    size_name, seed, k = args
    n = SIZES[size_name]
    rng = np.random.default_rng(seed)
    world = cov.make_world(n, seed)
    t0 = time.perf_counter()
    pads, seeds, L, paths, info = cov.plan_initial(world, k, rng)
    plan_s = time.perf_counter() - t0
    nom = cov.simulate(world, paths)
    nt95 = t95(nom["curve"])
    rows = [dict(size=size_name, seed=seed, k=k, strategy="none", kill_agent=-1, kill_t=-1,
                 t95=nt95, makespan=nom["makespan"], nominal_t95=nt95, ratio=1.0,
                 final_cov=nom["final_cov"], plan_s=round(plan_s, 3), replan_s=0, imbalance=info["imbalance"],
                 nfz_viol=int(sum(not world.reach[c] for tr in nom["trail"] for c in tr)))]
    krng = np.random.default_rng(seed + 1000 * k)
    for _ in range(KILLS_PER):
        agent = int(krng.integers(k))
        kt = int(krng.integers(0, nt95))
        for strat in ("global", "orphan"):
            t0 = time.perf_counter()
            r = cov.simulate(world, paths, kill=(agent, kt), detect_delay=DETECT, strategy=strat)
            rs = time.perf_counter() - t0
            ft = t95(r["curve"])
            rows.append(dict(size=size_name, seed=seed, k=k, strategy=strat, kill_agent=agent, kill_t=kt,
                             t95=ft, makespan=r["makespan"], nominal_t95=nt95,
                             ratio=round(ft / nt95, 4) if ft else None, final_cov=r["final_cov"],
                             plan_s=round(plan_s, 3), replan_s=round(rs, 3), imbalance=r["replan"].get("imbalance"),
                             nfz_viol=int(sum(not world.reach[c] for tr in r["trail"] for c in tr))))
    return rows


def main():
    jobs = [(s, sd, k) for s in SIZES for sd in SEEDS for k in (2, 3)]
    t0 = time.perf_counter()
    with Pool(4) as p:
        allrows = [r for rows in p.map(job, jobs) for r in rows]
    wall = time.perf_counter() - t0
    with open(OUT / "coverage_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        w.writeheader(); w.writerows(allrows)
    summ = {"wall_s": round(wall, 1), "runs": len(allrows), "detect_delay_steps": DETECT}
    for k in (2, 3):
        for strat in ("global", "orphan"):
            rr = [r for r in allrows if r["k"] == k and r["strategy"] == strat]
            ratios = np.array([r["ratio"] for r in rr], float)
            summ[f"k{k}_{strat}"] = {
                "n": len(rr), "ratio_mean": round(float(ratios.mean()), 3),
                "ratio_p90": round(float(np.percentile(ratios, 90)), 3),
                "ratio_max": round(float(ratios.max()), 3),
                "frac_ratio<=1.5": round(float((ratios <= 1.5).mean()), 3),
                "min_final_cov": min(r["final_cov"] for r in rr),
                "max_replan_wall_s": max(r["replan_s"] for r in rr),
            }
            for size in SIZES:
                rs = np.array([r["ratio"] for r in rr if r["size"] == size], float)
                summ[f"k{k}_{strat}"][f"{size}_ratio_max"] = round(float(rs.max()), 3)
        nom = [r for r in allrows if r["k"] == k and r["strategy"] == "none"]
        summ[f"k{k}_nominal_t95_by_size"] = {s: [r["t95"] for r in nom if r["size"] == s] for s in SIZES}
        summ[f"k{k}_max_imbalance"] = max(r["imbalance"] for r in nom)
    summ["total_nfz_violations"] = sum(r["nfz_viol"] for r in allrows)
    summ["max_plan_wall_s_by_size"] = {s: max(r["plan_s"] for r in allrows if r["size"] == s) for s in SIZES}
    (OUT / "coverage_sweep_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
