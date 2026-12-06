"""Figure 6: falsification on the real simulator, best robustness so far vs number of simulations, TPE vs random.

Inputs: results/falsification.csv (swarm.formal.falsify_report, one row per spec x method) and the per-evaluation
logs <runs>/<spec>/<method>_r<k>/evals.jsonl of finished campaigns (those with campaign.json). SIMULATION.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from swarm.figures.common import (CSV_DIR, C, METHOD_COLORS, ROOT, SLIDE, Skip, data_sidecar, footer, read_csv, rel,
                                  save, style, write_csv)

GEN = "swarm.figures.falsification"
RESULTS_CSV = ROOT / "results/falsification.csv"
RUNS = ROOT / "runs/falsify_real"
METHOD_NAMES = {"tpe": "TPE (Optuna)", "random": "uniform random"}


def campaigns(runs: Path, spec: str, method: str) -> list[Path]:
    return sorted(d for d in (runs / spec).glob(f"{method}_r*") if (d / "campaign.json").exists()
                  and (d / "evals.jsonl").exists())


def best_so_far(evals: Path, spec: str) -> np.ndarray:
    recs = sorted((json.loads(line) for line in evals.open() if line.strip()), key=lambda r: r["i"])
    rho = np.array([float(r["robustness"][spec]) for r in recs])
    return np.minimum.accumulate(rho)


def falsification_csv(csv_path: Path, results_csv: Path = RESULTS_CSV, runs: Path = RUNS) -> tuple[Path, list[Path]]:
    if not Path(results_csv).exists():
        raise Skip(f"falsification figure: {results_csv} missing (falsification agent / `swarm.formal.falsify_report`)")
    table = read_csv(Path(results_csv))
    rows, inputs = [], [Path(results_csv)]
    for t in table:
        spec, method = t["spec"], t["method"]
        rows.append(("summary", spec, method, None, None, None,
                     f"n_falsified={t.get('n_falsified')};n_campaigns={t.get('n_campaigns')};budget={t.get('budget')};"
                     f"units={t.get('units', '')};min_best_robustness={t.get('min_best_robustness')}"))
        for k, d in enumerate(campaigns(Path(runs), spec, method)):
            inputs.append(d / "evals.jsonl")
            b = best_so_far(d / "evals.jsonl", spec)
            rows += [("curve", spec, method, d.name, i + 1, float(v), "") for i, v in enumerate(b)]
    if not any(r[0] == "curve" for r in rows):
        raise Skip(f"falsification figure: no finished campaign logs under {runs}/<spec>/<method>_r*/")
    rows.insert(0, ("meta", None, None, None, None, None, f"runs={rel(runs)}"))
    return write_csv(csv_path, ["kind", "spec", "method", "campaign", "n_sims", "best_rho", "note"], rows), inputs


def falsification_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    meta = next((r["note"] for r in rows if r["kind"] == "meta"), "")
    summ = {(r["spec"], r["method"]): dict(kv.split("=", 1) for kv in r["note"].split(";")) for r in rows
            if r["kind"] == "summary"}
    curves = [r for r in rows if r["kind"] == "curve"]
    specs = list(dict.fromkeys(r["spec"] for r in curves))
    ncol = len(specs) if len(specs) <= 3 else (3 if len(specs) <= 6 else 4)
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=SLIDE, squeeze=False)
    # wspace leaves room for a two-line y label plus tick labels between panels (one-line labels ran into the
    # neighbouring panel)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.14 if nrow == 1 else 0.13, wspace=0.55,
                        hspace=0.55)
    fig.suptitle("Falsification on the simulator: lowest robustness found so far", y=0.975)
    fig.text(0.5, 0.895, "Below the dashed line = counterexample found (spec violated). Line = median over campaigns, "
             "band = min to max.", ha="center", fontsize=15, color="#333333")
    handles = {}
    for n, (ax, spec) in enumerate(zip(axes.ravel(), specs)):
        units, txt = "", []
        for m in ("tpe", "random"):
            cs = {}
            for r in curves:
                if r["spec"] == spec and r["method"] == m:
                    cs.setdefault(r["campaign"], []).append((int(r["n_sims"]), float(r["best_rho"])))
            if not cs:
                continue
            L = min(len(v) for v in cs.values())
            M = np.array([[y for _, y in sorted(v)[:L]] for v in cs.values()])
            x = np.arange(1, L + 1)
            s = summ.get((spec, m), {})
            units = s.get("units", units)
            col = METHOD_COLORS.get(m, C["grey"])
            handles[m], = ax.plot(x, np.median(M, 0), color=col, lw=2.8, label=METHOD_NAMES.get(m, m))
            ax.fill_between(x, M.min(0), M.max(0), color=col, alpha=0.18, lw=0)
            txt.append((f"{ {'tpe': 'TPE', 'random': 'random'}.get(m, m)} {s.get('n_falsified', '?')}/"
                        f"{s.get('n_campaigns', len(cs))}", col))
        ax.axhline(0, color=C["red"], ls="--", lw=2.0)
        # headroom: data keep the lower ~2/3 of the panel so the falsified counts (top right) never sit on a curve
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, lo + (hi - lo) / 0.66)
        for k, (tt, col) in enumerate(txt):
            ax.text(0.98, 0.95 - 0.13 * k, tt + (" falsified" if k == 0 else ""), transform=ax.transAxes,
                    ha="right", va="top", fontsize=13, color=col, weight="bold")
        ax.set_title(spec.replace("_", " "), loc="left", fontsize=17)
        if n >= len(specs) - ncol:
            ax.set_xlabel("simulations run")
        ax.set_ylabel(f"best \u03c1\n[{units}]" if units else "best \u03c1", fontsize=14)
    for ax in axes.ravel()[len(specs):]:
        ax.axis("off")
    fig.legend(handles=list(handles.values()), loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=2,
               frameon=False, fontsize=15)
    footer(fig, f"SIMULATION. results/falsification.csv + per-evaluation logs ({meta}); finished campaigns only.")
    return save(fig, png)


def falsification(out_dir: Path, results_csv: Path = RESULTS_CSV, runs: Path = RUNS) -> list[Path]:
    csv_path, inputs = falsification_csv(out_dir / CSV_DIR / "06_falsification.csv", Path(results_csv), Path(runs))
    png = falsification_plot(csv_path, out_dir / "06_falsification.png")
    data_sidecar(png, csv_path, GEN, inputs)
    return [png]

