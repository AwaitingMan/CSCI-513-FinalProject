"""Plots from the results CSV (+ the traces it points to). Each PNG gets a provenance sidecar <png>.json holding the
sha256 of the results CSV it was drawn from; the stats check uses it to reject stale figures.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from swarm.experiments.numbers import read_csv  # noqa: E402
from swarm.formal import trace_io  # noqa: E402
from swarm.formal.specs import COVERAGE_GOAL, FAULT_DEADLINE_FACTOR  # noqa: E402

LEVEL_COLORS = {"none": "#2da44e", "low": "#bf8700", "high": "#cf222e"}
SIZES = ("small", "medium", "large")
RHO_SPECS = (("separation", "m"), ("nfz", "m"), ("coverage_tmax", "fraction"), ("coverage_fault", "fraction"),
             ("reassign", "s"), ("detection", "s"), ("comms_recovery", "s"), ("no_false_failure", "bool"))


def sidecar(png: Path, csv_path: Path, extra: dict | None = None) -> Path:
    doc = {"figure": str(png), "source_csv": str(csv_path), "csv_sha256": trace_io.sha256_file(csv_path),
           "generator": "swarm.experiments.plots", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    doc.update(extra or {})
    p = Path(str(png) + ".json")
    p.write_text(json.dumps(doc, indent=1))
    return p


def _f(x):
    try:
        v = float(x)
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def coverage_curves(rows: list[dict], runs_root: Path, out: Path, csv_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, size in zip(axes, SIZES):
        rs = [r for r in rows if r["map_size"] == size]
        tmax = next((_f(r["t_max_s"]) for r in rs if _f(r["t_max_s"])), None)
        seen = set()
        for r in rs:
            tp = Path(r["robustness_json"]).with_name("trace.csv")
            if not tp.exists():
                tp = runs_root / r["run_id"] / "trace.csv"
            if not tp.exists():
                continue
            tr = trace_io.read_trace(tp)
            lvl = r["failure_level"]
            ax.plot(tr["t"], tr["cov"], color=LEVEL_COLORS.get(lvl, "k"), lw=1.0, alpha=0.8,
                    label=None if lvl in seen else f"failure level {lvl}")
            seen.add(lvl)
        ax.axhline(COVERAGE_GOAL, color="k", lw=0.8, ls=":")
        if tmax:
            ax.axvline(tmax, color="k", lw=0.8, ls="--", label=f"T_max = {tmax:g} s")
            ax.axvline(FAULT_DEADLINE_FACTOR * tmax, color="grey", lw=0.8, ls="--",
                       label=f"{FAULT_DEADLINE_FACTOR:g} x T_max")
        ax.set_title(f"{size} map ({len(rs)} runs)")
        ax.set_xlabel("simulation time [s]")
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("reachable coverage")
    fig.suptitle("Coverage over time per run (simulation)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    sidecar(out, csv_path)
    return out


def robustness_distributions(rows: list[dict], out: Path, csv_path: Path) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    levels = ("none", "low", "high")
    for ax, (sid, unit) in zip(axes.ravel(), RHO_SPECS):
        for i, lvl in enumerate(levels):
            rs = [r for r in rows if r["failure_level"] == lvl and _f(r[f"rho_{sid}"]) is not None]
            if not rs:
                continue
            y = np.array([_f(r[f"rho_{sid}"]) for r in rs])
            vac = np.array([r[f"status_{sid}"].startswith("vacuous") for r in rs])
            na = np.array(["(n/a)" in r[f"status_{sid}"] for r in rs])
            x = i + np.linspace(-0.15, 0.15, len(y)) if len(y) > 1 else np.array([float(i)])
            c = LEVEL_COLORS[lvl]
            ax.scatter(x[~vac & ~na], y[~vac & ~na], color=c, s=18)
            ax.scatter(x[vac & ~na], y[vac & ~na], facecolors="none", edgecolors=c, s=18)
            ax.scatter(x[na], y[na], color="lightgrey", s=12, marker="x")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(3), levels)
        ax.set_title(f"{sid} [{unit}]", fontsize=10)
    fig.suptitle("Robustness per run by failure level (filled = checked, hollow = vacuous, x = not applicable; "
                 "simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    sidecar(out, csv_path)
    return out


def make_all(results_csv: str | Path, runs_root: str | Path, out_dir: str | Path) -> list[Path]:
    results_csv, out_dir = Path(results_csv), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(results_csv)
    return [coverage_curves(rows, Path(runs_root), out_dir / "coverage_curves.png", results_csv),
            robustness_distributions(rows, out_dir / "robustness_distributions.png", results_csv)]
