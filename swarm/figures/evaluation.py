"""Figure 8: evaluation matrix (results/matrix.csv from `make eval`). SIMULATION.

8a coverage over time per map size x failure level (median and min-max over seeds, from each run's trace.csv).
8b victim recall and precision per map size x failure level (mean bar + one dot per seed, from matrix.csv).
The split label of the rows is printed on the figure (held-out vs anything else).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from swarm.figures.common import (CSV_DIR, LEVEL_COLORS, ROOT, SLIDE, Skip, data_sidecar, fnum, footer, read_csv, rel, save,
                                  style, write_csv)
from swarm.formal import trace_io
from swarm.formal.specs import COVERAGE_GOAL, FAULT_DEADLINE_FACTOR

GEN = "swarm.figures.evaluation"
MATRIX = ROOT / "results/matrix.csv"
SIZES = ("small", "medium", "large")
LEVELS = ("none", "low", "high")


def _need(matrix: Path) -> list[dict]:
    if not Path(matrix).exists():
        raise Skip(f"evaluation figures: {matrix} missing (coordinator runs `make eval`, S6)")
    rows = read_csv(Path(matrix))
    if not rows:
        raise Skip(f"evaluation figures: {matrix} has no rows")
    return rows


def _trace_for(r: dict, runs_root: Path) -> Path | None:
    p = Path(r.get("robustness_json", "")).with_name("trace.csv")
    p = p if p.is_absolute() else ROOT / p
    if p.exists():
        return p
    q = runs_root / r["run_id"] / "trace.csv"
    return q if q.exists() else None


def coverage_csv(csv_path: Path, matrix: Path = MATRIX, runs_root: Path = ROOT / "runs/matrix",
                 dt: float = 2.0) -> tuple[Path, list[Path]]:
    rows = _need(matrix)
    inputs, out = [Path(matrix)], []
    splits = sorted({r.get("split", "") for r in rows})
    out.append(("meta", "", "", None, None, None, None, None, None, f"{rel(matrix)}, split=" + "|".join(splits)))
    for size in SIZES:
        for lvl in LEVELS:
            rs = [r for r in rows if r["map_size"] == size and r["failure_level"] == lvl]
            trs = []
            for r in rs:
                tp = _trace_for(r, runs_root)
                if tp is None:
                    continue
                inputs.append(tp)
                tr = trace_io.read_trace(tp)
                trs.append((tr["t"], tr["cov"]))
            if not trs:
                continue
            tmax = next((fnum(r["t_max_s"]) for r in rs if fnum(r.get("t_max_s"))), None)
            t_end = max(t[-1] for t, _ in trs)
            grid = np.arange(0.0, t_end + 1e-9, dt)
            # after a run ends its coverage is held at its final value
            Y = np.stack([np.interp(grid, t, c, right=c[-1]) for t, c in trs])
            for k, g in enumerate(grid):
                out.append(("curve", size, lvl, round(float(g), 3), float(np.median(Y[:, k])), float(Y[:, k].min()),
                            float(Y[:, k].max()), len(trs), tmax, ""))
    if not any(o[0] == "curve" for o in out):
        raise Skip("evaluation coverage figure: no run trace.csv found for the matrix rows")
    return write_csv(csv_path, ["kind", "map_size", "failure_level", "t_s", "cov_median", "cov_min", "cov_max",
                                "n_runs", "t_max_s", "note"], out), inputs


def coverage_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    split = next(r["note"] for r in rows if r["kind"] == "meta")
    cur = [r for r in rows if r["kind"] == "curve"]
    fig, axes = plt.subplots(1, 3, figsize=SLIDE, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.17, wspace=0.08)
    fig.suptitle("Coverage over time by map size and failure level", y=0.975)
    fig.text(0.5, 0.885, "Line = median over seeds, band = min to max. Dashed: T_max and the 1.5 x T_max fault "
             "deadline.", ha="center", fontsize=15, color="#333333")
    for ax, size in zip(axes, SIZES):
        tmax, n = None, 0
        for lvl in LEVELS:
            d = [r for r in cur if r["map_size"] == size and r["failure_level"] == lvl]
            if not d:
                continue
            t = np.array([float(r["t_s"]) for r in d])
            ax.plot(t, 100 * np.array([float(r["cov_median"]) for r in d]), color=LEVEL_COLORS[lvl], lw=2.8,
                    label=f"failures: {lvl}")
            ax.fill_between(t, 100 * np.array([float(r["cov_min"]) for r in d]),
                            100 * np.array([float(r["cov_max"]) for r in d]), color=LEVEL_COLORS[lvl], alpha=0.15, lw=0)
            tmax = fnum(d[0]["t_max_s"]) or tmax
            n = max(n, int(d[0]["n_runs"]))
        ax.axhline(100 * COVERAGE_GOAL, color="#444444", lw=1.2, ls=":")
        if tmax:
            ax.axvline(tmax, color="#444444", lw=1.6, ls="--")
            ax.axvline(FAULT_DEADLINE_FACTOR * tmax, color="#999999", lw=1.6, ls="--")
        ax.set_title(f"{size} map ({n} seeds)", loc="left", fontsize=18)
        ax.set_xlabel("mission time [s]")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("coverage of reachable cells [%]")
    axes[0].text(0.02, 100 * COVERAGE_GOAL - 1.5, f"{100 * COVERAGE_GOAL:g} % goal", transform=axes[0].get_yaxis_transform(),
                 va="top", fontsize=13, color="#444444")
    axes[-1].legend(loc="lower right")
    footer(fig, f"SIMULATION. {split}; coverage from each run's trace.csv, held at its "
                "final value after the run ends.")
    return save(fig, png)


def victims_csv(csv_path: Path, matrix: Path = MATRIX) -> Path:
    rows = _need(matrix)
    splits = sorted({r.get("split", "") for r in rows})
    out = [("meta", "", "", "", None, None, None, None, f"{rel(matrix)}, split=" + "|".join(splits))]
    for r in rows:
        out.append(("run", r["map_size"], r["failure_level"], r["seed"], fnum(r.get("victim_recall")),
                    fnum(r.get("victim_precision")), fnum(r.get("victim_n_true")), fnum(r.get("victim_n_reported")), ""))
    return write_csv(csv_path, ["kind", "map_size", "failure_level", "seed", "recall", "precision", "n_true",
                                "n_reported", "note"], out)


def victims_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    split = next(r["note"] for r in rows if r["kind"] == "meta")
    runs = [r for r in rows if r["kind"] == "run"]
    fig, axes = plt.subplots(1, 2, figsize=SLIDE, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.15, wspace=0.08)
    fig.suptitle("Victims found: recall and precision by map size and failure level", y=0.975)
    fig.text(0.5, 0.885, "Bar = mean over seeds, dots = individual seeds. Match radius 5 m, one-to-one.",
             ha="center", fontsize=15, color="#333333")
    w = 0.26
    for ax, col, name in ((axes[0], "recall", "Recall (share of victims found)"),
                          (axes[1], "precision", "Precision (share of reports that are victims)")):
        for i, size in enumerate(SIZES):
            for j, lvl in enumerate(LEVELS):
                v = np.array([fnum(r[col]) for r in runs if r["map_size"] == size and r["failure_level"] == lvl
                              and fnum(r[col]) is not None])
                x = i + (j - 1) * w
                if len(v) == 0:
                    continue
                ax.bar(x, 100 * v.mean(), w * 0.92, color=LEVEL_COLORS[lvl], alpha=0.75,
                       label=f"failures: {lvl}" if i == 0 else None)
                jit = np.linspace(-w * 0.25, w * 0.25, len(v)) if len(v) > 1 else np.zeros(1)
                ax.plot(x + jit, 100 * v, "o", ms=7, mfc="white", mec="#222222", mew=1.4, zorder=3)
        ax.set_xticks(range(len(SIZES)), [f"{s} map" for s in SIZES])
        ax.set_ylim(0, 105)
        ax.set_title(name, loc="left", fontsize=17)
        ax.grid(axis="x", alpha=0)
    axes[0].set_ylabel("percent")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=13, frameon=False,
               bbox_to_anchor=(0.5, 0.045))   # below the axes: inside, it covered the large-map dots
    footer(fig, f"SIMULATION. {split}: victim_recall, victim_precision per run.")
    return save(fig, png)


def evaluation(out_dir: Path, matrix: Path = MATRIX, runs_root: Path = ROOT / "runs/matrix") -> list[Path]:
    matrix = Path(matrix)
    c1, inputs = coverage_csv(out_dir / CSV_DIR / "08a_eval_coverage.csv", matrix, Path(runs_root))
    p1 = coverage_plot(c1, out_dir / "08a_eval_coverage.png")
    data_sidecar(p1, c1, GEN, inputs)
    c2 = victims_csv(out_dir / CSV_DIR / "08b_eval_victims.csv", matrix)
    p2 = victims_plot(c2, out_dir / "08b_eval_victims.png")
    data_sidecar(p2, c2, GEN, [matrix])
    return [p1, p2]

