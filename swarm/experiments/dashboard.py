"""Offline Plotly dashboard (one self-contained HTML file, plotly.js inlined) of the evaluation results.

    .venv/bin/python -m swarm.experiments.dashboard results/matrix.csv --runs-root runs/matrix --out results/dashboard.html

Sections: provenance, target summary (computed by swarm.experiments.numbers), coverage curves, robustness per spec,
the full results table. (The per-run replay dashboard of T-DEL-3 is a separate deliverable.)
"""
from __future__ import annotations

import argparse
import html
import math
from datetime import datetime, timezone
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from swarm.experiments import numbers
from swarm.experiments.plots import LEVEL_COLORS, RHO_SPECS, SIZES, _f
from swarm.formal import trace_io
from swarm.formal.specs import COVERAGE_GOAL, FAULT_DEADLINE_FACTOR

SUMMARY = [
    ("matrix.n_runs", "Runs in the results CSV", "T-EVAL-1 (>= 45)"),
    ("form2.pass_pct", "Separation and NFZ robustness > 0 [% of runs]", "T-FORM-2 (100 %)"),
    ("coord2.pass_pct", "Coverage >= 95 % by T_max, no-fault runs [%]", "T-COORD-2 (100 %)"),
    ("fault2.pass_pct", "Coverage >= 95 % by 1.5 T_max, high-fault runs [%]", "T-FAULT-2 (>= 90 %)"),
    ("fault3.pass_pct", "Coverage >= 95 % by 1.5 T_max, low+high runs [%]", "T-FAULT-3"),
    ("fault1.reassign_pass_pct", "Reassignment spec robustness > 0, high-fault runs [%]", "T-FAULT-1"),
    ("coord1.recall_pooled", "Victim recall, pooled over no-fault runs", "T-COORD-1 (>= 0.90)"),
    ("coord1.false_victim_rate_pooled", "False-victim rate, pooled over no-fault runs", "T-COORD-1 (<= 0.10)"),
]


def _fmt(v):
    return "-" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))


def build(results_csv: str | Path, runs_root: str | Path, out: str | Path) -> Path:
    results_csv, runs_root, out = Path(results_csv), Path(runs_root), Path(out)
    rows = numbers.read_csv(results_csv)
    src = {"matrix": rows}
    summ = []
    for key, label, target in SUMMARY:
        try:
            v = numbers.evaluate(key, src)
        except numbers.ExprError as e:
            v = None
            label += f" (n/a: {e})"
        summ.append((key, label, target, v))

    figs = []
    # summary table
    figs.append(go.Figure(go.Table(
        header=dict(values=["number (tag key)", "meaning", "target", "value"], align="left"),
        cells=dict(values=[[s[0] for s in summ], [s[1] for s in summ], [s[2] for s in summ],
                           [_fmt(s[3]) for s in summ]], align="left")),
        layout=dict(title="Target summary (computed from the results CSV)", height=140 + 48 * len(summ))))

    # coverage curves
    fc = make_subplots(rows=1, cols=3, subplot_titles=[f"{s} map" for s in SIZES], shared_yaxes=True)
    shown = set()
    for ci, size in enumerate(SIZES, start=1):
        rs = [r for r in rows if r["map_size"] == size]
        for r in rs:
            tp = Path(r["robustness_json"]).with_name("trace.csv")
            if not tp.exists():
                tp = runs_root / r["run_id"] / "trace.csv"
            if not tp.exists():
                continue
            tr = trace_io.read_trace(tp)
            step = max(1, len(tr["t"]) // 600)
            lvl = r["failure_level"]
            fc.add_trace(go.Scatter(x=tr["t"][::step], y=tr["cov"][::step], mode="lines", name=f"level {lvl}",
                                    legendgroup=lvl, showlegend=lvl not in shown, line=dict(color=LEVEL_COLORS[lvl], width=1),
                                    hovertext=r["run_id"]), row=1, col=ci)
            shown.add(lvl)
        tmax = next((_f(r["t_max_s"]) for r in rs if _f(r["t_max_s"])), None)
        if tmax:
            fc.add_vline(x=tmax, line_dash="dash", row=1, col=ci)
            fc.add_vline(x=FAULT_DEADLINE_FACTOR * tmax, line_dash="dot", row=1, col=ci)
        fc.add_hline(y=COVERAGE_GOAL, line_dash="dot", row=1, col=ci)
    fc.update_layout(title="Coverage over time (dash = T_max, dot = 1.5 x T_max / 0.95 goal)", height=420)
    fc.update_xaxes(title_text="simulation time [s]")
    figs.append(fc)

    # robustness per spec
    fr = make_subplots(rows=2, cols=4, subplot_titles=[f"{s} [{u}]" for s, u in RHO_SPECS])
    for k, (sid, _u) in enumerate(RHO_SPECS):
        rr, cc = k // 4 + 1, k % 4 + 1
        for lvl in ("none", "low", "high"):
            rs = [r for r in rows if r["failure_level"] == lvl and _f(r[f"rho_{sid}"]) is not None]
            fr.add_trace(go.Box(y=[_f(r[f"rho_{sid}"]) for r in rs], name=lvl, boxpoints="all", jitter=0.4,
                                marker_color=LEVEL_COLORS[lvl], showlegend=False,
                                hovertext=[f"{r['run_id']} {r[f'status_{sid}']}" for r in rs]), row=rr, col=cc)
        fr.add_hline(y=0, line_dash="dash", row=rr, col=cc)
    fr.update_layout(title="Robustness per run (each point = one run; <= 0 = violated)", height=650)
    figs.append(fr)

    # full table
    cols = list(rows[0].keys()) if rows else []
    show = [c for c in cols if not c.endswith("sha256") and c != "robustness_json"]
    figs.append(go.Figure(go.Table(header=dict(values=show, align="left", font=dict(size=9)),
                                   cells=dict(values=[[r[c] for r in rows] for c in show], align="left",
                                              font=dict(size=9))),
                          layout=dict(title="All runs (results CSV)", height=40 * min(len(rows), 30) + 200)))

    parts = [f.to_html(full_html=False, include_plotlyjs=(i == 0)) for i, f in enumerate(figs)]
    splits = sorted({r["split"] for r in rows})
    head = (f"<h1>Swarm SAR evaluation results (simulation)</h1><p>Source: <code>{html.escape(str(results_csv))}</code>"
            f" sha256 <code>{trace_io.sha256_file(results_csv)[:16]}</code>; {len(rows)} runs; split(s): "
            f"{html.escape(', '.join(splits))}; built {datetime.now(timezone.utc).isoformat(timespec='seconds')}."
            "</p>")
    if any("UNFROZEN" in s or s == "tuning" for s in splits):
        head += "<p style='color:#cf222e'><b>Not reportable:</b> these runs are tuning or unfrozen-config runs.</p>"
    if any(r.get("score_source") == "missing" for r in rows):
        head += "<p>Victim scores missing for some runs (no score.json).</p>"
    doc = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Swarm SAR evaluation</title>"
           "<style>body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;max-width:1500px}</style>"
           "</head><body>" + head + "".join(parts) + "</body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_csv")
    ap.add_argument("--runs-root", default="runs/matrix")
    ap.add_argument("--out", default="results/dashboard.html")
    a = ap.parse_args(argv)
    print(build(a.results_csv, a.runs_root, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
