"""Figures (stream S7): a figure is plotted from its CSV and carries a sidecar matching that CSV; changing the CSV
makes scripts/verify_plan.py's S7 check fail for that figure only; missing inputs skip instead of faking."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from swarm.figures import detector, evaluation, falsification, traces
from swarm.figures.common import CSV_DIR, Skip, data_sidecar, static_sidecar
from swarm.formal import trace_io
from swarm.interfaces import trace_columns

ROOT = Path(__file__).resolve().parents[2]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write(p: Path, header, rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return p


def _stl_csv(p: Path, shift: float = 0.0) -> Path:
    t = np.arange(0, 120.0, 1.0)
    sep = 30 + 20 * np.sin(t / 9) + shift
    nfz = 25 + 5 * np.cos(t / 7)
    rho_s = np.minimum.accumulate(sep[::-1])[::-1] - 2.0
    rho_n = np.minimum.accumulate(nfz[::-1])[::-1]
    rows = [["meta", "", "", "", "", "", "2.0", "synthetic run"]]
    rows += [["block_min", f"{a:g}", f"{b:.4f}", f"{c:.4f}", f"{d:.4f}", f"{e:.4f}", "2.0", ""]
             for a, b, c, d, e in zip(t, sep, rho_s, nfz, rho_n)]
    return _write(p, ["kind", "t_s", "min_sep_m", "rho_sep_m", "min_nfz_sd_m", "rho_nfz_m", "d_min_m", "note"], rows)


def _fault_csv(p: Path) -> Path:
    rows = [["meta", "", "", "synthetic run"], ["param", "", "3.0", "heartbeat_timeout_s"],
            ["param", "", "10.0", "reassign_bound_s"], ["event", "40.0", "", "blackout_start:"],
            ["event", "50.0", "", "blackout_end:"], ["event", "60.0", "", "scout_fail:s1"],
            ["event", "63.0", "", "hb_timeout:s1"], ["event", "63.0", "", "scout_declared_failed:s1"],
            ["event", "63.1", "", "reassigned:s0+s2"], ["event", "150.0", "", "mission_complete:"]]
    rows += [["coverage", f"{t:g}", f"{min(1.0, t / 140):.4f}", ""] for t in range(0, 160)]
    return _write(p, ["kind", "t_s", "value", "label"], rows)


def _load_verify():
    spec = importlib.util.spec_from_file_location("verify_plan_for_test", ROOT / "scripts" / "verify_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _s7(vp, root: Path) -> list[tuple[bool, str]]:
    vp.ROOT = root
    c = vp.Check()
    vp.s7_figures(c)
    return c.items


def test_synthetic_csv_gives_figure_with_matching_sidecar(tmp_path):
    csv_path = _stl_csv(tmp_path / CSV_DIR / "stl.csv")
    png = traces.stl_plot(csv_path, tmp_path / "stl.png")
    side = data_sidecar(png, csv_path, "test")
    assert png.exists() and png.stat().st_size > 10_000
    d = json.loads(side.read_text())
    assert side.name == "stl.png.json"
    assert Path(d["source_csv"]).resolve() == csv_path.resolve()
    assert d["csv_sha256"] == _sha(csv_path)


def test_changed_csv_fails_verify_for_that_figure_only(tmp_path):
    figs = tmp_path / "results" / "figures"
    data = figs / CSV_DIR
    for i in range(4):
        c = _stl_csv(data / f"stl_{i}.csv", shift=i)
        data_sidecar(traces.stl_plot(c, figs / f"0{i}_stl.png"), c, "test")
    c = _fault_csv(data / "fault.csv")
    data_sidecar(traces.fault_plot(c, figs / "04_fault.png"), c, "test")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    fig.savefig(figs / "05_static.png")
    plt.close(fig)
    static_sidecar(figs / "05_static.png", "test", ["synthetic"])

    vp = _load_verify()
    items = _s7(vp, tmp_path)
    assert all(ok for ok, _ in items), [m for ok, m in items if not ok]
    assert any("got 6" in m for _, m in items)

    with (data / "stl_2.csv").open("a") as f:          # the CSV changes after the figure was drawn
        f.write("block_min,999,1,1,1,1,2.0,\n")
    items = _s7(vp, tmp_path)
    bad = [m for ok, m in items if not ok]
    assert len(bad) == 1 and bad[0].startswith("02_stl.png"), bad

    data_sidecar(traces.stl_plot(data / "stl_2.csv", figs / "02_stl.png"), data / "stl_2.csv", "test")   # redraw
    assert all(ok for ok, _ in _s7(vp, tmp_path))


def test_missing_inputs_skip_not_fake(tmp_path):
    out = tmp_path / "figs"
    with pytest.raises(Skip):
        falsification.falsification(out, tmp_path / "nope.csv", tmp_path / "runs")
    with pytest.raises(Skip):
        detector.detector_pr(out, tmp_path / "no_test_eval", tmp_path / "no_val_eval")
    with pytest.raises(Skip):
        detector.detector_examples(out, tmp_path / "no_test_eval")
    with pytest.raises(Skip):
        evaluation.evaluation(out, tmp_path / "no_matrix.csv", tmp_path / "runs")
    with pytest.raises(Skip):
        traces.stl_robustness(out, tmp_path / "no_run")
    assert not list(out.glob("*.png")) if out.exists() else True


def test_pending_figures_appear_when_inputs_land(tmp_path):
    """Falsification and evaluation figures build from synthetic inputs of the producing agents' formats."""
    out = tmp_path / "figs"
    # falsification: results table + one finished campaign log per method
    runs = tmp_path / "falsify"
    for m, rhos in (("tpe", [3.0, 1.0, -0.5, -0.7]), ("random", [3.0, 2.0, 2.0, 0.5])):
        d = runs / "separation" / f"{m}_r0"
        d.mkdir(parents=True)
        (d / "campaign.json").write_text("{}")
        (d / "evals.jsonl").write_text("".join(json.dumps({"i": i + 1, "robustness": {"separation": r}}) + "\n"
                                               for i, r in enumerate(rhos)))
    res = _write(tmp_path / "falsification.csv", ["spec", "method", "budget", "n_campaigns", "n_falsified",
                                                  "min_best_robustness", "units"],
                 [["separation", "tpe", 4, 1, 1, -0.7, "m"], ["separation", "random", 4, 1, 0, 0.5, "m"]])
    (png,) = falsification.falsification(out, res, runs)
    rows = list(csv.DictReader((out / CSV_DIR / "06_falsification.csv").open()))
    tpe = [float(r["best_rho"]) for r in rows if r["kind"] == "curve" and r["method"] == "tpe"]
    assert tpe == [3.0, 1.0, -0.5, -0.7]                                # running minimum of the log
    assert json.loads(Path(str(png) + ".json").read_text())["csv_sha256"] == _sha(out / CSV_DIR / "06_falsification.csv")

    # evaluation: two matrix rows with real-format traces
    tr_dir = tmp_path / "matrix_runs"
    mrows = []
    for k, (size, lvl) in enumerate((("small", "none"), ("small", "high"))):
        n = 300
        tr = {c: np.zeros(n) for c in trace_columns()}
        tr["t"] = np.arange(n) * trace_io.TRACE_DT_S
        tr["cov"] = np.minimum(1.0, tr["t"] / (20 + 5 * k))
        run_id = f"{size}_{lvl}_s1001"
        trace_io.write_trace(tr, tr_dir / run_id / "trace.csv")
        mrows.append([run_id, "held_out", size, lvl, 1001, 25.0, 0.9, 0.95, 20, 19,
                      str(tr_dir / run_id / "robustness.json")])
    mx = _write(tmp_path / "matrix.csv", ["run_id", "split", "map_size", "failure_level", "seed", "t_max_s",
                                          "victim_recall", "victim_precision", "victim_n_true", "victim_n_reported",
                                          "robustness_json"], mrows)
    pngs = evaluation.evaluation(out, mx, tr_dir)
    assert [p.name for p in pngs] == ["08a_eval_coverage.png", "08b_eval_victims.png"]
    for p in pngs:
        d = json.loads(Path(str(p) + ".json").read_text())
        assert d["csv_sha256"] == _sha(Path(d["source_csv"]))
