"""Report-number expression language, the stats check, and the synthetic end-to-end pipeline."""
import csv
import json

import pytest

from swarm.experiments import numbers, selftest, stats_check

ROWS = [
    {"map_size": "small", "failure_level": "none", "seed": "1", "t95_s": "100.0", "coverage_ok": "1", "rho_separation": "0.5"},
    {"map_size": "small", "failure_level": "none", "seed": "2", "t95_s": "110.0", "coverage_ok": "1", "rho_separation": "1.5"},
    {"map_size": "small", "failure_level": "high", "seed": "1", "t95_s": "", "coverage_ok": "0", "rho_separation": "-0.25"},
    {"map_size": "large", "failure_level": "low", "seed": "1", "t95_s": "300.0", "coverage_ok": "1", "rho_separation": "2.0"},
]
SRC = {"matrix": ROWS}


@pytest.mark.parametrize("expr,value", [
    ("count()", 4), ("count(| failure_level=none)", 2), ("count(t95_s)", 3),
    ("mean(t95_s | map_size=small)", 105.0), ("median(t95_s)", 110.0), ("min(rho_separation)", -0.25),
    ("max(rho_separation | failure_level=low/high)", 2.0), ("pct(rho_separation>0)", 75.0),
    ("frac(coverage_ok==1 | failure_level!=high)", 1.0), ("count_if(rho_separation<=0)", 1),
    ("sum(rho_separation)@matrix", 3.75),
])
def test_expressions(expr, value):
    assert numbers.evaluate(expr, SRC) == pytest.approx(value)


@pytest.mark.parametrize("expr", ["mean(nope)", "avg(t95_s)", "mean(t95_s | bad)", "mean(t95_s)@other",
                                  "mean(t95_s | map_size=medium)"])
def test_bad_expressions_raise(expr):
    with pytest.raises(numbers.ExprError):
        numbers.evaluate(expr, SRC)


def test_fmt_like():
    assert stats_check.fmt_like(97.777, "0.0") == "97.8"
    assert stats_check.fmt_like(45.0, "0") == "45"
    assert stats_check.fmt_like(-0.0001, "0.00") == "0.00"


def _csv(tmp_path):
    p = tmp_path / "m.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    return p


def test_check_pass_fail_and_fill(tmp_path):
    p = _csv(tmp_path)
    rep = tmp_path / "r.md"
    rep.write_text("Mean <!--num:mean(t95_s | map_size=small)-->105.0 s and <!--num:pct(rho_separation>0)-->75 %.\n")
    assert stats_check.check(rep, {"matrix": p})["ok"]
    rep.write_text("Mean <!--num:mean(t95_s | map_size=small)-->105.1 s.\n")
    res = stats_check.check(rep, {"matrix": p})
    assert not res["ok"] and "says 105.1" in res["problems"][0]
    rep.write_text("Mean <!--num:mean(t95_s | map_size=small)-->0.00 s.\n")
    stats_check.check(rep, {"matrix": p}, fill=True)
    assert "-->105.00 s" in rep.read_text()
    assert stats_check.check(rep, {"matrix": p})["ok"]


def test_empty_report_and_missing_value_fail(tmp_path):
    p = _csv(tmp_path)
    rep = tmp_path / "r.md"
    rep.write_text("No numbers here.\n")
    assert not stats_check.check(rep, {"matrix": p})["ok"]
    rep.write_text("Value <!--num:count()--> missing.\n")
    assert not stats_check.check(rep, {"matrix": p})["ok"]


def test_figure_provenance(tmp_path):
    from swarm.experiments.plots import sidecar
    p = _csv(tmp_path)
    fig = tmp_path / "f.png"
    fig.write_bytes(b"png")
    rep = tmp_path / "r.md"
    rep.write_text("<!--num:count()-->4\n![f](f.png)\n")
    assert not stats_check.check(rep, {"matrix": p})["ok"]           # no sidecar
    sidecar(fig, p)
    assert stats_check.check(rep, {"matrix": p})["ok"]
    p.write_text(p.read_text() + "small,none,3,90.0,1,0.1\n")         # CSV changed -> figure is stale
    rep.write_text("<!--num:count()-->5\n![f](f.png)\n")
    res = stats_check.check(rep, {"matrix": p})
    assert not res["ok"] and "stale" in res["problems"][0]
    rep.write_text("<!--num:count()-->5\n![f](f.png) <!--fig:static-->\n")
    assert stats_check.check(rep, {"matrix": p})["ok"]


def test_selftest_pipeline(tmp_path):
    r = selftest.run(tmp_path / "st", procs=1)
    assert r["n_runs"] == 45
    assert r["good_check_ok"] and r["good_checked"] == 8 and r["good_figures"] == 2
    assert not r["corrupted_check_ok"] and len(r["corrupted_problems"]) == 2
    rows = numbers.read_csv(r["results_csv"])
    # selftest runs on the real config.toml: label is held_out once frozen, held_out_UNFROZEN before
    from swarm.experiments import config as xcfg
    want = "held_out" if xcfg.load().get("frozen") else "held_out_UNFROZEN"
    assert {row["split"] for row in rows} == {want}
    assert all(row["status_separation"] in ("pass", "fail") for row in rows)
    doc = json.loads(open(rows[0]["robustness_json"]).read())
    assert doc["params"]["t_max_s"] == float(rows[0]["t_max_s"])


def test_figure_sidecar_with_inputs_is_checked_and_goes_stale(tmp_path):
    """swarm.figures sidecars: own figure CSV + recorded inputs. Accepted while all match; stale once an input changes."""
    import hashlib
    from pathlib import Path
    root = Path(stats_check.__file__).resolve().parents[2]
    d = root / "runs" / "_pytest_fig"                    # inputs are recorded relative to the repo root
    d.mkdir(parents=True, exist_ok=True)
    try:
        src, inp, png = d / "fig.csv", d / "input.csv", tmp_path / "f.png"
        src.write_text("a,b\n1,2\n"); inp.write_text("x\n1\n"); png.write_bytes(b"png")
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        rel = lambda p: str(p.relative_to(root))
        (tmp_path / "f.png.json").write_text(json.dumps({"source_csv": rel(src), "csv_sha256": h(src),
                                                         "inputs": [{"path": rel(inp), "sha256": h(inp)}]}))
        m = tmp_path / "m.csv"
        m.write_text("run_id,split\nr1,held_out\n")
        rep = tmp_path / "r.md"
        rep.write_text("<!--num:count()-->1\n![f](f.png)\n")
        assert stats_check.check(rep, {"matrix": m})["ok"]
        inp.write_text("x\n2\n")                         # input changed after the figure was drawn
        res = stats_check.check(rep, {"matrix": m})
        assert not res["ok"] and "stale" in " ".join(res["problems"])
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
