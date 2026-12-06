"""STL specs and the offline monitor, on synthetic traces with the exact trace schema (one satisfying and one
violating trace per spec, swarm.formal.synth.CATALOGUE)."""
import json
from dataclasses import replace

import numpy as np
import pytest

from swarm.formal import monitor, specs, synth, trace_io
from swarm.formal.specs import MonitorParams
from swarm.interfaces import ScenarioConfig, trace_columns


def _monitor(knobs, **over):
    tr = synth.make_trace(knobs)
    return monitor.monitor_trace(tr, MonitorParams.from_config(synth.scenario_config(knobs), **over))


@pytest.mark.parametrize("name", list(synth.CATALOGUE))
def test_catalogue_statuses_and_numpy_crosscheck(name):
    knobs, expected = synth.CATALOGUE[name]
    res = _monitor(knobs)
    got = {k: v["status"] for k, v in res["specs"].items()}
    for sid, st in expected.items():
        assert got[sid] == st, f"{name}: {sid} is {got[sid]} ({res['specs'][sid]['robustness']}), expected {st}"
    assert res["summary"]["numpy_mismatch"] == []


def test_every_primary_spec_has_a_satisfying_and_a_violating_trace():
    seen = {}
    for _, (_, exp) in synth.CATALOGUE.items():
        for sid, st in exp.items():
            seen.setdefault(sid, set()).add(st)
    for sid in ("separation", "nfz", "coverage_tmax", "coverage_fault", "reassign", "reassign_event", "detection",
                "comms_recovery", "no_false_failure"):
        assert "fail" in seen[sid], sid
        assert seen[sid] & {"pass", "vacuous"}, sid


def test_known_robustness_values():
    r = _monitor(synth.BASE)["specs"]
    assert r["separation"]["robustness"] == pytest.approx(0.6, abs=1e-6)       # 2.6 m pass, d_min 2.0
    assert r["nfz"]["robustness"] == pytest.approx(2.0, abs=1e-6)              # 2 m clearance
    assert r["coverage_tmax"]["robustness"] == pytest.approx(0.04, abs=1e-6)   # 0.99 - 0.95
    assert r["reassign"]["robustness"] == pytest.approx(10.0)                  # vacuous value
    v = _monitor(replace(synth.BASE, sep_pass_m=1.4, nfz_shift_m=2.5))["specs"]
    assert v["separation"]["robustness"] == pytest.approx(-0.6, abs=1e-6)
    assert v["nfz"]["robustness"] == pytest.approx(-0.5, abs=1e-6)
    f = _monitor(synth.FAULT)["specs"]
    assert f["reassign"]["robustness"] == pytest.approx(5.1, abs=1e-6)         # max logged orphan age 4.9 s
    assert f["detection"]["robustness"] == pytest.approx(3.31 - 2.9, abs=1e-6)
    assert f["comms_recovery"]["robustness"] == pytest.approx(1.8, abs=1e-6)
    s = _monitor(replace(synth.FAULT, reassign_delay_s=14.0))["specs"]
    assert s["reassign"]["robustness"] == pytest.approx(-3.9, abs=1e-6)


def test_event_form_agrees_in_sign_with_age_form():
    for name, (k, _) in synth.CATALOGUE.items():
        r = _monitor(k)["specs"]
        assert (r["reassign"]["robustness"] > 0) == (r["reassign_event"]["robustness"] > 0), name


def test_d_min_comes_from_scenario_config():
    p = MonitorParams.from_config(ScenarioConfig(seed=0))
    assert p.d_min_m == 2.0 and p.sources["d_min_m"] == "config.d_min_m"
    sp = {s.id: s for s in specs.build_specs(p, 100.0)}
    assert "(sep_s0s1 >= 2.0)" in sp["separation"].formula
    a = _monitor(synth.BASE)["specs"]["separation"]["robustness"]
    b = _monitor(synth.BASE, d_min_m=3.0)["specs"]["separation"]["robustness"]
    assert b == pytest.approx(a - 1.0, abs=1e-9)


def test_locked_target_numbers_cannot_be_overridden():
    with pytest.raises(TypeError):
        MonitorParams.from_config({}, reassign_bound_s=20.0)
    with pytest.raises(TypeError):
        MonitorParams.from_config({}, coverage_goal=0.5)
    sp = {s.id: s for s in specs.build_specs(MonitorParams(t_max_s=100.0), 200.0)}
    assert "orphan_age <= 10.0" in sp["reassign"].formula
    assert "cov >= 0.95" in sp["coverage_tmax"].formula and "eventually[0:100.0]" in sp["coverage_tmax"].formula
    assert "eventually[0:150.0]" in sp["coverage_fault"].formula


def test_coverage_skipped_without_t_max_and_applicability_by_level():
    tr = synth.make_trace(synth.BASE)
    r = monitor.monitor_trace(tr, MonitorParams(t_max_s=None))
    assert r["specs"]["coverage_tmax"]["status"] == "skipped"
    assert "calibrate" in r["specs"]["coverage_tmax"]["skip_reason"]
    assert r["summary"]["applicable_primary_all_pass"] is None
    r_none = monitor.monitor_trace(tr, MonitorParams(t_max_s=150.0, fault_level="none"))["specs"]
    r_high = monitor.monitor_trace(tr, MonitorParams(t_max_s=150.0, fault_level="high"))["specs"]
    assert r_none["coverage_tmax"]["applicable"] and not r_none["coverage_fault"]["applicable"]
    assert r_high["coverage_fault"]["applicable"] and not r_high["coverage_tmax"]["applicable"]


def test_no_spurious_rise_or_fall_at_t0():
    # blackout already active at t = 0: RTAMT's prev() is +inf at t=0, the always[0.1:..] guard must avoid a fake event
    k = replace(synth.COMMS, blackout_start=0.0, blackout_len=20.0)
    r = _monitor(k)["specs"]["comms_recovery"]
    assert r["robustness"] > 0 and r["numpy_match"]


def test_trace_io_roundtrip_and_validation(tmp_path):
    tr = synth.make_trace(synth.BASE)
    p = trace_io.write_trace(tr, tmp_path / "trace.csv")
    back = trace_io.read_trace(p)
    assert list(back) == trace_columns()
    assert np.allclose(back["sep_s1s2"], tr["sep_s1s2"], atol=1e-6)
    bad = dict(tr)
    bad["t"] = bad["t"] * 1.5
    with pytest.raises(trace_io.TraceError):
        trace_io.validate(bad)
    cols = trace_columns()
    swapped = [cols[1], cols[0]] + cols[2:]
    q = tmp_path / "swapped.csv"
    q.write_text(",".join(swapped) + "\n" + p.read_text().split("\n", 1)[1])
    with pytest.raises(trace_io.TraceError):
        trace_io.read_trace(q)
    missing = {k: v for k, v in tr.items() if k != "orphan_age"}
    with pytest.raises(trace_io.TraceError):
        trace_io.validate(missing)


def test_monitor_cli_outputs(tmp_path):
    synth.write_scenario(synth.FAULT, tmp_path / "run", "fault_ok")
    tp = tmp_path / "run" / "trace.csv"
    assert monitor.main([str(tp), "--out", str(tmp_path / "run" / "robustness.json"), "--quiet"]) == 0
    doc = json.loads((tmp_path / "run" / "robustness.json").read_text())
    assert doc["params"]["t_max_s"] == synth.T_MAX_SYNTH and doc["params"]["sources"]["t_max_s"] == "config.t_max_s"
    assert doc["params"]["fault_level"] == "high"
    assert doc["trace_sha256"] == trace_io.sha256_file(tp)
    sig = (tmp_path / "run" / "robustness_signals.csv").read_text().splitlines()
    assert sig[0].startswith("t,rho_separation,rho_nfz")
    assert len(sig) == len(synth.make_trace(synth.FAULT)["t"]) + 1
    first = dict(zip(sig[0].split(","), sig[1].split(",")))
    assert float(first["rho_separation"]) == pytest.approx(doc["specs"]["separation"]["robustness"], abs=1e-4)
