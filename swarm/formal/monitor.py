"""Offline STL monitor: trace.csv -> robustness.json (+ robustness_signals.csv).

    .venv/bin/python -m swarm.formal.monitor runs/X/trace.csv --out runs/X/robustness.json

Parameters (d_min, T_max, failure level, comms timing) are read from meta.json next to the trace
(meta['config'] = ScenarioConfig as a dict). --d-min / --t-max / --fault-level override them; every value's
source is recorded in the output. Locked target numbers (10 s, 0.95, 1.5 x T_max) cannot be overridden.

Status per spec: pass (robustness > 0), fail (<= 0), vacuous (pass with nothing to check, e.g. no fault),
skipped (not evaluable, e.g. T_max unset). `applicable` says whether the spec is required for this run's
failure level (coverage_tmax for 'none', coverage_fault for 'low'/'high').
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import rtamt

from swarm.formal import trace_io
from swarm.formal.specs import (ROLE_PRIMARY, MonitorParams, Spec, build_specs, derived_signals,
                                formula_variables, isclose)
from swarm.interfaces import TRACE_DT_S

SCHEMA = "swarm.formal.robustness/1"


def rtamt_signal(formula: str, signals: Mapping[str, np.ndarray]) -> list[list[float]]:
    """Evaluate one formula with RTAMT's discrete-time offline monitor; returns [[t, rho(t)], ...]."""
    spec = rtamt.StlDiscreteTimeSpecification()
    spec.unit = "s"
    spec.set_sampling_period(int(round(TRACE_DT_S * 1000)), "ms", 0.1)
    used = formula_variables(formula, [k for k in signals if k != "t"])
    for k in used:
        spec.declare_var(k, "float")
    spec.spec = formula
    spec.parse()
    t = np.round(np.asarray(signals["t"], dtype=float), 6).tolist()
    data = {"time": t}
    data.update({k: np.asarray(signals[k], dtype=float).tolist() for k in used})
    return spec.evaluate(data)


def evaluate_spec(spec: Spec, signals: Mapping[str, np.ndarray], *, with_signal: bool = False) -> dict:
    out = {"id": spec.id, "title": spec.title, "targets": list(spec.targets), "role": spec.role,
           "units": spec.units, "formula": spec.formula, "applicable": spec.applicable, "notes": spec.notes}
    if spec.formula is None:
        out.update(status="skipped", robustness=None, satisfied=None, vacuous=None, skip_reason=spec.skip_reason)
        return out
    t0 = time.perf_counter()
    sig = rtamt_signal(spec.formula, signals)
    rho = float(sig[0][1])
    out["eval_seconds"] = round(time.perf_counter() - t0, 4)
    vac = bool(spec.vacuous(signals))
    sat = rho > 0.0
    out.update(robustness=rho, satisfied=sat, vacuous=vac,
               status=("vacuous" if (vac and sat) else ("pass" if sat else "fail")))
    if spec.reference is not None:
        ref = float(spec.reference(signals))
        out["numpy_reference"] = ref
        out["numpy_match"] = bool(isclose(rho, ref, 1e-6) or (np.isinf(rho) and rho == ref))
    if with_signal:
        out["_signal"] = sig
    return out


def monitor_trace(trace: Mapping[str, np.ndarray], params: MonitorParams, *, with_signals: bool = False) -> dict:
    signals = dict(trace)
    signals.update(derived_signals(trace))
    t_end = float(np.asarray(trace["t"])[-1])
    specs = build_specs(params, t_end)
    res = {s.id: evaluate_spec(s, signals, with_signal=with_signals) for s in specs}
    prim = [r for r in res.values() if r["role"] == ROLE_PRIMARY and r["applicable"]]
    summary = {
        "t_form_2_pass": bool(res["separation"]["satisfied"] and res["nfz"]["satisfied"]),
        "applicable_primary_all_pass": (None if any(r["status"] == "skipped" for r in prim)
                                        else all(r["satisfied"] for r in prim)),
        "failed": [k for k, r in res.items() if r["status"] == "fail"],
        "vacuous": [k for k, r in res.items() if r["status"] == "vacuous"],
        "skipped": [k for k, r in res.items() if r["status"] == "skipped"],
        "numpy_mismatch": [k for k, r in res.items() if r.get("numpy_match") is False],
    }
    return {"specs": res, "summary": summary}


def params_for(trace_path: Path, meta: dict, overrides: dict) -> MonitorParams:
    cfg = trace_io.config_dict(meta)
    return MonitorParams.from_config(cfg, **{k: v for k, v in overrides.items() if v is not None})


def write_signals_csv(result: dict, t: np.ndarray, path: Path) -> None:
    cols, data = ["t"], [np.round(np.asarray(t, dtype=float), 6)]
    tindex = {round(float(x), 6): i for i, x in enumerate(t)}
    for sid, r in result["specs"].items():
        sig = r.pop("_signal", None)
        if sig is None:
            continue
        col = np.full(len(t), np.nan)
        for tt, v in sig:
            i = tindex.get(round(float(tt), 6))
            if i is not None:
                col[i] = v
        cols.append(f"rho_{sid}")
        data.append(col)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in zip(*data):
            w.writerow([f"{v:.6g}" for v in row])


def run(trace_path: str | Path, out: Optional[str | Path] = None, signals_out: Optional[str | Path] = None,
        *, d_min: Optional[float] = None, t_max: Optional[float] = None, fault_level: Optional[str] = None,
        write_signals: bool = True) -> dict:
    trace_path = Path(trace_path)
    trace = trace_io.read_trace(trace_path)
    meta = trace_io.read_meta(trace_path)
    params = params_for(trace_path, meta, {"d_min_m": d_min, "t_max_s": t_max, "fault_level": fault_level})
    result = monitor_trace(trace, params, with_signals=write_signals)
    out = Path(out) if out else trace_path.with_name("robustness.json")
    doc = {
        "schema": SCHEMA,
        "trace": str(trace_path),
        "trace_sha256": trace_io.sha256_file(trace_path),
        "meta": str(trace_io.meta_path_for(trace_path)) if trace_io.meta_path_for(trace_path) else None,
        "seed": trace_io.config_dict(meta).get("seed"),
        "n_samples": int(len(trace["t"])),
        "t_end_s": float(trace["t"][-1]),
        "params": {"d_min_m": params.d_min_m, "t_max_s": params.t_max_s, "fault_level": params.fault_level,
                   "hb_timeout_s": params.hb_timeout_s, "detect_bound_s": round(params.detect_bound_s, 4),
                   "sources": params.sources},
        "rtamt_version": version("rtamt"),
        **result,
    }
    if write_signals:
        if signals_out:
            sp = Path(signals_out)
        elif out.name == "robustness.json":
            sp = out.with_name("robustness_signals.csv")
        else:
            sp = out.with_name(out.stem + "_signals.csv")
        write_signals_csv(doc, trace["t"], sp)
        doc["signals_csv"] = str(sp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, default=float))
    return doc


def format_table(doc: dict) -> str:
    lines = [f"{'spec':18s} {'status':8s} {'robustness':>12s} {'units':22s} {'numpy':6s} applicable"]
    for sid, r in doc["specs"].items():
        rho = "-" if r["robustness"] is None else f"{r['robustness']:.4f}"
        nm = {True: "match", False: "DIFF", None: "-"}[r.get("numpy_match")]
        lines.append(f"{sid:18s} {r['status']:8s} {rho:>12s} {r['units'][:22]:22s} {nm:6s} {r['applicable']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", help="trace.csv with exactly swarm.interfaces.trace_columns()")
    ap.add_argument("--out", help="robustness JSON path (default: robustness.json next to the trace)")
    ap.add_argument("--signals-out", help="robustness signals CSV (default: robustness_signals.csv next to --out)")
    ap.add_argument("--no-signals", action="store_true", help="skip the robustness-signals CSV")
    ap.add_argument("--d-min", type=float, help="override d_min (m); default from meta.json config")
    ap.add_argument("--t-max", type=float, help="override T_max (s); default from meta.json config")
    ap.add_argument("--fault-level", choices=["none", "low", "high"], help="override failure level")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    doc = run(a.trace, a.out, a.signals_out, d_min=a.d_min, t_max=a.t_max, fault_level=a.fault_level,
              write_signals=not a.no_signals)
    if not a.quiet:
        print(format_table(doc))
        print("summary:", json.dumps(doc["summary"]))
    return 1 if doc["summary"]["numpy_mismatch"] else 0


if __name__ == "__main__":
    sys.exit(main())
