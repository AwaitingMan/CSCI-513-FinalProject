"""Read, write and validate trace files.

A trace is a dict {column name -> 1-D numpy float array}. The CSV has exactly the columns of
swarm.interfaces.trace_columns(), in that order, sampled every TRACE_DT_S seconds (research 05 section 5).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import numpy as np

from swarm.interfaces import TRACE_DT_S, ScenarioConfig, trace_columns

Trace = dict[str, np.ndarray]


class TraceError(ValueError):
    pass


def validate(trace: Mapping[str, np.ndarray], *, exact_columns: bool = True) -> None:
    """Raise TraceError unless the trace has the schema columns and a uniform 10 Hz time grid."""
    cols = trace_columns()
    missing = [c for c in cols if c not in trace]
    if missing:
        raise TraceError(f"trace is missing columns: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    if exact_columns:
        extra = [c for c in trace if c not in cols]
        if extra:
            raise TraceError(f"trace has columns not in trace_columns(): {extra[:8]}")
    n = {len(np.asarray(trace[c])) for c in cols}
    if len(n) != 1:
        raise TraceError(f"columns have different lengths: {sorted(n)}")
    t = np.asarray(trace["t"], dtype=float)
    if len(t) < 2:
        raise TraceError("trace needs at least two samples")
    dt = np.diff(t)
    # RTAMT checks the sampling period within 10 %; we are stricter (1 %).
    if np.max(np.abs(dt - TRACE_DT_S)) > 0.01 * TRACE_DT_S:
        raise TraceError(f"time grid is not uniform at {TRACE_DT_S} s (dt range {dt.min():.4f}..{dt.max():.4f})")
    if abs(t[0]) > 1e-9:
        raise TraceError(f"trace must start at t=0 (takeoff command), starts at {t[0]}")
    for c in cols:
        if not np.all(np.isfinite(np.asarray(trace[c], dtype=float))):
            raise TraceError(f"column {c} has NaN or inf values")


def read_trace(path: str | Path, *, exact_columns: bool = True) -> Trace:
    path = Path(path)
    with path.open() as f:
        header = f.readline().strip().split(",")
    if exact_columns and header != trace_columns():
        exp = trace_columns()
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(header, exp)) if a != b][:5]
        raise TraceError(f"{path}: header differs from trace_columns() (len {len(header)} vs {len(exp)}; first diffs {diff})")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if arr.shape[1] != len(header):
        raise TraceError(f"{path}: {arr.shape[1]} values per row but {len(header)} header names")
    trace = {name: arr[:, k].astype(float) for k, name in enumerate(header)}
    validate(trace, exact_columns=exact_columns)
    return trace


def write_trace(trace: Mapping[str, np.ndarray], path: str | Path) -> Path:
    """Write a trace with exactly trace_columns() (used for synthetic and toy traces)."""
    validate(trace)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = trace_columns()
    arr = np.column_stack([np.asarray(trace[c], dtype=float) for c in cols])
    np.savetxt(path, arr, delimiter=",", header=",".join(cols), comments="", fmt="%.6f")
    return path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_path_for(trace_path: str | Path) -> Path | None:
    """meta.json next to trace.csv (simulator layout), or <stem>.meta.json."""
    p = Path(trace_path)
    for cand in (p.with_name("meta.json"), p.with_name(p.stem + ".meta.json")):
        if cand.exists():
            return cand
    return None


def read_meta(trace_path: str | Path) -> dict:
    mp = meta_path_for(trace_path)
    if mp is None:
        return {}
    with mp.open() as f:
        return json.load(f)


def config_dict(meta: Mapping) -> dict:
    """The ScenarioConfig as a dict, from meta['config'] (preferred) or the top level of meta."""
    cfg = meta.get("config") if isinstance(meta.get("config"), dict) else meta
    return dict(cfg or {})


def scenario_dict(cfg: ScenarioConfig) -> dict:
    return json.loads(json.dumps(asdict(cfg), default=str))


def read_events(trace_path: str | Path) -> list[dict]:
    p = Path(trace_path).with_name("events.jsonl")
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]
