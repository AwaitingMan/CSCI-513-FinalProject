"""Report numbers computed from results CSVs: the expression language behind `<!--num:EXPR-->VALUE` tags.

EXPR is either a NAMED number (see NAMED below) or an aggregate over one CSV:

    AGG(COLUMN | FILTER, FILTER, ...)@SOURCE
    AGG(CONDITION | FILTER, ...)@SOURCE          for pct / frac / count_if

AGG       count, sum, mean, median, min, max, std (sample, ddof=1), pct (percent of rows where CONDITION holds),
          frac (same as a fraction), count_if (number of rows where CONDITION holds)
COLUMN    a CSV column name (count needs none: `count(| failure_level=none)`)
CONDITION COLUMN OP VALUE with OP in == != < <= > >=   e.g. `pct(rho_separation>0 | failure_level=high)`
FILTER    COLUMN=VALUE, COLUMN!=VALUE, or COLUMN=A/B/C (any of); values compare as numbers when both parse
@SOURCE   name of a CSV given to the checker (`--csv NAME=PATH`); default `matrix`
Rows with an empty cell in COLUMN are skipped by numeric aggregates (count still counts rows).
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from statistics import median, stdev
from typing import Callable

DEFAULT_SOURCE = "matrix"
AGGS = ("count", "sum", "mean", "median", "min", "max", "std", "pct", "frac", "count_if")
_EXPR = re.compile(r"^\s*(?P<agg>[a-z_]+)\((?P<body>[^()]*)\)\s*(?:@(?P<src>[A-Za-z0-9_\-]+))?\s*$")
_COND = re.compile(r"^\s*(?P<col>[A-Za-z0-9_]+)\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<val>[^\s]+)\s*$")


class ExprError(ValueError):
    pass


def _num(x):
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _match(cell: str, want: str) -> bool:
    a, b = _num(cell), _num(want)
    if a is not None and b is not None:
        return a == b
    return str(cell) == want


def apply_filters(rows: list[dict], filters: str) -> list[dict]:
    out = rows
    for f in [x.strip() for x in filters.split(",") if x.strip()]:
        if "!=" in f:
            col, val = (s.strip() for s in f.split("!=", 1))
            neg = True
        elif "=" in f:
            col, val = (s.strip() for s in f.split("=", 1))
            neg = False
        else:
            raise ExprError(f"bad filter {f!r}")
        if out and col not in out[0]:
            raise ExprError(f"unknown column {col!r} in filter")
        vals = val.split("/")
        out = [r for r in out if any(_match(r[col], v) for v in vals) != neg]
    return out


def _cond(row: dict, cond: str) -> bool:
    m = _COND.match(cond)
    if not m:
        raise ExprError(f"bad condition {cond!r}")
    col, op, val = m["col"], m["op"], m["val"]
    if col not in row:
        raise ExprError(f"unknown column {col!r}")
    a, b = _num(row[col]), _num(val)
    if a is None or b is None:
        if op not in ("==", "!="):
            return False
        return (str(row[col]) == val) == (op == "==")
    return {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]


def evaluate_aggregate(expr: str, sources: dict[str, list[dict]]) -> float:
    m = _EXPR.match(expr)
    if not m or m["agg"] not in AGGS:
        raise ExprError(f"cannot parse {expr!r}")
    src = m["src"] or DEFAULT_SOURCE
    if src not in sources:
        raise ExprError(f"unknown source @{src} (have {sorted(sources)})")
    rows = sources[src]
    target, _, filt = m["body"].partition("|")
    rows = apply_filters(rows, filt)
    target, agg = target.strip(), m["agg"]
    if agg == "count":
        if target:
            if rows and target not in rows[0]:
                raise ExprError(f"unknown column {target!r}")
            return float(sum(1 for r in rows if str(r[target]).strip() != ""))
        return float(len(rows))
    if agg in ("pct", "frac", "count_if"):
        if not rows:
            raise ExprError(f"{expr}: no rows after filtering")
        k = sum(1 for r in rows if _cond(r, target))
        return {"pct": 100.0 * k / len(rows), "frac": k / len(rows), "count_if": float(k)}[agg]
    if rows and target not in rows[0]:
        raise ExprError(f"unknown column {target!r}")
    vals = [v for v in (_num(r[target]) for r in rows) if v is not None and not math.isnan(v)]
    if not vals:
        raise ExprError(f"{expr}: no numeric values")
    if agg == "std":
        if len(vals) < 2:
            raise ExprError(f"{expr}: std needs >= 2 values")
        return float(stdev(vals))
    return float({"sum": sum, "mean": lambda v: sum(v) / len(v), "median": median, "min": min, "max": max}[agg](vals))


def _pooled_recall(sources):
    rows = apply_filters(sources[DEFAULT_SOURCE], "failure_level=none")
    m = [(_num(r["victim_matched"]), _num(r["victim_n_true"])) for r in rows]
    m = [(a, b) for a, b in m if a is not None and b is not None]
    if not m:
        raise ExprError("no victim scores in the results")
    return sum(a for a, _ in m) / sum(b for _, b in m)


def _pooled_false_rate(sources):
    rows = apply_filters(sources[DEFAULT_SOURCE], "failure_level=none")
    m = [(_num(r["victim_matched"]), _num(r["victim_n_reported"])) for r in rows]
    m = [(a, b) for a, b in m if a is not None and b is not None]
    if not m or sum(b for _, b in m) == 0:
        raise ExprError("no victim reports in the results")
    return 1.0 - sum(a for a, _ in m) / sum(b for _, b in m)


# Named numbers, one per target-level figure the report is likely to quote.
NAMED: dict[str, Callable[[dict], float]] = {
    "matrix.n_runs": lambda s: evaluate_aggregate("count()", s),
    "matrix.n_seeds": lambda s: float(len({r["seed"] for r in s[DEFAULT_SOURCE]})),
    "form2.pass_pct": lambda s: evaluate_aggregate("pct(t_form_2_pass==1)", s),
    "form2.separation_pass_pct": lambda s: evaluate_aggregate("pct(rho_separation>0)", s),
    "form2.nfz_pass_pct": lambda s: evaluate_aggregate("pct(rho_nfz>0)", s),
    "form2.min_rho_separation_m": lambda s: evaluate_aggregate("min(rho_separation)", s),
    "form2.min_rho_nfz_m": lambda s: evaluate_aggregate("min(rho_nfz)", s),
    "coord2.pass_pct": lambda s: evaluate_aggregate("pct(coverage_ok==1 | failure_level=none)", s),
    "fault2.pass_pct": lambda s: evaluate_aggregate("pct(coverage_ok==1 | failure_level=high)", s),
    "fault3.pass_pct": lambda s: evaluate_aggregate("pct(coverage_ok==1 | failure_level=low/high)", s),
    "fault1.reassign_pass_pct": lambda s: evaluate_aggregate("pct(rho_reassign>0 | failure_level=high)", s),
    "coord1.recall_pooled": _pooled_recall,
    "coord1.false_victim_rate_pooled": _pooled_false_rate,
}


def evaluate(expr: str, sources: dict[str, list[dict]]) -> float:
    e = expr.strip()
    if e in NAMED:
        if DEFAULT_SOURCE not in sources:
            raise ExprError(f"named number {e} needs source @{DEFAULT_SOURCE}")
        return float(NAMED[e](sources))
    return evaluate_aggregate(e, sources)
