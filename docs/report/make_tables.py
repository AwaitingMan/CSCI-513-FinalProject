"""Expand the results-table markers in the report into pandoc grid tables of num-tags (values filled later).

    .venv/bin/python docs/report/make_tables.py docs/report/report.md

A line that is exactly @@TABLE_COVERAGE@@, @@TABLE_VICTIMS@@, @@TABLE_STL@@ or @@TABLE_FALSIFY@@ is replaced by
the table. Every cell is a tag over results/matrix.csv (default source) or results/falsification.csv (@falsify);
placeholders are 0 / 0.0 / 0.00 / 0.000 and are filled by `stats_check --fill`, never by hand. Grid tables are
used because tags contain '|', which breaks pipe tables; the filter pipe is written without a space before it so
docs/report/realign_tables.py can tell it apart from a cell border. Run realign_tables.py after every fill.
"""
from __future__ import annotations

import sys
from pathlib import Path

def T(expr, ph): return f"<!--num:{expr}-->{ph}"

def grid(header, rows, align=None):
    cols = list(zip(*([header] + rows)))
    w = [max(len(c) for c in col) for col in cols]
    sep = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    hsep = "+" + "+".join("=" * (x + 2) for x in w) + "+"
    line = lambda r: "| " + " | ".join(c.ljust(x) for c, x in zip(r, w)) + " |"
    out = [sep, line(header), hsep]
    for r in rows: out += [line(r), sep]
    return "\n".join(out)

SIZES, LEVELS = ["small", "medium", "large"], ["none", "low", "high"]
tables = {}
rows = []
for s in SIZES:
    for l in LEVELS:
        f = f"map_size={s}, failure_level={l}"
        rows.append([s, l, T(f"count(| {f})", "0"), T(f"max(deadline_s| {f})", "0"),
                     T(f"mean(cov_at_deadline| {f})", "0.000"), T(f"min(cov_at_deadline| {f})", "0.000"),
                     T(f"pct(coverage_ok==1| {f})", "0.0")])
tables["COVERAGE"] = grid(["Map", "Faults", "Runs", "Deadline (s)", "Mean cov. at deadline",
                           "Min cov. at deadline", "Runs with cov. >= 0.95 (%)"], rows)
rows = []
for lab, f in [("faults: none", "failure_level=none"), ("faults: low", "failure_level=low"),
               ("faults: high", "failure_level=high"), ("map: small", "map_size=small"),
               ("map: medium", "map_size=medium"), ("map: large", "map_size=large")]:
    rows.append([lab, T(f"sum(victim_n_true| {f})", "0"), T(f"sum(victim_n_reported| {f})", "0"),
                 T(f"sum(victim_matched| {f})", "0"), T(f"mean(victim_recall| {f})", "0.00"),
                 T(f"mean(victim_precision| {f})", "0.00"), T(f"median(geotag_err_median_m| {f})", "0.00")])
tables["VICTIMS"] = grid(["Group", "True victims", "Reported", "Matched", "Mean recall", "Mean precision",
                          "Median geotag error (m)"], rows)
STL = [("separation", ""), ("nfz", ""), ("coverage_tmax", "failure_level=none"),
       ("coverage_fault", "failure_level=low/high"), ("reassign", "failure_level=high"),
       ("reassign_event", "failure_level=high"), ("detection", "failure_level=high"),
       ("comms_recovery", "failure_level=low/high"), ("no_false_failure", "")]
rows = []
for sp, f in STL:
    fb = f"| {f}" if f else ""
    rows.append([sp, f or "all runs", T(f"count(|{' ' + f if f else ''})", "0"), T(f"pct(rho_{sp}>0{fb})", "0.0"),
                 T(f"count_if(status_{sp}==vacuous{fb})", "0"), T(f"min(rho_{sp}{fb})", "0.000")])
tables["STL"] = grid(["Specification", "Runs used", "Runs", "rho > 0 (%)", "Vacuous runs", "Min rho"], rows)
FSPECS = ["separation", "nfz", "coverage_fault", "reassign", "detection", "comms_recovery", "no_false_failure"]
rows = []
for sp in FSPECS:
    r = [sp]
    for m in ["tpe", "random"]:
        f = f"spec={sp}, method={m}"
        r += [T(f"max(n_falsified| {f})@falsify", "0") + " / " + T(f"max(n_campaigns| {f})@falsify", "0"),
              T(f"min(min_best_robustness| {f})@falsify", "0.000")]
    rows.append(r)
tables["FALSIFY"] = grid(["Specification", "TPE: falsified / campaigns", "TPE: min best rho",
                          "Random: falsified / campaigns", "Random: min best rho"], rows)


def expand(text: str) -> str:
    out = []
    for line in text.split("\n"):
        key = line.strip()
        if key.startswith("@@TABLE_") and key.endswith("@@") and key[8:-2] in tables:
            out.append(tables[key[8:-2]])
        else:
            out.append(line)
    return "\n".join(out)


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "docs/report/report.md")
    old = path.read_text()
    new = expand(old)
    if new != old:
        path.write_text(new)
    print(f"{path}: {'tables expanded' if new != old else 'no table markers left'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
