r"""Stats check (T-EVAL-2): every tagged number and every figure in a report markdown is verified against results CSVs.

    .venv/bin/python -m swarm.experiments.stats_check docs/report/report.md --csv matrix=results/matrix.csv \
        --csv falsify=results/falsification.csv
    .venv/bin/python -m swarm.experiments.stats_check report.md --fill      # write computed values into the tags
    .venv/bin/python -m swarm.experiments.stats_check --format-help         # print this text

TAGGING FORMAT
==============
Every experiment number in the report is written with a tag, so `make check` can recompute it from the results
CSVs and fail on any mismatch. Nothing is typed by hand.

    <!--num:EXPR-->VALUE

VALUE  the number exactly as it should print, directly after the tag (no space). Its number of decimals is the
       rounding used by the check: 97.8 is compared with the computed value rounded to 1 decimal. No thousands
       separators. Units and % go after the value, outside the tag.
EXPR   a named number, or an aggregate over one CSV (full grammar: swarm.experiments.numbers):
           AGG(COLUMN | FILTER, FILTER, ...)@SOURCE
           AGG(CONDITION | FILTER, ...)@SOURCE          for pct, frac, count_if
       AGG count sum mean median min max std pct frac count_if; CONDITION = COLUMN OP VALUE (== != < <= > >=);
       FILTER = COLUMN=VALUE, COLUMN!=VALUE or COLUMN=A/B; @SOURCE = a --csv NAME (default: matrix).

Named numbers (from @matrix):
    matrix.n_runs, matrix.n_seeds
    form2.pass_pct                 % runs with separation and NFZ robustness > 0 (T-FORM-2)
    form2.separation_pass_pct, form2.nfz_pass_pct, form2.min_rho_separation_m, form2.min_rho_nfz_m
    coord2.pass_pct                % no-fault runs with coverage >= 0.95 by T_max (T-COORD-2)
    fault2.pass_pct                % high-fault runs with coverage >= 0.95 by 1.5 T_max (T-FAULT-2)
    fault3.pass_pct                % low+high runs with coverage >= 0.95 by 1.5 T_max (T-FAULT-3)
    fault1.reassign_pass_pct       % high-fault runs with reassignment robustness > 0 (T-FAULT-1)
    coord1.recall_pooled, coord1.false_victim_rate_pooled   pooled over no-fault runs (T-COORD-1; D5 pending)

Examples:
    Separation held in <!--num:form2.pass_pct-->100.0 % of the <!--num:matrix.n_runs-->45 runs.
    Small map, no faults: <!--num:mean(t95_s | map_size=small, failure_level=none)-->212.4 s to 95 % coverage.
    TPE falsified separation in <!--num:max(n_falsified | spec=separation, method=tpe)@falsify-->4 of 5 campaigns.
(@falsify = a falsification run's summary.csv, e.g. copied to results/falsification.csv.)

Workflow: write the sentence with a placeholder of the right precision (0.0), run with --fill to write the
computed values in, then `make check` verifies them.

FIGURES: every image ![alt](path) must exist and have a provenance sidecar path.json (written by
swarm.experiments.plots) whose csv_sha256 equals the current sha256 of one of the --csv files; a figure drawn from
an older CSV fails as stale. A figure not drawn from results (a diagram) is exempted by writing <!--fig:static-->
on the same line.

FAILS ON: a value that differs after rounding; an expression that cannot be computed (unknown column, no rows,
missing source); a tag without a value; a report with no tags; a missing figure; a figure without sidecar; a stale
figure. Decimal numbers outside tags are listed as a note (--strict-untagged makes them fail).
Exit status 0 only if every check passed.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from swarm.experiments import numbers
from swarm.formal import trace_io

TAG = re.compile(r"<!--\s*num:(?P<expr>.*?)\s*-->(?P<value>-?\d+(?:\.\d+)?)?")
IMG = re.compile(r"!\[[^\]]*\]\((?P<path>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
UNTAGGED_NUM = re.compile(r"(?<![\w.#/-])-?\d+\.\d+(?![\w.])")


def fmt_like(value: float, template: str) -> str:
    decimals = len(template.split(".")[1]) if "." in template else 0
    s = f"{value:.{decimals}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s


def parse_sources(specs: list[str]) -> dict[str, Path]:
    out = {}
    for s in specs:
        name, _, path = s.partition("=")
        if not path:
            raise SystemExit(f"--csv expects NAME=PATH, got {s!r}")
        out[name] = Path(path)
    return out


def check(report: Path, sources: dict[str, Path], *, fill: bool = False, allow_empty: bool = False) -> dict:
    text = report.read_text()
    data, problems, checked = {}, [], []
    for name, p in sources.items():
        if not p.exists():
            problems.append(f"source @{name}: {p} does not exist")
        else:
            data[name] = numbers.read_csv(p)
    hashes = {trace_io.sha256_file(p): name for name, p in sources.items() if p.exists()}

    def repl(m):
        expr, value = m["expr"], m["value"]
        line = text.count("\n", 0, m.start()) + 1
        try:
            v = numbers.evaluate(expr, data)
        except numbers.ExprError as e:
            problems.append(f"line {line}: <!--num:{expr}--> cannot be computed: {e}")
            return m.group(0)
        if value is None:
            if fill:
                problems.append(f"line {line}: <!--num:{expr}--> has no VALUE placeholder (write e.g. 0.00)")
            else:
                problems.append(f"line {line}: <!--num:{expr}--> is not followed by a number")
            return m.group(0)
        want = fmt_like(v, value)
        ok = want == value
        checked.append({"line": line, "expr": expr, "report": value, "computed": want, "exact": v, "ok": ok or fill})
        if not ok and not fill:
            problems.append(f"line {line}: <!--num:{expr}--> says {value}, CSV gives {want} ({v!r})")
        return f"<!--num:{expr}-->{want}" if fill else m.group(0)

    new_text = TAG.sub(repl, text)
    if fill and new_text != text:
        report.write_text(new_text)

    figures = []
    for i, line_txt in enumerate(text.splitlines(), start=1):
        for m in IMG.finditer(line_txt):
            fp = (report.parent / m["path"]).resolve() if not Path(m["path"]).is_absolute() else Path(m["path"])
            static = "<!--fig:static-->" in line_txt.replace(" ", "")
            rec = {"line": i, "path": str(fp), "static": static}
            if not fp.exists():
                problems.append(f"line {i}: figure {m['path']} does not exist")
                rec["ok"] = False
            elif static:
                rec["ok"] = True
            else:
                sc = Path(str(fp) + ".json")
                if not sc.exists():
                    problems.append(f"line {i}: figure {m['path']} has no provenance sidecar {sc.name} "
                                    "(regenerate it with swarm.experiments.plots, or mark <!--fig:static-->)")
                    rec["ok"] = False
                else:
                    import hashlib
                    import json
                    meta = json.loads(sc.read_text())
                    h = meta.get("csv_sha256")
                    rec["ok"] = h in hashes
                    rec["source"] = hashes.get(h)
                    if not rec["ok"] and meta.get("inputs"):
                        # swarm.figures sidecars: the figure's own CSV, derived from recorded inputs (e.g. matrix.csv).
                        # Accept only if that CSV still has the recorded sha256 and no recorded input that is present
                        # has changed. Inputs under git-ignored runs/ are absent on a fresh clone: not checkable there.
                        root = Path(__file__).resolve().parents[2]
                        sha = lambda p: hashlib.sha256((root / p).read_bytes()).hexdigest() if (root / p).exists() else None
                        stale = [x["path"] for x in meta["inputs"]
                                 if (root / x["path"]).exists() and sha(x["path"]) != x.get("sha256")]
                        src = meta.get("source_csv")
                        if src and sha(src) == h and not stale:
                            rec["ok"], rec["source"] = True, src
                        elif stale:
                            problems.append(f"line {i}: figure {m['path']} is stale: input(s) changed since it was drawn: "
                                            + ", ".join(stale[:3]) + (" ..." if len(stale) > 3 else ""))
                            rec["stale_reported"] = True
                    if not rec["ok"] and not rec.get("stale_reported"):
                        problems.append(f"line {i}: figure {m['path']} was drawn from a CSV that is not one of the "
                                        "current --csv files (stale figure: regenerate it)")
            figures.append(rec)

    if not checked and not allow_empty:
        problems.append("no <!--num:...--> tags found: nothing in the report is verified")
    untagged = []
    for i, line_txt in enumerate(TAG.sub("", text).splitlines(), start=1):
        if line_txt.lstrip().startswith(("#", "```", "|---")):
            continue
        untagged += [(i, x) for x in UNTAGGED_NUM.findall(re.sub(r"<!--.*?-->", "", line_txt))]
    return {"report": str(report), "checked": checked, "figures": figures, "problems": problems,
            "untagged_decimals": untagged, "ok": not problems}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", nargs="?")
    ap.add_argument("--format-help", action="store_true", help="print the tagging format and exit")
    ap.add_argument("--csv", action="append", default=[], help="NAME=PATH (repeatable); first named 'matrix' is default")
    ap.add_argument("--fill", action="store_true", help="write computed values into the tags, then report")
    ap.add_argument("--allow-empty", action="store_true")
    ap.add_argument("--strict-untagged", action="store_true", help="also fail on decimal numbers outside tags")
    a = ap.parse_args(argv)
    if a.format_help or not a.report:
        print(__doc__)
        return 0 if a.format_help else 2
    if not a.csv:
        a.csv = ["matrix=results/matrix.csv"]
    res = check(Path(a.report), parse_sources(a.csv), fill=a.fill, allow_empty=a.allow_empty)
    for c in res["checked"]:
        print(f"  {'OK  ' if c['ok'] else 'FAIL'} line {c['line']:4d}  {c['report']:>10s}  computed {c['computed']:>10s}  "
              f"<!--num:{c['expr']}-->")
    for f in res["figures"]:
        print(f"  {'OK  ' if f['ok'] else 'FAIL'} line {f['line']:4d}  figure {f['path']}"
              f"{' (static)' if f['static'] else ''}")
    if res["untagged_decimals"]:
        print(f"  note: {len(res['untagged_decimals'])} decimal number(s) outside tags, e.g. "
              f"{res['untagged_decimals'][:5]}")
        if a.strict_untagged:
            res["problems"].append("decimal numbers outside tags (--strict-untagged)")
    for p in res["problems"]:
        print("PROBLEM:", p)
    n_ok = sum(c["ok"] for c in res["checked"])
    print(f"stats check {'PASSED' if not res['problems'] else 'FAILED'}: {n_ok}/{len(res['checked'])} numbers, "
          f"{sum(f['ok'] for f in res['figures'])}/{len(res['figures'])} figures, {len(res['problems'])} problem(s)")
    return 0 if not res["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
