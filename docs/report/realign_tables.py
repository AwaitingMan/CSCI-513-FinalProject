"""Re-pad the grid tables in the report after `stats_check --fill` changed the width of tagged numbers.

    .venv/bin/python docs/report/realign_tables.py docs/report/report.md

Pandoc grid tables need every `|` to line up with the `+` of the separator lines. Filling a tag such as
<!--num:...-->0 with 300 makes that row two characters wider and pandoc then merges cells. This script rebuilds
each grid table from its cells, so run it after every fill. It changes only spacing and dashes, never text.

Assumptions (true for the tables in report.md): one text line per row, and a cell separator is a `|` with
whitespace on both sides. Tags inside tables therefore write their filter pipe without a space before it,
e.g. max(deadline_s| map_size=small), so that pipe is never mistaken for a cell border.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SEP = re.compile(r"^\+(?:[-=:]+\+)+\s*$")
CELL_BORDER = re.compile(r"\s+\|\s+")


def _cells(line: str) -> list[str]:
    inner = line.strip()
    assert inner.startswith("| ") and inner.endswith(" |"), line
    return [c.strip() for c in CELL_BORDER.split(inner[2:-2])]


def realign_block(lines: list[str]) -> list[str]:
    rows = [None if SEP.match(ln) else _cells(ln) for ln in lines]
    ncol = {len(r) for r in rows if r is not None}
    if len(ncol) != 1:
        raise SystemExit(f"grid table with uneven cell counts {sorted(ncol)}:\n" + "\n".join(lines))
    n = ncol.pop()
    w = [max(len(r[i]) for r in rows if r is not None) for i in range(n)]
    out = []
    for ln, r in zip(lines, rows):
        if r is None:
            ch = "=" if "=" in ln else "-"
            out.append("+" + "+".join(ch * (x + 2) for x in w) + "+")
        else:
            out.append("| " + " | ".join(c.ljust(x) for c, x in zip(r, w)) + " |")
    return out


def realign(text: str) -> str:
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if SEP.match(lines[i]):
            j = i
            while j < len(lines) and (SEP.match(lines[j]) or lines[j].lstrip().startswith("| ")):
                j += 1
            out += realign_block(lines[i:j])
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "docs/report/report.md")
    old = path.read_text()
    new = realign(old)
    if new != old:
        path.write_text(new)
    print(f"{path}: grid tables {'realigned' if new != old else 'already aligned'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
