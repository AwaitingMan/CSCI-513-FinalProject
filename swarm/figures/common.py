"""Shared pieces for the figure generators: slide style, CSV I/O, provenance sidecars, skip signal.

Provenance format is the one of swarm.experiments.plots.sidecar (`source_csv` + `csv_sha256`), so
scripts/verify_plan.py (S7) and the stats check read it the same way. Diagrams get `{"static": true}`.
Paths in sidecars are repo-relative when the file is inside the repo, absolute otherwise.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from swarm.experiments import plots as xplots  # noqa: E402
from swarm.formal import trace_io  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# per-figure CSVs go to <out>/csv/ (not "data/": the repo's .gitignore ignores every data/ directory, and the CSV
# must be committable next to the figure whose sidecar hashes it)
CSV_DIR = "csv"

# 16:9 slide at 150 dpi -> 2000 x 1125 px
SLIDE = (13.33, 7.5)
DPI = 150

# colour-blind-safe (Okabe-Ito)
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7",
     "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#666666", "black": "#000000"}
LEVEL_COLORS = {"none": C["green"], "low": C["orange"], "high": C["red"]}
METHOD_COLORS = {"tpe": C["blue"], "random": C["orange"]}


class Skip(Exception):
    """Input for a figure does not exist yet. The message says which file is missing."""


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],   # list -> per-glyph fallback (arrows, Greek)
        "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 18, "xtick.labelsize": 15,
        "ytick.labelsize": 15, "legend.fontsize": 14, "figure.titlesize": 22, "figure.titleweight": "bold",
        "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "lines.linewidth": 2.4, "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def rel(p: Path | str) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> Path:
    """Deterministic CSV (no timestamps), so an unchanged input gives an unchanged hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.6g}" if isinstance(v, float) else v) for v in r])
    return path


def read_csv(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def fnum(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def data_sidecar(png: Path, csv_path: Path, generator: str, inputs: Sequence[Path] = (), notes: str = "") -> Path:
    """swarm.experiments.plots.sidecar, with repo-relative paths and the logged inputs the CSV came from."""
    extra = {"figure": rel(png), "source_csv": rel(csv_path), "generator": generator,
             "inputs": [{"path": rel(p), "sha256": trace_io.sha256_file(p)} for p in inputs if Path(p).is_file()]}
    if notes:
        extra["notes"] = notes
    return xplots.sidecar(Path(png), Path(csv_path).resolve(), extra)


def static_sidecar(png: Path, generator: str, sources: Sequence[str], notes: str = "") -> Path:
    doc = {"figure": rel(png), "static": True, "generator": generator, "facts_from": list(sources),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if notes:
        doc["notes"] = notes
    p = Path(str(png) + ".json")
    p.write_text(json.dumps(doc, indent=1))
    return p


def save(fig, png: Path) -> Path:
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=DPI)
    plt.close(fig)
    return png


def footer(fig, text: str) -> None:
    fig.text(0.01, 0.012, text, fontsize=11, color=C["grey"], ha="left", va="bottom")


def first_existing(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def jload(p: Path) -> Mapping:
    return json.loads(Path(p).read_text())
