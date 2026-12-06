"""CLI: build every figure that has its inputs; skip (with the missing file named) the ones that do not.

    .venv/bin/python -m swarm.figures --out results/figures
    .venv/bin/python -m swarm.figures --out results/figures --only 03 04
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from swarm.figures import detector, diagrams, evaluation, falsification, geotag, traces
from swarm.figures.common import ROOT, Skip, rel


def registry(a) -> list[tuple[str, str, callable]]:
    return [
        ("01", "system architecture (static)", lambda o: diagrams.architecture(o)),
        ("02", "where formal reasoning is used (static)", lambda o: diagrams.formal_map(o)),
        ("03", "STL robustness over time", lambda o: traces.stl_robustness(o, Path(a.trace_run))),
        ("04", "fault timeline + coverage", lambda o: traces.fault_timeline(o, Path(a.fault_run))),
        ("05a", "geotag Monte Carlo consistency", lambda o: geotag.geotag_mc(o)),
        ("05b", "geotag error measured in sim runs", lambda o: geotag.geotag_measured(
            o, [Path(r) if Path(r).is_absolute() else ROOT / r for r in a.geotag_runs] if a.geotag_runs else None,
            "runs given with --geotag-runs" if a.geotag_runs else None)),
        ("06", "falsification TPE vs random", lambda o: falsification.falsification(o, Path(a.falsify_csv),
                                                                                    Path(a.falsify_runs))),
        ("07a", "detector precision-recall (HERIDAL test)", lambda o: detector.detector_pr(o, Path(a.test_eval),
                                                                                           Path(a.val_eval))),
        ("07b", "detector annotated examples", lambda o: detector.detector_examples(o, Path(a.test_eval))),
        ("08", "evaluation matrix: coverage, recall, precision", lambda o: evaluation.evaluation(
            o, Path(a.matrix), Path(a.matrix_runs))),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--only", nargs="*", help="figure ids to build (default: all)")
    ap.add_argument("--trace-run", default="runs/verify_coord_high", help="run dir with trace + robustness_signals")
    ap.add_argument("--fault-run", default="runs/verify_coord_high", help="run dir with a scout_fail event")
    ap.add_argument("--falsify-csv", default="results/falsification.csv")
    ap.add_argument("--falsify-runs", default="runs/falsify_real_postfix")
    ap.add_argument("--test-eval", default="runs/test_eval")
    ap.add_argument("--val-eval", default="runs/val_eval")
    ap.add_argument("--matrix", default="results/matrix.csv")
    ap.add_argument("--matrix-runs", default="runs/matrix")
    ap.add_argument("--geotag-runs", nargs="*", help="run dirs for 5b (default: matrix runs, else runs/verify/integ_a, "
                    "else runs/integration/* with the real detector)")
    a = ap.parse_args(argv)
    for k in ("trace_run", "fault_run", "falsify_csv", "falsify_runs", "test_eval", "val_eval", "matrix",
              "matrix_runs"):
        p = Path(getattr(a, k))
        setattr(a, k, str(p if p.is_absolute() else ROOT / p))
    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    made, skipped, failed = [], [], []
    for fid, name, fn in registry(a):
        if a.only and fid not in a.only and fid.rstrip("ab") not in a.only:
            continue
        try:
            for p in fn(out):
                made.append(p)
                print(f"OK    {fid:4s} {name}: {rel(p)}")
        except Skip as e:
            skipped.append(fid)
            print(f"SKIP  {fid:4s} {name}: {str(e).replace(str(ROOT) + '/', '')}")
        except Exception:                                    # report and continue with the other figures
            failed.append(fid)
            print(f"FAIL  {fid:4s} {name}:\n{traceback.format_exc()}")
    print(f"figures: {len(made)} written, {len(skipped)} skipped (inputs pending), {len(failed)} failed -> {rel(out)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
