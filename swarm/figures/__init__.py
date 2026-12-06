"""Report and slide figures (stream S7). One function per figure; run all with

    .venv/bin/python -m swarm.figures --out results/figures        (or: make figures)

Every data figure first writes the small CSV it plots (results/figures/csv/*.csv) from logged outputs, then plots
only from that CSV, then writes a provenance sidecar <png>.json (`source_csv`, `csv_sha256`; the format of
swarm.experiments.plots.sidecar) so scripts/verify_plan.py S7 can reject a stale figure. Diagrams get
{"static": true}. A figure whose input does not exist yet is skipped with a message naming the missing file.
"""
