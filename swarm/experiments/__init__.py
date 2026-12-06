"""Evaluation matrix (T-EVAL-1), T_max calibration, results CSV, plots, dashboard and the report stats check (T-EVAL-2).

Modules:
  config       config.toml loader: seed splits (asserted disjoint), failure-level presets, ScenarioConfig per run
  calibrate    T_max per map size from tuning seeds only        (python -m swarm.experiments.calibrate)
  metrics      one results row per run from trace + robustness.json + score.json
  runner       run (or ingest) the matrix, write the results CSV (python -m swarm.experiments.runner)
  plots        coverage curves and robustness distributions (PNG + provenance sidecar)
  dashboard    offline Plotly HTML of the results
  numbers      named report numbers computed from the results CSVs
  stats_check  verify every tagged number and figure in a report markdown (python -m swarm.experiments.stats_check)
  selftest     synthetic end-to-end run used by `make check` before the simulator exists
"""
