# Final plan (2026-12-05, updated 21:10 PST)

Goal: the whole system runs on the Mac from the Makefile, and every result, figure, the demo clip, the
slides and the report come out of scripts. Requirements are only the course's (`docs/TARGETS.md` v2).

## How "done" is decided

One script decides, not judgment:

```
.venv/bin/python scripts/verify_plan.py           # every stream, DONE / NOT DONE with each check listed
.venv/bin/python scripts/verify_plan.py S4 S6     # selected streams
.venv/bin/python scripts/verify_plan.py --full    # also runs the full test suite and make check
```

A stream is DONE only when all of its checks pass. The checks test that outputs exist, are complete and
reproduce. They are not quality bars: a low score is reported, not hidden.

## Work streams (run in parallel, one agent each, separate files)

| ID | Stream | Owner | Files it owns | Done when (checked by `verify_plan.py`) | Can start |
|---|---|---|---|---|---|
| S1 | Detector in sim missions | integration agent | `swarm/coordination/sim_adapter.py`, `swarm/perception/tracker.py`, `swarm/sim/run.py`, `swarm/experiments/score.py` | two runs `runs/verify/integ_a`, `integ_b` (small, high fault, detector on) have `score.json` with recall, precision, false-victim rate, matches, geotag error; detections from all 3 scouts; `tags.jsonl`; identical trace and score across the two runs | now (running) |
| S2 | Demo video | demo agent | `swarm/demo/`, Makefile `demo` | `runs/demo/demo.mp4` is H.264, 1920x1080, 60-120 s; at least 3 stills; the demo run used the detector | now (running) |
| S3 | Real-sim falsification | falsification agent | `swarm/formal/`, `results/falsification*` | `results/falsification.csv`: every spec has TPE and random rows, budget 200, 3 campaigns; summary names the real-sim adapter and diagnoses every falsified spec | now (running) |
| S4 | Detector trained and scored | coordinator | `training/`, `runs/heridal_*`, `data/weights/` | training log finished; val picks the threshold; test eval on exactly the 101 test photos at that threshold; ONNX export loads | when training ends (~01:40) |
| S5 | Perception settings frozen | calibration agent (fit code) + coordinator (choice) | `swarm/experiments/fit_perception.py`, `swarm/experiments/fitted/`, `[perception]` in `config.toml` | config frozen with date; detector mode, sprite mode, model + sha256, threshold, camera rate recorded; confidence model and stand-in detector fitted on tuning seeds only | code now; fit after S1 + S4 |
| S6 | Evaluation matrix | coordinator | `results/matrix.csv`, `results/plots/` | `t_max.json` covers all map sizes; one row per held-out run (3 sizes x 3 failure levels x 5 seeds = 45); victim_recall and victim_precision filled (not NaN); plots exist | after S5 |
| S7 | Figures | figures agent | `swarm/figures/`, `results/figures/`, Makefile `figures` | at least 6 figures; each has a `<png>.json` sidecar (format of `swarm/experiments/plots.py`: `source_csv`, `csv_sha256`) matching the current CSV, or `"static": true` for diagrams | now (uses existing outputs; refreshed after S6) |
| S8 | Slides and talk outline | slides agent | `docs/slides/` | `docs/slides/deck.pptx` and `outline.md` covering motivation, problem definition, solution approach, results, challenges, novelty, formal reasoning | now (numbers filled after S6) |
| S9 | Report | report agent | `docs/report/` | report has every course-template section, an AI-use declaration, tagged numbers, and `make report-check` passes | now (numbers filled after S6) |
| S10 | Whole system | coordinator | none | full test suite passes and `make check` exits 0 | last |

## The commands at the end

```
make demo      # one mission with a scout failure and the real detector -> runs/demo/demo.mp4
make eval      # held-out evaluation -> results/matrix.csv + plots
make falsify   # real-sim falsification -> results/falsification.csv
make figures   # every figure -> results/figures/
make check     # tests + monitors + report numbers vs CSVs
```

## Rules that stay

- Tune on tuning seeds and train/val only; report held-out seeds and the test split; label simulation
  numbers as simulation; no invented numbers.
- The coordinator reruns each stream's check and looks at its real outputs before committing.
- The team records the talk in their own voices; GenAI use goes in `AI_LOG.md`.
