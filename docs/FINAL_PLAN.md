# Final plan (2026-12-05, 20:30 PST)

Goal: the whole system runs on the Mac with one command, and the results, figures and demo video for
the recorded talk and the report come out of scripts. Requirements are only the course's
(`docs/TARGETS.md` v2). Decided items are not reopened.

## Where we are

| Done and verified | Still to do |
|---|---|
| Simulator, perception runtime, coordination, STL monitors, falsification harness, eval runner (158 tests) | Detector connected to sim missions |
| HERIDAL data prepped; 262 person + 200 distractor crops from held-out photos | Victim scoring per run |
| YOLO11n training running (ends about 01:40 Dec 6) | Detector test-split score |
| Coordination works in the sim under faults; all STL specs pass on a high-fault run | Evaluation runs, real-sim falsification, demo video, figures |

## The one command

```
make demo      # one mission with a scout failure, real detector, writes runs/demo/ incl. demo.mp4
make eval      # all evaluation runs -> results/matrix.csv + plots
make falsify   # real-sim falsification, TPE vs random -> results/falsification.csv
make figures   # every figure for slides and report, from the CSVs
```

## Steps

| # | Step | Who | Done when |
|---|---|---|---|
| 1 | Connect perception to sim missions: every camera frame goes through the ONNX detector, tags flow to the coordinator, each run writes `detections.jsonl` and `score.json` (victim recall, precision, duplicates, geotag error) | integration agent | a medium mission scores victims end to end |
| 2 | Demo video: map view with trails, coverage, tags vs truth and fault events, next to one scout's live camera feed with detection boxes; captions drawn into frames (no narration, the team narrates the talk) | demo agent | `make demo` writes `runs/demo/demo.mp4` |
| 3 | Real-sim falsification: no-frames mode with the stand-in detector, TPE vs random, 200 runs per spec, replay and explain every counterexample | falsification agent | `results/falsification.csv` + replays |
| 4 | Detector: pick threshold on val photos, score once on the 101 test photos (AP50, precision, recall), export ONNX | coordinator, after training | numbers + annotated test images |
| 5 | Swap the dev model for the trained one; choose detector mode (tiled or one pass) and sprite mode on tuning seeds; fit the stand-in detector and confidence calibration on tuning seeds | coordinator | choices recorded in config, config frozen |
| 6 | Evaluation: calibrate T_max on tuning seeds, then 3 map sizes x 3 failure levels x 5 held-out seeds with frames and the real detector | coordinator | `results/matrix.csv`, plots |
| 7 | Figures and slide outline built around the rubric: problem, why hard, what is new, where formal reasoning is used (STL robustness, falsification, CBF, Kalman/Mahalanobis fusion, geotag covariance), results, takeaways | coordinator | figures in `results/figures/`, outline in `docs/slides_outline.md` |
| 8 | Report draft on the course template, numbers tagged and checked against the CSVs | coordinator | `docs/report/report.md`, `make check` passes |

Steps 1 to 3 start now in parallel (training keeps the GPU; falsification uses 2 CPU processes so
training is not slowed). Step 4 starts when training ends. Steps 5 to 8 follow in order.

## Rules that stay

- Tune on tuning seeds and train/val only; report held-out seeds and the test split; label simulation
  numbers as simulation; no invented numbers.
- The coordinator checks every agent's real outputs before committing.
- The team records the talk in their own voices; GenAI use goes in `AI_LOG.md`.
