# Build plan (simple version)

Agreed with Hirak Desai on 2026-12-06. Goal: finish the whole project in one push, by Dec 7.
Detail behind every choice is in `docs/PLAN.md` and `docs/research/`.

## 1. What we are building

Three scout drones search a disaster area while a coordinator drone flies above them.

1. Each scout photographs the ground with a downward camera.
2. A real trained detector finds people in those photos.
3. The scout turns each detection into a map position with a confidence score (a "tag").
4. The coordinator merges duplicate tags, tracks which areas have been searched, and sends scouts to
   unsearched areas or to double-check uncertain tags.
5. If a scout dies or radio contact drops, the others take over its area.
6. Safety rules (keep apart, stay out of no-fly zones, finish on time, recover from failures) are
   written in Signal Temporal Logic (STL). Every run is checked against them, and a search algorithm
   actively tries to break them.

Everything runs in simulation, with open-source tools only.

## 2. How the environment is made

**We do not use Unity, Unreal Engine or Gazebo. We write our own small 2.5D simulator in Python.**

- **Ground:** a real aerial photo of a disaster zone, taken after Cyclone Gabrielle in New Zealand
  (2023), 10 cm per pixel, free to use (LINZ, CC BY 4.0). The map is this photo plus a height value
  per cell.
- **Drones:** points moving in 3D with realistic speed and acceleration limits, plus wind gusts.
  Scouts fly at 40 m; the coordinator flies higher.
- **Camera:** each scout "sees" the part of the photo under it, warped exactly as a real 1280 x 960
  downward camera would see it.
- **Victims:** real photos of people taken from drones (HERIDAL dataset), pasted into the ground image
  with matched colour, blur and shadow. Fake objects (debris, clothes) are pasted the same way, so the
  detector can't simply learn "pasted thing = person".
- **No-fly zones and obstacles:** polygons on the map.
- **Radio:** a model that drops and delays messages and has limited range.

Why this approach instead of a game engine (measured in the research phase, `docs/research/01-simulator.md`):

| Option | Why not |
|---|---|
| Unity / Unreal / AirSim | Not open source (the pitch says open-source only); heavy; slow to run hundreds of times |
| Gazebo + PX4 | About 1x real time with cameras and not repeatable run to run; we need hundreds of runs |
| Isaac Sim | Needs an NVIDIA GPU; the Mac doesn't have one |
| **Our 2.5D Python sim** | About 15x real time with cameras, about 1000x without; same seed gives an identical run |

**Blender:** optional, only for a prettier 3D replay in the video. It is skipped unless everything
else is finished.

## 3. What we use

| Job | Tool |
|---|---|
| Simulator, coordination, plots | Python 3.13, numpy, scipy, OpenCV, shapely, matplotlib |
| Person detector | YOLO11n (Ultralytics), trained by us on HERIDAL on the Mac (MPS GPU) |
| Running the detector in the sim | ONNX Runtime + sliced inference (SAHI) |
| STL checking | RTAMT (Python 3.12 environment) |
| Breaking the rules on purpose (falsification) | PSY-TaLiRo + Optuna (TPE optimiser), compared against random search |
| Dashboard | One offline HTML file built with Plotly |
| Slides | reveal.js (offline, in the browser) |
| Video | matplotlib frames + ffmpeg, Kokoro text-to-speech narration, captions |
| Report | Markdown or LaTeX, converted to PDF |

## 4. How the pieces fit

```
  Simulator ──camera frames──▶ Perception (detector + geotag) ──tags──▶ Radio model
     ▲                                                                     │
     │ waypoints / tasks                                                   ▼
     └──────────────────────────── Coordinator (merge tags, coverage, assign tasks, heartbeat)
  Simulator ──trace file (10 Hz)──▶ STL monitors ──robustness──▶ Dashboard / results / report
```

The perception code can never read the true victim positions; a test enforces this.

## 5. Build order

The steps below run as parallel tracks where possible. Claude coordinates; a specialist agent builds
each piece; the coordinator checks real outputs (images, traces, numbers) before committing.

| Step | What | Done when |
|---|---|---|
| 0 | Mac setup: Python environments, download HERIDAL (8.3 GB) and the LINZ photo | Environments import; data on disk |
| 1 | **Start detector training first** (it's the slowest step): prepare HERIDAL, 1-epoch timing run, then full YOLO11n training in the background | Training running |
| 2 | Shared data formats (`swarm/interfaces.py`): tag, task, telemetry, trace row | Reviewed by coordinator |
| 3 | Simulator: map, drones, camera, pasted victims, radio, fault injection, trace logging | 4 drones fly; same seed gives same trace; sample camera frames look right |
| 4 | Coordinator: tag merging, coverage map, area split, task assignment, heartbeat, collision avoidance | Full mission: coverage curve + victim list scored against truth |
| 5 | STL monitors on every trace | Robustness value per rule per run |
| 6 | Detector: evaluate once on the 101 HERIDAL test images, export to ONNX, plug into the sim | AP50 reported (target >= 0.50) + annotated images |
| 7 | Fix time limits on tuning seeds, then run the 45-run matrix on held-out seeds (3 map sizes x 3 failure levels x 5 seeds) | Results CSV + plots |
| 8 | Falsification: >= 200 runs per rule, optimiser vs random; replay any rule break | Falsification logs + replays |
| 9 | Dashboard from a real fault run | Screenshots |
| 10 | Slides, then video | Every slide screenshotted; 3-5 min 1080p MP4 checked |
| 11 | Report + `make check` (tests + a script that checks every number in the report against the results) | PDF <= 15 pages; `make check` passes |

Steps 2-5 don't need the detector: they use a stand-in detector model until step 6 is done, so they
run while training is in progress.

If time runs out, cut in this order: video first, then dashboard extras. Report and core results
always ship. Anything cut is reported honestly as missed.

## 6. Who does what

| Who | Does |
|---|---|
| Claude (local Mac session) | Coordinates and builds everything through specialist agents; verifies and commits |
| Hirak Desai | Runs the local session, keeps training running on the Mac, reviews results |
| Abhinav Vadhera | Available for review, report sections, or babysitting training |

## 7. Ground rules

- Targets in `docs/TARGETS.md` are fixed. A miss is reported, never hidden by changing the target.
- Tuning only on tuning seeds and train/val data; reported numbers only from held-out seeds and the
  HERIDAL test split, produced by scripts.
- Simulation results are always labelled as simulation.
- Every AI contribution is logged in `AI_LOG.md`.

## 8. Honest risks

- **Detector training is the bottleneck.** The download is 8.3 GB, and YOLO11n training is estimated
  at 1.5-5 h on the M4 Pro (no published benchmark; the timing run tells us). It must start first.
  If it fails, T-PER-2 is reported as missed and the sim uses the stand-in detector model.
- **Finishing everything in one day is very tight.** The order above puts the most valuable work
  first.
- **Running the detector on every frame may make the 45-run matrix slow** (target: under 3 h). The
  fixes are ONNX Runtime and running missions in parallel.

## 9. Team decisions (all confirmed 2026-12-06)

3 scouts + 1 coordinator; a killed scout lands; consumer-grade GPS noise; geotag error measured on
single sightings; 5 m victim match radius; falsification uses a measured detector model; train on the
Mac; AGPL-3.0 licence; RTAMT + PSY-TaLiRo. Details in `docs/PLAN.md` section 9.

## 10. Changes on 2026-12-05 (local build session)

1. **Simulator: our 2.5D Python sim stays.** Webots was considered as an open-source alternative;
   after the planning review (`docs/plan/BUILD_PLAN_EXPLAINER.pdf`) Hirak chose "Python sim, skip
   gate": no Webots trial.
2. **Schedule:** the gates G0 to G5 in `docs/plan/BUILD_PLAN_EXPLAINER.pdf` are the working schedule.
3. **Camera is a video stream:** each scout's camera produces frames at a fixed rate and every frame
   goes through the detector. 1 frame/s for the evaluation runs, 10 frames/s for the demo; one config
   value (`CameraSpec.rate_hz`), frozen at gate G3 before any held-out run.
4. **Victim crops are held out of training:** about 10% of HERIDAL trainval photos form a "crop pool"
   split that the detector never trains on; the simulator pastes people only from it
   (`training/heridal_prep.py --crop-frac 0.1`, `data/heridal_yolo/splits.json`).
5. **Environments:** Python 3.12 in two venvs: `.venv` (simulator, perception runtime, RTAMT,
   PSY-TaLiRo) and `.venv-train` (PyTorch MPS, Ultralytics, SAHI).
6. **Shared formats:** `swarm/interfaces.py`, owned by the coordinator agent.
7. **Requirements cut to the course (Hirak, 2026-12-05).** `docs/TARGETS.md` v2 keeps only course
   requirements (report by Dec 10 on the course template, recorded 10-minute presentation graded by
   `docs/course/presentation_rubric.pdf`, AI use declared, fair work split) and the pitch scope. All 26 v1
   pass/fail targets are gone: no Linux/4-core check, no runtime limit, no accuracy bars, no minimum run counts
   or falsification budgets, no dashboard, no separate explainer video, no 15-page limit. Results are measured
   and reported as they come out.
8. **Decisions closed by that change:** D1 (which machine) and D5 (pooling) no longer matter. D3 failure levels
   and D4 d_min use the proposed defaults. D6: the rubric forbids AI voices, so the team narrates the talk
   itself. D8: no page limit found; the rubric fixes a 10-minute talk.
9. **Presentation focus (from the rubric):** explain how, where and why formal reasoning was used (STL specs
   and robustness, falsification, control-barrier separation filter, Kalman/Mahalanobis tag fusion,
   geotag covariance propagation), what is novel, and why the problem is hard.
