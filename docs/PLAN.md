# Build plan

> **2026-12-05:** the acceptance targets referenced below (T-SIM, T-PER, T-COORD, T-FAULT, T-FORM, T-EVAL,
> T-DEL) were removed. `docs/TARGETS.md` v2 now holds only course requirements and the pitch scope; its change log
> maps each old target. Agent briefs that build a dashboard, explainer video or Linux check are no longer needed.


Version 1, 2026-10-31. Written by the coordinating agent from the seven research reports in
`docs/research/`. Targets are in `docs/TARGETS.md` and are not changed by this plan.

Status labels: **Decided** (backed by research evidence, no team input needed), **Proposed**
(coordinator recommendation, needs a team yes/no, listed in section 9), **Open** (unknown).

## 1. Dates

| Date | What | Source |
|---|---|---|
| Dec 1, 2026 | Project presentations per course schedule; this team has not presented yet, its slot is before Dec 10 (exact date to be confirmed) | Course schedule, Fall 2026 (`07-related-work.md` §2); team, 2026-12-06 |
| Dec 10, 2026 | Hard deadline: final report | Course schedule and Piazza |

Internal schedule (original, superseded on 2026-12-06 by section 1.1 and `docs/BUILD_PLAN.md`;
nothing was built in November):

| Week | Goal | Exit check |
|---|---|---|
| Nov 1 to Nov 9 | Simulator core, coordination, detector training started, design system | One end-to-end mission runs with the real detector (M3) |
| Nov 10 to Nov 16 | STL monitors, falsification harness, dashboard | Robustness for all specs on every run; dashboard replays a real trace (M4) |
| Nov 17 to Nov 23 | Fault injection, T_max fixed on tuning seeds, evaluation matrix | Results CSV + plots from held-out seeds (M5) |
| Nov 24 to Nov 30 | Deck, video, presentation dry run | Video passes T-DEL-5 checks; deck screenshots reviewed |
| Dec 1 to Dec 9 | Report, reference link check, final `make check` | Submit Dec 9, one day early |

### 1.1 Revised plan (confirmed by Hirak Desai, 2026-12-06)

Nothing was built in November. The team chose the full plan, aiming to finish everything by Dec 7,
built in a local Claude Code session on the Mac. The step-by-step build order, tools and environment
are in `docs/BUILD_PLAN.md`. Targets in `TARGETS.md` are unchanged. The presentation slot is before
Dec 10 (exact date to be confirmed).

## 2. Simulator (Decided)

Source: `01-simulator.md`.

- **Eval mode: custom 2.5D Python simulator.** Four kinematic drones with acceleration limits and
  wind gusts; downward cameras rendered by exact homography from a real post-disaster orthophoto;
  real aerial person crops composited at known world positions.
  Measured: about 1000x real time without cameras, about 15x with three cameras, byte-identical
  traces for the same seed. Plain Python 3.13 + numpy + OpenCV; runs on Linux and macOS.
- **Demo mode:** the same simulator and traces, plus an optional Blender (`bpy`) 3D replay for the
  video. Not on the critical path.
- **Rejected, with measured reasons:** Gazebo + PX4 (about 1x real time with HD cameras, not
  deterministic, needed blocked model servers), gym-pybullet-drones (877 ms per camera frame,
  27 g Crazyflie scale), Isaac Sim (needs NVIDIA; runs on neither this container nor the Mac),
  Unity/Unreal/AirSim forks (not open source, conflicts with the pitch).
- **Ground imagery:** LINZ Cyclone Gabrielle 2023 post-event aerial photos, 0.1 m/px, CC BY 4.0
  (attribution line required). Downloadable from this container.
- **Map sizes:** small = part of one tile, medium = one tile (480 x 720 m), large = 2 x 2 tiles.
- **Camera (single spec, used by sim, geotagging and perception):** 1280 x 960 px, HFOV 62.4 deg
  (f = 1057 px), nadir, survey altitude 40 m. Ground sample distance 3.78 cm/px, footprint
  48 x 36 m. A 1.7 m person is about 45 px long, which matches the person sizes the detector is
  trained on (HERIDAL p10 to p90: 44 to 96 px). Frames triggered by survey geometry (along-track
  overlap), not a fixed rate.

### 2.1 Realism risk found during review (must be fixed in the build)

The spike's composited victims looked like dark blobs with halos, and the 10 cm orthophoto is
softer than the 3.8 cm camera, so pasted people are sharper than the ground. A detector could
learn "sharp object on blurry ground" instead of "person". Required mitigations:

1. Person crops come from nadir SAR imagery (HERIDAL train/val), never the T-PER-2 test split and
   never images the detector trained on (a separate crop pool split by image).
2. Appearance matching: colour transfer toward local background, sun-aligned soft shadow,
   blur-matching to the ground's effective resolution, then whole-frame camera blur, noise, JPEG.
3. Distractor crops (debris, clothing, objects) composited too, so false positives are realistic.
4. **Shortcut test:** run the detector on frames where person crops are replaced by distractor
   crops blended the same way. If the false-positive rate jumps, blending is the cue and the
   pipeline must be fixed.
5. The simulation agent first searches for a CC-licensed post-disaster orthophoto at 5 cm/px or
   finer that is reachable from this container; if one exists it replaces the 10 cm tiles.
6. Real-world perception performance is only ever reported from real images (T-PER-2). In-sim
   detection numbers are labelled as simulation results.

## 3. Perception (Decided, with team decisions in section 9)

Source: `02-perception-data.md`.

- **Dataset: HERIDAL** (real SAR aerial images, nadir, 40 to 65 m, official split 1,546
  train/val + 101 test images with 337 people). Reported license CC BY 3.0 by two sources; the
  original site's terms were not checkable. Full set (8.3 GB) is on `zenodo.org` record 5662351
  (blocked here). The 101-image test split was downloaded here and its MD5 matches.
- **Backup: VisDrone** person classes (downloadable; licence unclear, so no images committed).
- **Detector:** YOLO11s fine-tuned by us on HERIDAL train at 1024 px tiles; SAHI sliced inference;
  confidence threshold chosen on val, never test. Measured reference points on the 101 test images:
  stock YOLO11n gets AP50 0.20 even with slicing; a third-party HERIDAL-trained YOLO11s (Sightline)
  gets 0.86, but its author tuned with test scores in view, so it is a reference baseline only,
  not our T-PER-2 model.
- **Training compute:** this container cannot do it (about 150 h for YOLO11s at 1024). Mac M4 Pro
  estimate 15 to 50 h for YOLO11s, 1.5 to 5 h for YOLO11n (no published MPS benchmark; a 1-epoch
  timing run comes first). Known Ultralytics MPS issues are listed in `02-perception-data.md` §6.
- **Inference cost (risk for T-SIM-4):** about 3.8 s per 4000 x 3000 image with SAHI on 4 CPU
  cores. A 1280 x 960 sim frame is 1 to 2 slices, so roughly 0.3 to 0.6 s per frame (estimate).
  With about 725 frames per mission this is 4 to 7 min per mission and could exceed the 3 h matrix
  budget on this container. Mitigations to measure, in order: ONNX Runtime / OpenVINO on CPU,
  fewer frames via overlap tuning, parallel missions. The target is not changed.

## 4. Geotagging and tag fusion (Decided)

Source: `03-geotagging.md`.

- Pinhole model + pose (ENU world, FLU body, OpenCV camera frame); ray intersected with the
  simulator's heightmap (flat ground when the map has none). About 60 lines of numpy + scipy
  `Rotation`, cross-checked against OpenCV and `cameratransform` to about 1e-11.
- Per-scout frame merging, then on the coordinator: Mahalanobis gating (99%) + Hungarian
  assignment + Kalman position update; calibrated confidence accumulated as log-odds including
  negative evidence. Thresholds: confirmed >= 0.85, rejected <= 0.15, otherwise a confirmation
  revisit at 25 m by a different scout; final list = confidence >= 0.5.
- Tag message schema: `03-geotagging.md` §8 (adds covariance, hit counts, look/task id).
- Measured tolerance (single observation, median): at 40 m, consumer GNSS + 1/2 deg attitude
  2.71 m (passes T-PER-3 by 0.29 m); RTK 0.3 to 1.0 m. Fusion of 3 scouts: recall 0.968 and
  false-victim rate 0.024 under consumer GNSS (placeholder detector model).
- Noise is time-correlated per scout (PX4 SITL GPS model replicated), not white per frame.

## 5. Coordination (Decided, with team decisions in section 9)

Source: `04-coordination.md`.

- **Fleet:** 3 scouts + 1 coordinator; code supports N scouts. Evidence: losing one of 3 scouts
  still met the fault coverage target in 92 to 97% of runs; with 2 scouts only 40 to 54%.
- **Coordinator:** high-altitude relay + fusion + planning node; does not sweep. Range-limited
  links make comms loss physical (out of range, blackout, coordinator failure).
- **Coverage:** our own DARP-style balanced connected partition + boustrophedon sweep (existing
  DARP code is CC BY-NC, pins old numpy, crashes on enclosed pockets). Planner and coverage scorer
  share one `reachable_cells()` function.
- **Allocation:** Hungarian (`scipy.optimize.linear_sum_assignment`). Failure replanning uses one
  strategy fixed in advance (global replan). Choosing the better strategy per run after seeing
  results is not allowed.
- **Comms:** channel model with loss, delay and range; telemetry at 5 Hz doubles as heartbeat;
  3 s timeout; failure declared only when other scouts are still heard; scouts keep sweeping and
  buffer tags during blackout; a falsely declared scout can rejoin.
- **Separation:** altitude layering between coordinator and scouts; scouts share an altitude and
  run a control-barrier-function filter on local sensing. Known weakness: fails with 1 s stale
  neighbour data, which becomes a falsification scenario.
- **T_max:** set per map size as 1.1 x the slowest no-fault time on tuning seeds, re-measured in
  the real simulator, written into scenario configs before any held-out run.

## 6. Formal specification and falsification (Decided)

Source: `05-formal.md`.

- Monitor: RTAMT 0.4.10 (offline, on logged traces). Falsification: PSY-TaLiRo 3.2.0 with RTAMT,
  optimiser TPE (Optuna) or CMA-ES, always with a uniform-random baseline at the same budget.
  Both need Python 3.12 (RTAMT fails to import on 3.13); they run in their own venv and only read
  trace files, so the simulator stays on 3.13.
- Specs (RTAMT syntax in `05-formal.md` §4): pairwise min separation (6 pairs), NFZ signed
  distance, coverage >= 0.95 by T_max, scout-failure recovery (orphan age <= 10 s; coverage by
  1.5 x T_max), comms-loss recovery.
- Trace schema the simulator must log: `05-formal.md` §5 (10 Hz fixed step; separation and NFZ
  distance logged as closest approach over each step; timing requirements as age signals).
- Robustness reported per spec in its own units (m, s, fraction); never on one shared axis.
- Toy evidence: on a hard instance TPE found a violation in 19/20 runs, CMA-ES 18/20, random 4/20
  (200 simulations each). A real hazard was found: a reassigned scout flies into a silently
  drifting failed scout (team decision 2).

## 7. Dashboard, deck, video (Decided)

Source: `06-dashboard-video.md`.

- **Dashboard:** one self-contained offline HTML file generated from a trace by one command
  (bundled Plotly.js + about 150 lines of JS). Time slider, map + trails + coverage heatmap + tags
  vs truth + NFZ, per-spec robustness plots, fault event log. `window.seekTime(t)` for exact
  screenshots. Rerun is an optional debug tool only.
- **Deck:** reveal.js 6.0.2 (MIT) vendored into the repo; offline; embeds MP4 and the dashboard;
  headless PDF export with `pdfMaxPagesPerSlide: 1`.
- **Video:** matplotlib or dashboard frame capture into ffmpeg; narration with Kokoro-82M via
  `kokoro-onnx` (MIT library, Apache-2.0 weights, model from GitHub releases); SRT captions burned
  in and as a soft track; caption safe area reserved so captions never cover the UI. Rendered in
  the Linux container (Homebrew's default ffmpeg on macOS cannot burn captions).
- Review fixes carried over: captions overlapped the event log; robustness lines shared an axis.

## 8. Build team and architecture

### 8.1 Repo layout (Decided)

```
swarm/
  sim/          scenario generator, world/terrain, kinematics, camera renderer, compositor,
                comms channel, fault injector, trace logger
  perception/   detector wrapper (ONNX), SAHI slicing, geotag projection, per-scout tag merge
  coordination/ tag store + fusion, coverage map, partition planner, allocator, heartbeat,
                CBF separation filter
  formal/       RTAMT specs, monitor runner, falsification runner (Python 3.12 venv)
  experiments/  scenario configs (YAML), evaluation matrix runner, plots, stats check
  viz/          dashboard builder, video pipeline
training/       HERIDAL prep, training and evaluation scripts (run on the Mac)
deck/           reveal.js deck
report/         LaTeX or Markdown report source, references.bib
docs/           TARGETS, PLAN, STATE, research, design system
tests/          unit tests, determinism tests, ground-truth isolation test (T-PER-1)
```

Interfaces are plain dataclasses serialised as JSON. Schemas: Tag (`03-geotagging.md` §8), Task,
Telemetry, Heartbeat (`04-coordination.md` §4.2), trace and event log (`05-formal.md` §5),
dashboard input (`06-dashboard-video.md` §2.2, to be aligned to the trace schema). The simulation
agent publishes `swarm/interfaces.py` first; all other agents code against it.

### 8.2 Build agents (each reports only to the coordinator)

| Agent | Owns | First deliverable the coordinator verifies |
|---|---|---|
| Simulation | `swarm/sim`, `swarm/interfaces.py`, scenario configs | 4 drones fly a medium map headless; trace hash identical across two runs; camera frames with composited victims; shortcut test |
| Perception | `swarm/perception`, `training/` | HERIDAL prep + 1-epoch timing on the Mac; then T-PER-2 metrics on the test split with annotated images; geotag error plot from sim |
| Coordination (logic) | `swarm/coordination` | End-to-end mission: coverage curve, merged victim list scored vs truth, fault reassignment event log |
| Formal and evaluation | `swarm/formal`, `swarm/experiments` | Robustness JSON per run; falsification curves vs random baseline; results CSV; `make check` with stats check |
| Design | `docs/design/`, shared styles | Colour/typography tokens, figure style for matplotlib, architecture diagrams (SVG) used by dashboard, deck, report |
| Dashboard | `swarm/viz/dashboard` | Headless screenshots of a real trace at fixed times |
| UI / presentation | `deck/` | Screenshot of every slide; offline test; PDF export |
| Video | `swarm/viz/video` | ffprobe metadata + sampled frames + caption file |
| Report (later) | `report/` | PDF page count, section check, link-check list |

Order: Simulation, Perception and Design start first (interfaces and training are the long poles);
Coordination starts once `interfaces.py` exists; Formal once traces exist; Dashboard once a real
trace exists; UI and Video in the last two weeks.

### 8.3 How the coordinator verifies

- Every agent returns real outputs: images, traces, metrics JSON, logs, command lines. The
  coordinator opens them, reruns key commands, and checks numbers against targets.
- A miss produces a change request to the owning agent. Targets are never edited to match
  results. Tuning only on tuning seeds / train-val; held-out seeds and test split only for reported
  numbers.
- Each verified step is committed with an `AI_LOG.md` entry.

## 9. Team decisions

Decided 2026-12-06 (confirmed by Hirak Desai). Every recommendation below was accepted. Scenario
config defaults must use decisions 1 to 6.

| # | Decision | Outcome |
|---|---|---|
| 1 | Fleet size | **3 scouts + 1 coordinator** |
| 2 | Killed scout | **Lands and leaves the airspace**; silent drifting scout kept as a falsification scenario |
| 3 | Geotag noise | **Consumer GNSS** (2.12 m/axis, time-correlated) + 1 deg roll/pitch, 2 deg yaw, 0.5 m baro |
| 4 | T-PER-3 measured on | **Single-observation tags**; fused error also reported |
| 5 | Victim match radius (T-COORD-1) | **5 m** |
| 6 | Falsification sensor model | **Yes**, measured detector sensor model, documented; all perception numbers from the real detector |
| 7 | Where to train | **The Mac (MPS)**; YOLO11n given the time left |
| 8 | Licence | **Accept Ultralytics AGPL-3.0; repo licensed AGPL-3.0** |
| 9 | zenodo.org in the cloud environment | Moot: the build moved to the Mac, where nothing is blocked |
| 10 | Formal tool | **RTAMT + PSY-TaLiRo** |

Original recommendations as written on 2026-10-31:

| # | Decision | Recommendation |
|---|---|---|
| 1 | Fleet size | 3 scouts + 1 coordinator (registered pitch; 2 scouts fail the fault target in the spike) |
| 2 | What a killed scout does physically | Lands and leaves the airspace (default); "silent drifting scout" kept as a falsification scenario and reported |
| 3 | Geotag noise profile for evaluation | Consumer GNSS + 1 deg roll/pitch, 2 deg yaw (realistic, strict); RTK reported as an upgrade |
| 4 | T-PER-3 measured on | Single-observation tags (stricter); fused error also reported |
| 5 | Victim match radius for T-COORD-1 | 5 m, fixed now |
| 6 | Falsification runs use a measured detector sensor model instead of the full detector on every frame | Yes, documented; all perception numbers still come from the real detector |
| 7 | Where to train the detector | The Mac (MPS), or a USC GPU cluster if a teammate has access; not this container |
| 8 | Ultralytics AGPL-3.0 (weights included) | Accept and license the repo AGPL-3.0 (open source anyway); the alternative is YOLOX/MMDetection (Apache) at extra effort |
| 9 | Allow `zenodo.org` in this cloud environment | Yes, so HERIDAL crops and data prep can run here too |
| 10 | Which formal tool the course expects | Ask on Piazza; plan uses RTAMT + PSY-TaLiRo (open source; Breach needs MATLAB) |
