# Handoff: continue this project in a local session

> **2026-12-05:** the acceptance targets referenced below (T-SIM, T-PER, T-COORD, T-FAULT, T-FORM, T-EVAL,
> T-DEL) were removed. `docs/TARGETS.md` v2 now holds only course requirements and the pitch scope; its change log
> maps each old target. Agent briefs that build a dashboard, explainer video or Linux check are no longer needed.


Written 2026-10-31 by the coordinating agent of the cloud session, at the end of the research phase.
This file is self-contained: a new Claude session (or a teammate) should be able to continue from it
plus the files it points to.

## 0. Update 2026-12-06 (read first)

- Nothing was built between Oct 31 and Dec 6. The team has **not presented yet**; its slot is before
  Dec 10 (exact date to be confirmed). The report is due Dec 10.
- All decisions in section 4 are **decided** (every recommendation accepted, confirmed by Hirak
  Desai); see `docs/PLAN.md` section 9.
- Scope: the full plan, aiming to finish by Dec 7, built in a **local Claude Code session on the
  Mac**. The cloud session can't reach the Mac, and only the Mac can train the detector. The build
  order is in `docs/BUILD_PLAN.md` and supersedes the week table in section 5.2.
- Available people: Hirak Desai (lead), Abhinav Vadhera.

First message to Claude in the local session:

> Read CLAUDE.md, docs/BUILD_PLAN.md, docs/HANDOFF.md, docs/TARGETS.md and docs/PLAN.md. You are the
> coordinating agent. All team decisions are made. Start at step 0 of docs/BUILD_PLAN.md: set up the
> environment and start detector training first, then run the build agents in parallel.

## 1. Start here

```bash
cd ~/Developer/USC
git clone https://github.com/hirak214/CSCI-513-FinalProject.git
cd CSCI-513-FinalProject
claude
```

First message to Claude: use the one in section 0 (decisions are already made).

## 2. The project in one paragraph

Registered pitch (locked): three scout drones explore a simulated disaster map and use vision-based
person detection to tag victims with a confidence score and location; a coordinator drone merges
duplicate tags, tracks coverage and assigns search/confirmation tasks. Safety and liveness
requirements (minimum separation, time to coverage, no-fly-zone compliance, recovery from comms loss
or scout failure) are written in Signal Temporal Logic and falsification-tested, and the system is
evaluated across map sizes and failure rates. Simulation only, open-source tools only. Team: Hirak
Desai, Jaanaki Dave, Abhinav Vadhera, Shubham Kulkarni, Skyler Wang. Course: USC CSCI 513, Prof.
Jyotirmoy Deshmukh.

| Date | Event |
|---|---|
| Dec 1, 2026 | Project presentations (course schedule). This team has not presented yet; slot before Dec 10, date TBC (see section 0). |
| Dec 10, 2026 | Hard deadline, final report (aim to submit Dec 9). |

The course report template (from the course's public Google Doc): Intro, Background/Related Work,
Solution Overview, Methods ("highlight what's new"), Implementation, Results ("analysis and
discussion: this is important"), Conclusion. GenAI use is allowed but must be cited. The 15-page
limit comes from the team's handoff brief; no public source for it was found.

## 3. What exists now

| Path | What it is |
|---|---|
| `CLAUDE.md` | Working rules, auto-loaded by Claude Code |
| `docs/TARGETS.md` | Locked acceptance targets (written before any research). Never lowered. |
| `docs/PLAN.md` | Build plan: simulator, perception, geotagging, coordination, formal, viz, repo layout, build agents, schedule, decisions |
| `docs/research/01-simulator.md` | Simulator comparison with measured speeds; recommends custom 2.5D Python sim + real orthophoto + composited real person crops |
| `docs/research/02-perception-data.md` | Datasets, detectors, measured AP50 on HERIDAL test, training cost, exact Mac training commands (section 6) |
| `docs/research/03-geotagging.md` | Projection math, noise model with sources, tolerance tables, fusion pipeline, Tag schema (section 8) |
| `docs/research/04-coordination.md` | Coordinator role, partition planner, allocator, comms + heartbeat, collision avoidance, message schemas (section 4.2), architecture (section 8) |
| `docs/research/05-formal.md` | RTAMT + PSY-TaLiRo, spec formulas (section 4), trace signal schema (section 5), falsification campaign (section 8) |
| `docs/research/06-dashboard-video.md` | Dashboard, reveal.js deck, video + TTS pipeline, macOS notes (section 5) |
| `docs/research/07-related-work.md`, `references.bib` | 51 references found by search and cross-checked (no DOI API was reachable: link-check them on a normal network), closest work, course info |
| `spikes/` | Prototype code, result JSON/CSV and key plots from the research agents (see `spikes/README.md`) |
| `AI_LOG.md` | AI-use log (course requirement) |
| `docs/STATE.md` | Short running status; keep it updated |

Nothing in `swarm/` has been built yet. No dataset or model weight is in the repo.

## 4. Team decisions (decided 2026-12-06: all recommendations accepted)

From `docs/PLAN.md` section 9, which records the outcomes.

| # | Decision | Recommendation |
|---|---|---|
| 1 | Fleet size | 3 scouts + 1 coordinator (pitch; with 2 scouts only 40-54% of failure runs met the fault coverage target in the spike, vs 92-97% with 3). A teammate had described "1 head + 2 sub-drones". |
| 2 | What a killed scout does | Lands and leaves the airspace; "silent drifting scout" kept as a falsification scenario (the toy falsifier found a reassigned scout flying into it) |
| 3 | Geotag noise profile | Consumer GNSS (2.12 m/axis, time-correlated) + 1 deg roll/pitch, 2 deg yaw, 0.5 m baro: realistic and strict (2.71 m median at 40 m vs 3.0 m target) |
| 4 | T-PER-3 measured on | Single-observation tags (stricter); fused error also reported |
| 5 | Victim match radius (T-COORD-1) | 5 m, fixed before any evaluation |
| 6 | Falsification may use a measured detector sensor model instead of the full detector per frame | Yes, documented in the report; all perception numbers still come from the real detector |
| 7 | Where to train the detector | The Mac (MPS) or a USC GPU cluster if available |
| 8 | Ultralytics AGPL-3.0 (trained weights included) | Accept; license the repo AGPL-3.0. Alternative: YOLOX / MMDetection (Apache), more effort |
| 9 | Which formal tool the course expects | Ask on Piazza; plan uses RTAMT + PSY-TaLiRo (Breach needs MATLAB, not open source) |

When decided, record 1-6 in `docs/PLAN.md` and in the scenario config defaults. If a decision
changes how a target is measured, add a row to the change log in `docs/TARGETS.md` with the team
member who approved it.

## 5. Phase 2: build

### 5.1 Local environment (MacBook Pro M4 Pro, 48 GB)

On a normal network nothing is blocked, so zenodo.org, Hugging Face and arXiv all work locally.

```bash
brew install uv node
```

```bash
uv python install 3.13 3.12
```

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
```

```bash
uv pip install numpy scipy opencv-python-headless pillow tifffile imagecodecs pyyaml matplotlib shapely networkx pytest plotly onnxruntime
```

Separate environment for formal methods (RTAMT and PSY-TaLiRo do not import on Python 3.13):

```bash
uv venv --python 3.12 .venv-formal
```

```bash
VIRTUAL_ENV=.venv-formal uv pip install rtamt==0.4.10 psy-taliro==3.2.0 numpy scipy matplotlib cma optuna
```

Detector training environment (Python 3.12, PyTorch with MPS): follow `docs/research/02-perception-data.md`
section 6 exactly (HERIDAL download from zenodo.org record 5662351, 8.3 GB; `heridal_prep.py`
convert and tile; a 1-epoch timing run first; then the full run with `device=mps`). Watch for the
Ultralytics MPS issues listed there (memory growth, NaN loss); fall back to smaller batch,
`workers=2`, or CPU.

Ground imagery (CC BY 4.0, LINZ; attribution required in the report):

```bash
mkdir -p data/linz && curl -L -o data/linz/BJ39_1000_3512.tiff https://nz-imagery.s3.ap-southeast-2.amazonaws.com/hawkes-bay/hawkes-bay-cyclone-gabrielle_2023_0.1m/rgb/2193/BJ39_1000_3512.tiff
```

Video tooling: the final video assembly needs an ffmpeg with libass for burned-in captions. Homebrew's
default ffmpeg lacks it; use `brew install homebrew-ffmpeg/ffmpeg/ffmpeg` (after uninstalling core
ffmpeg) or render the final video on Linux. Kokoro TTS model files come from GitHub releases
(`docs/research/06-dashboard-video.md` section 4.3, with sha256). Present in Chrome (Safari untested).

### 5.2 Order of work

| Week | Goal | Agents |
|---|---|---|
| Nov 1-9 | `swarm/interfaces.py`; simulator core; detector timing run then training; design tokens | Simulation, Perception, Design |
| Nov 3-9 | Coordination on top of the sim; end-to-end mission (M3) | Coordination |
| Nov 10-16 | Monitors + falsification harness; dashboard on a real trace (M4) | Formal & evaluation, Dashboard |
| Nov 17-23 | Faults, T_max fixed on tuning seeds, evaluation matrix on held-out seeds (M5) | Formal & evaluation, Coordination |
| Nov 24-30 | Deck, video, dry run | UI/presentation, Video |
| Dec 1-9 | Report; reference link check; final `make check` | Report |

## 6. Build agent briefs

Each brief is the prompt for one subagent. Prepend the common preamble to each. Agents report only
to the coordinator.

### 6.0 Common preamble

> You are the {ROLE} agent for a USC CSCI 513 project (heterogeneous UAV swarm for simulated search
> and rescue). A coordinator agent manages you; you do not talk to other agents. Read CLAUDE.md,
> docs/TARGETS.md (locked targets; never weaken them), docs/PLAN.md, and the research reports named
> below. Code against `swarm/interfaces.py` (do not change it without asking the coordinator). Do
> not invent facts; label uncertain claims. Use the project venvs. Do not commit; the coordinator
> verifies and commits. Your final reply must list: what you built, exact commands to run it, test
> results, the metrics produced (with file paths), and absolute paths of images/videos for review.
> Report misses against targets honestly; never tune on held-out seeds or the test split.

### 6.1 Simulation agent

Reads: `01-simulator.md`, `05-formal.md` section 5, `04-coordination.md` section 4, `03-geotagging.md`
section 3, `spikes/simulator/sim25d.py`.
Builds `swarm/interfaces.py` (dataclasses for Tag, Task, Telemetry, Heartbeat, Event, ScenarioConfig,
trace row; schemas from the reports) first and hands it back for review, then `swarm/sim/`: scenario
generator (map size, obstacle density, victims, NFZs, seed; LINZ tiles), 2.5D kinematics with
acceleration limits and wind, camera (1280 x 960, HFOV 62.4 deg, 40 m, survey-geometry trigger),
compositor with appearance matching and distractors (PLAN section 2.1), comms channel (loss, delay,
range), fault injector (scout kill, blackout), trace logger (10 Hz, closest-approach separation and
NFZ distance, age signals, event log, metadata), ground-truth side channel the perception module
cannot read, and a `--no-frames` fast mode.
Deliverables to verify: T-SIM-1 (one command, 4 drones), T-SIM-2 (identical trace hash on rerun,
independent of PYTHONHASHSEED), T-SIM-3 (sample frames), timing for T-SIM-4, the shortcut test, and
a search for a CC-licensed post-disaster orthophoto at 5 cm/px or finer.

### 6.2 Perception agent

Reads: `02-perception-data.md`, `03-geotagging.md`, `spikes/perception/code/`, `spikes/geotag/`.
Builds `training/` (HERIDAL prep, training, evaluation) and `swarm/perception/` (ONNX detector
wrapper, SAHI slicing, geotag projection with heightmap ray cast, per-scout tag merge, calibrated
confidence). Person crops for the simulator come from HERIDAL train/val images that are held out of
detector training (split by image), never from the 101 test images.
Deliverables: 1-epoch MPS timing; T-PER-2 on the official 101-image test split, evaluated once with
the threshold chosen on val (AP50, precision, recall, annotated images); Sightline as a reference
baseline only; T-PER-1 isolation test; T-PER-3 and T-PER-4 on held-out sim scenarios; per-frame
inference time on the Mac and on CPU (ONNX Runtime) for the T-SIM-4 budget.

### 6.3 Coordination agent

Reads: `04-coordination.md`, `03-geotagging.md` sections 6-8, `spikes/coordination/src/`.
Builds `swarm/coordination/`: tag store with Mahalanobis gating + Hungarian + Kalman fusion and
log-odds confidence; coverage map sharing one `reachable_cells()` with the scorer; DARP-style
partition + boustrophedon; Hungarian allocator for search and confirm tasks; heartbeat (5 Hz, 3 s
timeout, failure declared only when other scouts are heard; false declarations can rejoin);
blackout behaviour; CBF separation filter; one failure replanning strategy fixed in advance.
Deliverables: end-to-end mission (M3) with coverage curve, merged victim list scored against truth
(T-COORD-1..4), and fault runs showing detection and reassignment timing (T-FAULT-1).

### 6.4 Formal and evaluation agent

Reads: `05-formal.md`, `spikes/formal/`. Uses `.venv-formal` (Python 3.12).
Builds `swarm/formal/` (RTAMT specs from section 4, monitor runner producing per-spec robustness JSON
and robustness signals) and `swarm/experiments/` (scenario configs, T_max calibration on tuning seeds
only, evaluation matrix 3 sizes x 3 failure levels x >= 5 held-out seeds, plots, results CSV,
`make check` with a stats check that compares every number in the report against the CSVs).
Falsification: PSY-TaLiRo + TPE/CMA-ES with a uniform-random baseline at the same budget, >= 200
simulations per spec; save, replay and fix or explain each counterexample (T-FORM-3). Specs are
never weakened.

### 6.5 Design agent

Builds `docs/design/`: colour and typography tokens (light and dark), a matplotlib style file used by
every plot, consistent drone/victim/NFZ symbols, and SVG architecture and data-flow diagrams used in
the dashboard, deck and report. Deliverable: a one-page style sheet image and the diagrams.

### 6.6 Dashboard agent

Reads: `06-dashboard-video.md` section 2, `spikes/viz/dashboard_static/`.
Builds `swarm/viz/dashboard/`: one command turns a real trace into a self-contained offline HTML
file (map, trails, coverage heatmap, tags vs truth, NFZ, one robustness plot per spec in its own
units, fault event log, time slider, `window.seekTime`). Deliverable: headless screenshots at fixed
times of a real fault run (T-DEL-3).

### 6.7 UI / presentation agent

Reads: `06-dashboard-video.md` section 3. Builds `deck/` with reveal.js 6.0.2 vendored, offline,
embedding the video and dashboard; PDF export with `pdfMaxPagesPerSlide: 1`. Deliverable: a
screenshot of every slide and an offline test (T-DEL-4). Content comes from verified results only.

### 6.8 Video agent

Reads: `06-dashboard-video.md` section 4, `spikes/viz/video/`, `spikes/viz/tts/`.
Builds `swarm/viz/video/`: script, Kokoro narration, SRT captions timed from clip lengths, burned-in
and soft captions with a reserved safe area, mission render plus dashboard capture. Deliverable: a 3
to 5 minute 1080p MP4 of one full mission with an injected fault, verified with ffprobe and sampled
frames (T-DEL-5). Disclose synthetic narration in the credits and AI log.

### 6.9 Report agent (from Nov 24)

Builds `report/` following the course template; every number generated from results CSVs and checked
by the stats check; references from `docs/research/references.bib`, each link checked on a normal
network (T-DEL-2); per-member contributions; AI-use declaration from `AI_LOG.md`; page count check
(T-DEL-1).

## 7. Coordinator verification checklist

Before marking anything done, the coordinator opens the evidence itself.

- [ ] T-SIM-1/2/3/4: run the launch command; compare trace hashes across two runs (and two
      PYTHONHASHSEED values); view sample frames; time the matrix
- [ ] Shortcut test passes (distractor crops do not raise the false-positive rate)
- [ ] T-PER-1: isolation test exists and passes
- [ ] T-PER-2: AP50 >= 0.50 on the 101 HERIDAL test images, threshold from val, evaluated once;
      annotated images reviewed
- [ ] T-PER-3/4: geotag error script on held-out scenarios; schema test on tags
- [ ] T-COORD-1..4: scoring script output on held-out runs; confirm-task log; loss/delay sweep
- [ ] T-FAULT-1..3: event log timings; coverage results from the matrix
- [ ] T-FORM-1..3: robustness JSON for every run; falsification curves vs random baseline;
      counterexamples replayed
- [ ] T-EVAL-1/2: results CSV from held-out seeds; `make check` passes
- [ ] T-DEL-1..6: page count; link check; dashboard and slide screenshots; ffprobe + frames; fresh
      clone reproduces
- [ ] `AI_LOG.md` and `docs/STATE.md` updated

## 8. Known issues and lessons from the research phase

- RTAMT and PSY-TaLiRo do not import on Python 3.13 (`typing.io`); use the 3.12 venv. RTAMT returns
  +inf for `prev` at t=0, so start event-triggered checks at 0.1 s (`05-formal.md`).
- Separation must be logged as closest approach within each step; plain 10 Hz sampling can
  overstate it by about 0.5 m.
- The CBF separation filter fails with 1 s stale neighbour data; ORCA deadlocks in symmetric swaps.
  Both are falsification scenarios.
- Heartbeat at 1 Hz with a 3 s timeout gave 147 false alarms per scout-hour at 30% loss; 5 Hz gave 0.
- One research script's output changed with Python's hash seed until fixed; test determinism across
  PYTHONHASHSEED values.
- Composited VisDrone crops looked like dark blobs with halos; use nadir HERIDAL crops with
  appearance matching (PLAN section 2.1).
- The third-party Sightline HERIDAL model (AP50 0.86 on test) was tuned with test scores in view:
  reference only. Loading third-party `.pt` files runs code; prefer ONNX exports or our own weights.
- Ultralytics MPS: memory growth, NaN loss, crash after epoch 1 are reported issues; resume with
  `yolo detect train resume model=.../last.pt`.
- The research agent's T_max analysis included a per-run "best of two strategies"; that is choosing
  with hindsight and must not be used. With the fixed global-replan strategy, 3 scouts and
  T_max = 1.1 x slowest nominal tuning run, 98.9% of fault runs passed in the spike.
- Robustness values have different units; plot each spec separately.
- Captions in the test video covered the dashboard's event log; reserve a caption safe area.
- References: none could be checked against a DOI service from the cloud container. Several entries
  lack DOIs or full author names (`07-related-work.md` section 5).
- Remote Control from the cloud session to the Mac did not work: the Mac listed folders but offered
  none to cloud sessions (likely the Claude app needed updating). A local session avoids this.
