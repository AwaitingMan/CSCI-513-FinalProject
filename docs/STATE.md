# Project state (for resuming in another session)

Last updated: 2026-12-05 19:30 PST (local build session: sim, perception, coordination, formal/eval built and verified; detector training running), by the coordinating agent.

## How to resume on a local machine

```bash
git clone https://github.com/hirak214/CSCI-513-FinalProject.git
cd CSCI-513-FinalProject
claude
```

Then follow `docs/HANDOFF.md` (complete handoff, written at the end of the research phase).

## Working rules (from the user)

- Claude acts as coordinator. Specialist subagents do the work and report only to the coordinator; they do not talk to each other.
- Targets in `docs/TARGETS.md` were locked before research. They are never lowered to match results; misses lead to change requests to the owning agent, or are reported honestly. Only the team can change a target, via its change log.
- The coordinator verifies every agent's work from real outputs (images, logs, metrics), not from the agent's summary.
- No invented facts or sources. Reuse existing open-source tools and data where they fit.
- Real-world validity matters: perception must be trained and tested on real aerial person / SAR data, not only simulated imagery.
- Every AI contribution is recorded in `AI_LOG.md` (course rule).

## Key dates

- Team presentation: before Dec 10, 2026 (exact date to be confirmed; the team did not present on Dec 1).
- Dec 10, 2026: hard deadline for the final report. Team aim: finish everything by Dec 7.

## Phase 1: research (done; plan in docs/PLAN.md)

| # | Area | Report | Status |
|---|---|---|---|
| 01 | Simulator platform (incl. macOS Apple Silicon support) | `docs/research/01-simulator.md` | done |
| 02 | Real aerial person / SAR datasets, detectors, training cost (CPU and Mac MPS) | `docs/research/02-perception-data.md` | done |
| 03 | Geotagging: pixel + camera model + drone pose to ground; tolerance table; tag fusion | `docs/research/03-geotagging.md` | done |
| 04 | Swarm coordination: roles, coverage, allocation, comms, failures, separation | `docs/research/04-coordination.md` | done |
| 05 | Formal methods: STL tools, specs, falsification, course alignment | `docs/research/05-formal.md` | done |
| 06 | Dashboard, slide deck, narrated video pipeline | `docs/research/06-dashboard-video.md` | done |
| 07 | Related work, course info, verified references | `docs/research/07-related-work.md`, `references.bib` | done |

Prototype code, result files and key plots from the research agents are in `spikes/` (see `spikes/README.md`).

## Phase 2: build (in progress, local Mac session, worktree branch `claude/project-decisions-review-97e3e6`)

Verified by the coordinator this session (commands rerun, outputs looked at):

| Area | Where | Evidence |
|---|---|---|
| Shared formats | `swarm/interfaces.py` | schema tests pass |
| Data | `data/` (git-ignored; symlink in worktrees) | HERIDAL 1,546 trainval / 101 test; splits val 95, croppool 104, train 786 labelled photos, test 101; 0 overlap. 11,603 train / 1,500 val tiles at 640 px. LINZ tiles 3512, 3513, 3612, 3613 (adjacency checked from GeoTIFF tiepoints) |
| Sim crops | `data/crops/person` (262), `data/crops/distractor` (200) | all from croppool photos, none from train/val/test; person-tight grabCut masks |
| Simulator | `swarm/sim` | one command runs 4 drones; trace sha256 identical across reruns and PYTHONHASHSEED; large map uses the real 2x2 mosaic |
| Perception runtime | `swarm/perception` | ONNX CPU detector (tiled ~100 ms/frame, one-pass ~53 ms, dev COCO model); geotag Monte Carlo 95.1% inside 95% ellipse, median 2.75 m (simulation) |
| Coordination | `swarm/coordination` | runs in the sim via `--controller swarm.coordination.sim_adapter:make_controller`; medium seed 2 high fault: kill 282.0 s, declared 285.0 s, coverage 1.0, all applicable STL specs pass |
| Formal / eval | `swarm/formal`, `swarm/experiments`, `Makefile` | RTAMT == numpy reference on every spec; report-number checker self-test passes; falsification so far on a TOY model only |
| Tests | `swarm/tests` | 159 passed |
| Detector training | `runs/heridal_y11n_t640` | YOLO11n, 640 tiles, 80 epochs, patience 15, started 18:25, ~5.3 min/epoch, expected done ~01:40 Dec 6. YOLO11s projected ~11 h, over the 8 h rule |

Requirements cut on 2026-12-05: `docs/TARGETS.md` v2 keeps only course requirements and the pitch scope (no Linux/Docker check, no accuracy bars, no run minimums, no dashboard or explainer video). Course documents: `docs/course/presentation_rubric.pdf`, `docs/course/final_report_template.pdf`.

Not done yet: perception not wired into sim missions (no victims scored in the sim); evaluation runs; real-sim falsification; HERIDAL test-split evaluation; slides and recorded 10-minute talk (students narrate; no AI voice); report.

## Next steps

1. When training ends: pick threshold on val photos (eval_person.py SAHI), then evaluate ONCE on the 101 test photos and report AP50, precision, recall. Export ONNX for the sim.
2. Wire perception into sim missions (`onnx_perception` in `swarm/coordination/sim_adapter.py`); add a look flush (`max_look_s`) to the tracker; fit the sensor model and confidence calibration on tuning seeds only.
3. Decide detector mode in the sim (tiled vs one-pass; baked vs sharp sprites) on tuning seeds, then freeze `camera.rate_hz`.
4. Set `frozen=true`, `make calibrate`, `make eval`, real-sim falsification.
5. Slides and the recorded talk, built around the rubric (formal reasoning, novelty, difficulty); then the report on the course template.

## Open questions for the team

- D7 teammate availability (the rubric says teams of five).
- Exact presentation date.
- Source of the 15-page report limit (not found on the public course site).
