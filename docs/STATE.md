# Project state (for resuming in another session)

Last updated: 2026-12-06 (team decisions made, build plan agreed; no code yet), by the coordinating agent in the cloud session.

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

## Phase 2: build (not started as of 2026-12-06)

All team decisions are made (`docs/PLAN.md` section 9). The build runs in a local Claude Code session
on the Mac, in `~/Developer/USC/CSCI-513-FinalProject`, following `docs/BUILD_PLAN.md`.

## Next steps

1. Clone into `~/Developer/USC` on the Mac and start Claude Code there (`docs/HANDOFF.md` section 0).
2. Step 0-1 of `docs/BUILD_PLAN.md`: set up the environment, download HERIDAL, start YOLO11n training.
3. Steps 2-11 with the build agents (`docs/HANDOFF.md` section 6).

## Open questions for the team

- Exact presentation date.
- Source of the 15-page report limit (not found on the public course site).
