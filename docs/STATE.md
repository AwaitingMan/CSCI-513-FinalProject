# Project state (for resuming in another session)

Last updated: 2026-10-31 (research done, plan written), by the coordinating agent in the cloud session.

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

- Dec 1, 2026: project presentations (course schedule, Fall 2026). Demo, deck and video must be ready.
- Dec 10, 2026: hard deadline for the final report.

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

## Next steps

1. Get the team's answers to the decisions in `docs/HANDOFF.md` section 4.
2. Set up the local environment (`docs/HANDOFF.md` section 5.1) and start Phase 2 with the agent briefs in section 6.

## Open questions for the team

- Fleet: the pitch says 3 scouts + 1 coordinator; a teammate described "1 head + 2 sub-drones". Which one?
- Which network domains to allow if datasets live on blocked hosts (e.g. huggingface.co, zenodo.org, Google Drive).
- Where heavy compute runs: the cloud container (4 CPU, no GPU) or the local MacBook Pro (M4 Pro, 48 GB).
- Source of the 15-page report limit (not found on the public course site).
