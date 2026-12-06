# Heterogeneous UAV Swarm for Simulated Search and Rescue

CSCI 513 (Autonomous Cyber-Physical Systems), USC, Fall 2026.

Team: Hirak Desai, Jaanaki Dave, Abhinav Vadhera, Shubham Kulkarni, Skyler Wang.

Three scout drones search a simulated disaster area and use a person detector to tag victims with a
location and confidence score. A coordinator drone merges duplicate tags, tracks which area has been
covered, and assigns follow-up search or confirmation tasks. Safety and liveness requirements
(minimum separation, time to coverage, no-fly zones, recovery from comms loss or a scout failure)
are written in Signal Temporal Logic and tested by searching for violating scenarios. Simulation
only, open-source tools only.

## Repository

| Path | Contents |
|---|---|
| `docs/TARGETS.md` | Acceptance targets, fixed before any work started |
| `docs/BUILD_PLAN.md` | Simple build plan: environment, tools, build order (start here) |
| `docs/PLAN.md` | Detailed plan and team decisions |
| `docs/HANDOFF.md` | Current status, open decisions, setup steps and next steps |
| `docs/STATE.md` | Short running status |
| `docs/research/` | Research notes behind each decision, and `references.bib` |
| `spikes/` | Prototype code and results from the research phase (reference only) |
| `AI_LOG.md` | Record of AI tool use, as the course requires |

## Getting started

See `docs/HANDOFF.md`, section 5, for environment setup and data downloads. Datasets and model
weights are not stored in the repository.

## Data and licences

- Ground imagery: LINZ, Hawke's Bay Cyclone Gabrielle 0.1 m aerial photos (2023), CC BY 4.0.
- Person detection data: HERIDAL (reported as CC BY 3.0), downloaded separately.
