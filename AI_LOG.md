# AI-use log

CSCI 513 allows AI tools if their use is declared and explained. This log records what AI agents
produced in this repo, so each team member can review and defend it.

| Date | Agent / role | What it produced | Reviewed by |
|---|---|---|---|
| 2026-10-31 | Coordinator (Claude Code) | `docs/TARGETS.md` acceptance targets, written before research or code | |
| 2026-10-31 | Research agents x7 (Claude Code subagents) | `docs/research/01` to `07` and `references.bib`: simulator, datasets/detectors, geotagging, coordination, formal methods, dashboard/video, related work. Hands-on spikes run in the cloud container; coordinator checked each report's images and metrics | |
| 2026-10-31 | Coordinator (Claude Code) | `docs/PLAN.md` build plan synthesised from the research reports | |
| 2026-10-31 | Coordinator (Claude Code) | `docs/HANDOFF.md`, `CLAUDE.md`, `.gitignore`, `spikes/` (research prototypes copied from the cloud session) | |
| 2026-12-06 | Coordinator (Claude Code, cloud) | Recorded team decisions (asked as multiple-choice questions, answered by Hirak Desai) in `docs/PLAN.md` §9 and `docs/HANDOFF.md`; wrote `docs/BUILD_PLAN.md` (simple build plan and order); updated `CLAUDE.md` and `docs/STATE.md` dates and status | |
| 2026-12-05 | Coordinator (Claude Code, local) | Walkthrough page `docs/walkthrough/`; planning agent (Claude Fable 5.2 subagent) wrote `docs/plan/BUILD_PLAN_EXPLAINER.html/.pdf` (independent build plan with gates G0-G5); `swarm/interfaces.py` + schema test; `training/heridal_prep.py` port with crop-pool split; HERIDAL prep and detector training runs; `docs/BUILD_PLAN.md` section 10 | |
| 2026-12-05 | Build agents x4 (Claude Code subagents: simulation, perception, coordination, formal/eval) | `swarm/sim`, `swarm/perception`, `training/extract_crops.py`, `swarm/coordination`, `swarm/formal`, `swarm/experiments`, `Makefile`; coordinator verifies outputs before commit | |
| 2026-12-05 | Coordinator (Claude Code, local) | At Hirak Desai's request: `docs/TARGETS.md` v2 (removed all 26 self-set v1 targets, kept course requirements and pitch scope, added the course presentation rubric and report template under `docs/course/`); removed the code checks that enforced the old minimums (held-out seed count, matrix shape, falsification budget warning); updated `CLAUDE.md`, `docs/BUILD_PLAN.md`, `docs/STATE.md`, banners in `docs/HANDOFF.md` and `docs/PLAN.md` | |
