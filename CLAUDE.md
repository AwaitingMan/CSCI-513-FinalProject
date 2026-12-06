# Project instructions for Claude

CSCI 513 (USC, Autonomous Cyber-Physical Systems) final project: heterogeneous UAV swarm for
simulated search and rescue. Team presentation before Dec 10, 2026 (exact date to be confirmed;
not Dec 1 as first scheduled); report hard deadline Dec 10, 2026, team aim: finish everything by Dec 7.
As of Dec 6 the build runs in a local Claude Code session on the Mac; see `docs/HANDOFF.md` section 0
and the build order in `docs/BUILD_PLAN.md`.

Start every session by reading, in order: `docs/BUILD_PLAN.md`, `docs/HANDOFF.md`, `docs/TARGETS.md`,
`docs/PLAN.md`.
Research behind every decision is in `docs/research/01` to `07`. Prototype code from the research
phase is in `spikes/` (reference only, not production code).

## How to work

- Claude acts as the **coordinator**. Specialist subagents build each area and report only to the
  coordinator; they do not talk to each other. Agent briefs are in `docs/HANDOFF.md` section 6.
- The coordinator verifies every agent's work from real outputs (images, traces, metrics JSON,
  logs) and reruns key commands before committing. Never accept a summary on its own.
- **Targets in `docs/TARGETS.md` are locked.** Never lower, reword or re-scope a target to make a
  result pass. A miss becomes a change request to the owning agent, or is reported honestly. Only a
  human team member can change a target, via the change log in that file.
- Tune only on tuning seeds and train/val splits. Reported numbers come from held-out seeds and the
  test split, produced by scripts, never typed by hand. Never pick a strategy per run after seeing
  results.
- No invented facts, numbers or references. Label claims as verified (ran it), sourced (URL) or
  uncertain. Reuse existing open-source tools and data where they fit.
- Real-world validity matters: perception is trained and tested on real aerial SAR imagery
  (HERIDAL). Simulation numbers are always labelled as simulation.
- Record every AI contribution in `AI_LOG.md` (course rule: AI use must be declared).
- Keep `docs/STATE.md` current at the end of each work session.

## Git

- Work on `main` in small, verified commits.
- Never commit datasets, model weights, venvs or large generated outputs (see `.gitignore`).
