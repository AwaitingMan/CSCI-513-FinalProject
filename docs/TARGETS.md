# Acceptance targets (locked)

Version 1, locked 2026-10-31, before any research or code.

These are the bar the project is measured against. The rules:

1. A target is never lowered, reworded or re-scoped to make a result pass. If a target is missed, the
   coordinator sends a change request to the owning agent (code, model, parameters), and the miss is
   reported honestly if it still cannot be met.
2. Only the team (a human) can change a target. Every change is logged at the bottom of this file
   with date, old value, new value and reason.
3. Tuning happens on tuning seeds / training splits only. Every reported number comes from held-out
   seeds / test splits and is produced by a script from logged data, never typed by hand.
4. Source of scope: the registered pitch (3 scouts + 1 coordinator, simulation only, open-source tools).

## T-SIM: Simulation

| ID | Target | How it is verified |
|---|---|---|
| T-SIM-1 | One command launches a generated scenario: 3 scout drones + 1 coordinator drone take off and fly waypoints, headless, on CPU-only Linux (4 cores, no GPU). | Command run by coordinator; trace file + rendered frame/video produced. |
| T-SIM-2 | Scenario generator is parametric (map size, obstacle density, victim count, no-fly-zone count) and deterministic: same config + seed gives an identical trace. | Run twice, compare trace hashes. |
| T-SIM-3 | Scouts carry a simulated downward camera producing images (or an explicitly documented sensor model) that the perception stack consumes. | Saved sample frames from a mission. |
| T-SIM-4 | Evaluation mode is fast enough that the full evaluation matrix (T-EVAL-1) completes in under 3 hours wall-clock on this machine. | Timed matrix run. |

## T-PER: Perception and geotagging

| ID | Target | How it is verified |
|---|---|---|
| T-PER-1 | Person detection uses a real trained detector on images; it never reads ground-truth victim positions. | Code review + a test that the detector module has no access to ground truth. |
| T-PER-2 | Detector evaluated on the held-out test split of a real, public aerial person / SAR dataset: AP50 >= 0.50, with precision and recall reported. | Evaluation script output + per-image visual samples. |
| T-PER-3 | Geotags are computed from pixel coordinates + drone pose + camera model (not copied from truth). Median geotag error <= 3.0 m at nominal survey altitude in simulation, with pose noise enabled. | Script comparing geotags to truth across >= 3 held-out scenarios. |
| T-PER-4 | Every tag carries a confidence score in [0, 1] and an estimated location. | Schema test on logged tags. |

## T-COORD: Swarm coordination

| ID | Target | How it is verified |
|---|---|---|
| T-COORD-1 | Coordinator merges duplicate tags. Final victim list on no-fault held-out runs: victim recall >= 0.90 and false-victim rate <= 0.10. | Scoring script vs ground truth. |
| T-COORD-2 | Coverage of reachable cells (cells outside no-fly zones and obstacles) >= 95% within T_max on 100% of no-fault held-out runs. T_max is fixed per map size in the scenario config before evaluation. | Coverage time series from traces. |
| T-COORD-3 | Coordinator issues confirmation tasks for tags whose confidence is below threshold, and confirmation changes the tag state. | Log shows confirm tasks and resulting state change. |
| T-COORD-4 | All scout-to-coordinator messages pass through a comms channel model with configurable loss and delay. | Config sweep shows loss/delay take effect. |

## T-FAULT: Fault tolerance

| ID | Target | How it is verified |
|---|---|---|
| T-FAULT-1 | Scout failure is detected by heartbeat timeout and the failed scout's sector and pending tasks are reassigned within 10 s of simulated time after the timeout. | Event log timing across fault runs. |
| T-FAULT-2 | With one scout killed at a random time, reachable coverage still reaches >= 95% within 1.5 x T_max in >= 90% of held-out fault runs. | Evaluation matrix results. |
| T-FAULT-3 | With a coordinator comms blackout interval and packet loss up to 30%, the mission still completes (same coverage criterion as T-FAULT-2). | Evaluation matrix results. |

## T-FORM: Formal specification and falsification

| ID | Target | How it is verified |
|---|---|---|
| T-FORM-1 | Specs written in Signal Temporal Logic with an established open-source monitor: minimum separation, no-fly-zone compliance, coverage-by-deadline, and fault recovery. Each evaluated with a robustness value on every logged trace. | Spec file + monitor output per run. |
| T-FORM-2 | Minimum separation and no-fly-zone specs hold (robustness > 0) on 100% of evaluation-matrix runs. | Monitor results table. |
| T-FORM-3 | Falsification with a real search/optimization method over scenario and fault parameters, budget >= 200 simulations per spec. Any counterexample found is saved, replayable, and either fixed (then re-verified) or explained in the report. Specs are never weakened to remove a counterexample. | Falsification logs + replay of each counterexample. |

## T-EVAL: Evaluation

| ID | Target | How it is verified |
|---|---|---|
| T-EVAL-1 | Matrix: map size {small, medium, large} x failure level {none, low, high} x >= 5 held-out seeds (>= 45 runs). Records coverage time, victim recall/precision, geotag error, spec robustness. | Results CSV + generated plots. |
| T-EVAL-2 | A stats check script verifies every number and figure in the report against the results CSVs and fails on any mismatch. `make check` (unit tests + stats check) passes. | CI-style run by coordinator. |

## T-DEL: Deliverables

| ID | Target | How it is verified |
|---|---|---|
| T-DEL-1 | Final report <= 15 pages, PDF, following the skeleton: problem, related work, architecture, perception, coordination, formal specs and falsification, fault tolerance, evaluation, limitations, per-member contributions, AI-use declaration. | Page count + section check. |
| T-DEL-2 | Every reference in the report resolves (DOI or URL checked) and supports the claim it is cited for. No invented sources. | Link check + spot review. |
| T-DEL-3 | Interactive dashboard that replays any logged run: map, drone trails, coverage over time, tags vs ground truth, spec robustness over time, fault events. | Screenshots captured headlessly by coordinator. |
| T-DEL-4 | Browser-based presentation deck that works offline, with embedded demo media. | Screenshots of every slide. |
| T-DEL-5 | Narrated explainer video, 3 to 5 minutes, 1080p MP4, showing one full mission with an injected fault, with captions. | ffprobe metadata + sampled frames reviewed. |
| T-DEL-6 | Repo reproducible from a clean clone with documented commands; AI-use log maintained. | Fresh-clone run by coordinator. |

## Change log

| Date | Target | Old | New | Reason | Approved by |
|---|---|---|---|---|---|
