# swarm/coordination

Coordination for the heterogeneous UAV swarm: tag fusion, coverage planning, task allocation, failure
handling and collision avoidance. It is coded against `swarm/interfaces.py` (unchanged) and plugs into the
simulator via `swarm/sim/brain.py`. Research behind the design: `docs/research/04-coordination.md`
(coordination), `03-geotagging.md` section 6.2 (fusion), `05-formal.md` (trace signals).

## Run it

```
# real simulator, no rendering (fast); no perception wired -> no tags (coverage / faults / separation / NFZ)
.venv/bin/python -m swarm.sim.run --seed 0 --size medium --no-frames \
    --controller swarm.coordination.sim_adapter:make_controller --fault-level high --out runs/coord_demo

# tests: unit + end-to-end harness + real-simulator integration (about 1 min)
.venv/bin/python -m pytest swarm/tests/test_coord_units.py swarm/tests/test_coord_mission.py swarm/tests/test_coord_sim_adapter.py -q

# harness artifacts: coverage curve, mission map, events, metrics.json (about 4 min)
.venv/bin/python -m swarm.tests.test_coord_mission --out swarm/coordination/harness_out --extra --heldout 100-109
```

## Modules

| File | What it does |
|---|---|
| `gridmap.py` | `GridMap.from_public(PublicScenario)`. **reach** = `swarm.sim.scenario.reachable_cells` (the one coverage denominator); **fly** = reach cells whose centre is >= 17 m from every NFZ polygon (15 m margin + 2 m allowance); **coverable** = reach cells within 15 m of a fly cell; BFS tools. |
| `coverage.py` | Coordinator coverage map: a reach cell is marked when its centre is within `cover_r_m` = 15 m of a telemetry position, or of the segment between two consecutive positions, at survey altitude +-5 m. |
| `planner.py` | Balanced geodesic partition (DARP-style additive weights), greedy visit-cell cover with 30 m lanes, boustrophedon order, NFZ-safe transits over fly cells, cost-balanced outer loop, the one replanning strategy. |
| `allocator.py` | Hungarian assignment (scipy) for confirm tasks; cost = 2 x geodesic distance / cruise + hover (+ penalty if the scout already saw the target). |
| `tagstore.py` | Tag fusion: dedup by `tag_id`, Mahalanobis gate (chi2 99 %), Hungarian association, GPS-bias-aware Kalman fusion, log-odds confidence, TENTATIVE / CONFIRMED / REJECTED. |
| `heartbeat.py` | Telemetry at 5 Hz doubles as heartbeat; 3 s timeout; full-blackout rule; rejoin. |
| `cbf.py` | Control-barrier-function separation filter (3D, each drone takes full responsibility, brake if infeasible). |
| `motion.py` | Waypoint follower with corner slow-down (desired velocity before the CBF). |
| `controller.py` | `CoordinatorController` and `ScoutController`: the per-tick logic. |
| `sim_adapter.py` | The simulator brain: `make_controller(public)`, `trace_signals()`, `done()`, optional `onnx_perception(model_path)`. |
| `scoring.py` | Victim scoring: greedy one-to-one matching within 5 m (team decision): recall, precision, false-victim rate, duplicates. |
| `params.py` | Every knob, tagged DECISION (fixed by the team or coordinator) or TUNE (tuning seeds only). |

## Per-tick contract

```python
CoordinatorController(cfg, grid, scout_starts, coord_start, params, scout_ids)
    .step(t, inbox: [msg], own_pos, neighbours=[(rel_pos, vel)]) -> ControlOutput
ScoutController(drone_id, grid, params, start_xyz)
    .step(t, est_pos, est_vel, inbox: [msg], new_tags: [Tag], neighbours) -> ControlOutput
ControlOutput(velocity=(vx, vy, vz) CBF-filtered, messages=[Outbound(dst, msg)], events=[Event], status)
```

There is no wall clock and no ground truth. Drones exchange information only through `messages`. Each tick
the simulator adapter does the following:

- It maps `Observation.inbox` to `inbox`, `neighbors` to `(rel, own_vel + dv)`, and `messages` to `Command.outbox`.
- It sends `velocity` every tick.
- On a drone's first tick on the ground it also sends one waypoint above the pad. The simulator applies
  velocity overrides only in FLYING mode, and this waypoint switches the drone from GROUND to FLYING.

`trace_signals()` reports four signals:

- `fault_det`: latch, 1 from the first heartbeat timeout.
- `orphans`: search or confirm tasks still held by a declared-failed scout.
- `orphan_age`: age of the oldest orphan.
- `declared_failed_<id>`.

`done()` returns true 5 s after the coordinator's `mission_complete`.

## Coverage definition

The scorer uses the simulator's definition (PLAN section 5, `swarm/sim/README.md`): a cell is covered when
its centre falls inside the TRUE footprint of a frame from a live scout. The denominator is the set of
reachable cells. The coordinator does not know true footprints, so it keeps a conservative estimate:

- It uses a 15 m radius. Half the footprint's short side at 40 m is 18.2 m; 15 m leaves about 3 m for GNSS
  error.
- The planner assumes the same 15 m radius. With 10 m cells, each visited cell images a 3 x 3 block, so lanes
  3 cells (30 m) apart tile the map. The footprint is 48.4 m across track, so neighbouring lanes overlap by
  18 m.
- Reachable cells that are not coverable (no flyable cell within 15 m) stay in the denominator. They are
  reported as `n_reach_not_coverable` in the initial plan info: 0 to 4 cells on simulator tuning maps.

## NFZ margin (coordinator requirement: 15 m)

All planned waypoints are centres of fly cells, or points checked by `GridMap.safe_point`. Consecutive
waypoints join 4-adjacent fly-cell centres, possibly merged along straight lines. A fly-cell centre is at
least 17 m from every NFZ polygon. Along a 10 m segment between two such centres the distance cannot drop
below sqrt(17² - 5²) = 16.2 m, which leaves room for the 1.5 m arrival radius at corners.

Confirm hovers follow the same rule:

- Directly above the target, if that point is safe.
- Otherwise above the nearest fly-cell centre, at 25 m, or at 40 m if needed to keep the target in view.
- Targets that cannot be seen from a safe point get no confirm task.

True flown tracks carry GNSS error. The minimum true NFZ distance seen is in the final report.

## Planning and the one replanning strategy

- **Initial plan.** Region seeds come from k-means on geodesic distance; scouts are matched to regions by
  Hungarian. A balanced additive-weight Voronoi partition on cell counts forms the inner loop. The outer loop
  (at most 5 iterations) re-weights regions by path cost, counted as steps plus 2 per turn, transit included.
  Each region is planned in rows or columns, whichever gives fewer runs.
- **Replan (failure, rejoin, idle rebalance): `replan_strategy = "global"`, fixed in advance.**
  - All uncovered coverable cells are repartitioned among alive scouts, seeded at k-means centres of the
    uncovered set.
  - Scouts are matched to regions by Hungarian on transit distance; the same cost-balanced outer loop runs.
  - The epoch is bumped.
  - Confirm tasks held by failed scouts go back to the pool. Other open confirm tasks are re-stamped with the
    new epoch.
  - An idle rebalance is adopted only if its estimated makespan is below `rebalance_gain` (0.8) x the busy
    scouts' remaining time. Without this check, a tuning seed showed idle scouts re-routing a busy scout every
    20 s, so it never finished.
- **Failure.** A failed scout's work is reassigned in the same tick as the heartbeat timeout.
- **Blackout (link lost).** Scouts finish their current task, then hold (`HOLD_NO_LINK`). Tags are buffered and
  flushed when the link returns.
- **Idle and hold.** A scout without a task holds position at a latched point that respects the NFZ margin. A
  zero-velocity command is not a position hold: in the simulator, wind made an idle scout drift to 2.7 m from
  an NFZ.
- **Confirm detours.** The scout rejoins its lane at the point where it left. Before this fix it transited
  straight to the end of the lane and skipped the rest of it, and the coordinator still counted the lane as
  covered.
- **Confirm budget and mission end (with perception on).** Real perception opens a new TENTATIVE track from
  any look, including transit and confirm-hover frames, so "complete when no track needs a confirm" never
  held: with the stand-in detector no run ended before the time cap, and sweep detours for confirms
  stretched coverage to 2-3 x the no-perception time (SIMULATION, tuning seeds). The rules now are:
  - Scouts that are still sweeping take no confirm tasks (`confirm_max_detour_s = 0`). Scouts that have
    finished their sweep do.
  - Only tracks with conf >= `confirm_min_conf` (0.35) get confirm tasks. This is below `report_p`, so no
    track that would be reported is skipped.
  - When the coordinator's map is fully covered it logs `coverage_complete`. New confirm tasks are issued
    for at most `confirm_drain_s` (240 s) after that. The mission completes when coverage is full, no confirm
    task is open, and either no track needs a confirm (`end_rule: queue_drained`) or that window is over
    (`end_rule: drain_window`).
  - Tracks left unconfirmed keep their state: TENTATIVE tracks with conf >= 0.5 are still reported.

## Messaging (no `interfaces.py` change needed)

- **Coordinator.** Re-sends each scout's current tasks every 0.2 s; this doubles as a beacon.
- **Scouts.**
  - Ack each task at most once per second.
  - Send telemetry at 5 Hz.
  - Send each tag 5 times, 1 s apart; the coordinator dedups by `tag_id`. Copies sent within the last
    link-timeout before a detected link loss are invalidated and resent when the link returns.

## Tag fusion details (deviations from the research spike, chosen on harness tuning seeds)

- **LLR floor.** An associated look never counts as stronger evidence against a track than a pass with no tag.
  This stops one-off clutter inside the gate from killing a victim track.
- **GPS-bias-aware fusion.** Looks from one scout within 120 s (2 x GNSS tau) share the GNSS error. Within such
  a group only the non-GPS covariance is averaged; sigma_gps² is added once per group.
- **CONFIRMED** also needs sqrt(lambda_max(P)) <= 1.6 m, which in practice means two independent GPS groups.
- **Thresholds** (team decision): REJECTED <= 0.15, CONFIRMED >= 0.85, reported if >= 0.5. Match radius
  is 5 m.

## Requests to other owners

1. **interfaces.py (optional, not needed to run).** Add one sentence to the `Tag` docstring: "cov includes the
   GNSS variance exactly once". `tagstore.py` relies on this; `perception/tracker.py` already does it.
2. **interfaces.py (optional).** A `TagAck` message would cut the 5x tag resend traffic. Without it,
   resend + dedup works.
3. **Perception.** `LookTracker` closes a look only after 3 s unseen. A scout hovering over a target never
   closes its look (the harness needed a 10 s cap). Options: a `max_look_s`, or a flush when a confirm hover
   ends.
4. **Integration.** `make_controller` has no perception. Use `onnx_perception(model_path, confidence_model)`
   once the HERIDAL-trained weights and the fitted confidence model exist.

## Known limitations

- The coordinator's coverage map uses estimated positions, not true footprints. A large GNSS excursion could
  make it mark a cell that the camera did not image.
- Obstacles get no extra margin; the simulator does not model obstacle collisions.
- A scout that dies during a blackout is declared only at blackout end + 3 s (full-blackout rule).
- All harness numbers come from the point-mass harness with a synthetic detector. They are not final results.

## Safety fixes found by falsification (2026-12-05)

Real-simulator falsification (`results/falsification_prefix/`) found two defects; both are fixed and re-falsified
(`results/falsification_before_after.md`, SIMULATION):

- **Separation (`cbf.py`, `cbf_mode = "braking"`).** The old velocity-level barrier let a scout close on an
  uncontrolled neighbour (a failed scout flying home at ~8 m/s) faster than the airframe could brake, given the
  0.6 s velocity lag and 4 m/s^2 limit. The new barrier is a braking-distance barrier for a double integrator with
  bounded acceleration (Wang, Ames, Egerstedt, IEEE T-RO 33(3), 2017, doi:10.1109/TRO.2017.2659727), mapped through
  the lag model to a velocity command; fallback is a sideways escape instead of braking to zero. Guarantee (one
  constant-velocity neighbour, exact state, wind within margin): separation stays >= r_safe = 5 m. Not covered:
  manoeuvring or multiple simultaneous neighbours. Old barrier kept as `cbf_mode = "velocity"`.
- **False failure after short blackouts (`heartbeat.py`).** The post-outage grace period now applies after any gap
  in which no scout was heard for longer than `others_window_s`, not only after gaps longer than the timeout.
