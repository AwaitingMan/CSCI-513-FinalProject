# swarm/sim: 2.5D search-and-rescue swarm simulator

Port and clean-up of `spikes/simulator/sim25d.py` (team decision: custom 2.5D Python simulator, no Webots).
Python 3.12, numpy, OpenCV, scipy, shapely, tifffile. CPU only.

## One command

```
.venv/bin/python -m swarm.sim.run --seed 0 --size small --out runs/sim_demo
```

Common options: `--size small|medium|large`, `--no-frames` (fast mode, no rendering, for falsification),
`--camera-hz 10` (demo stream), `--fault-level none|low|high`, `--kill-scout s1 --kill-time 120 [--silent-drift]`,
`--blackout-start 200 --blackout-len 30`, `--loss 0.3 --delay 0.05 --jitter 0.02 --range 1500`, `--t-max 600`,
`--controller package.module:factory`, `--save-frames N|all`, `--sprite-mode baked|camera`,
`--crops-person DIR --crops-distractor DIR`, `--tiles a.tiff[,b,c,d]`, `--config scenario.yaml`, `--t-end S`.

Python API (for the experiments and falsification runners):

```python
from swarm.interfaces import ScenarioConfig
from swarm.sim.engine import SimOptions, run_scenario
res = run_scenario(ScenarioConfig(seed=0, map_size="medium", frames=False), SimOptions(out_dir="runs/x"))
res.trace   # (rows, len(trace_columns())) numpy array; res.events; res.meta
```

## Outputs (in `--out`)

| File | Content |
|---|---|
| `trace.csv` | 10 Hz, exactly `swarm.interfaces.trace_columns()`, `%.4f`. Hash this file for T-SIM-2. |
| `events.jsonl` | `interfaces.Event` per line, sorted by time: simulator events (`scout_fail`, `blackout_start`, `blackout_end`, `nfz_violation`) plus everything the controller emits. |
| `meta.json` | config, fault schedule, public scenario (NFZ polygons, obstacles, reachable cells, launch pads), imagery and crop sources, controller, git hash, package versions, summary (timings, comms counters, trace sha256). |
| `frames/` | sample PNGs (`sample_<scout>_<idx>_t<time>.png`), or every frame as JPEG with `--save-frames all` (then `Frame.image_path` is set). |
| `truth/` | ground-truth side channel: `ground_truth.json`, `frames_gt.jsonl` (true pose + per-frame object boxes for every frame), GT-annotated copies of the samples, `overview.png`, crop contact sheets. Never give this directory to perception. |

## Model (what is simulated, and what is assumed)

- **World**: ENU metres, origin at the map's south-west corner, flat ground at z = 0 (the LINZ photo has no height
  data; the build plan dropped the height map). Obstacles: synthetic rectangular blocks of 10 m cells, heights
  survey alt + 5 to coordinator alt - 5 m (block scouts, not the coordinator); not drawn into the imagery.
- **Ground photo**: `data/linz/BJ39_1000_3512.tiff`, LINZ Hawke's Bay Cyclone Gabrielle 2023, 4800 x 7200 px RGBA,
  0.1 m/px (480 x 720 m), EPSG:2193, CC BY 4.0 ("Contains LINZ data, CC BY 4.0"). small = 240 x 360 m window
  (cols 1200-3600, rows 2400-6000), medium = full tile, large = 2 x 2 mosaic. **Only one tile is on disk, so large
  uses mirrored copies of it (placeholder, flagged in meta.json) until 3 adjacent tiles are passed with `--tiles`.**
- **Grid**: 10 m cells, row 0 = south. NFZ raster is conservative. `swarm.sim.scenario.reachable_cells()` is the one
  definition for planner and coverage scorer. `cov` = reachable cells whose centre fell inside the TRUE ground
  footprint of any frame from a live airborne scout, divided by the number of reachable cells.
- **Drones**: 3 scouts (`s0..s2`) + coordinator (`c`); point masses, velocity tracking with 0.6 s lag,
  v_max 8 m/s, a_max 4 m/s^2, vertical speed 4 m/s (assumed), OU wind gusts (spike values, per drone). Physics
  20 Hz, control/trace 10 Hz. The autopilot steers on the ESTIMATED position (GNSS + baro), so true tracks carry
  the GNSS error: planners need an NFZ margin. Camera is body-fixed (no gimbal): roll/pitch = airframe tilt.
- **Navigation noise** (NoiseProfile, decision 3): GNSS Gauss-Markov 2.12 m/axis, tau 60 s, per drone; baro
  Gauss-Markov 0.5 m (tau 60 s assumed); roll/pitch white 1 deg per frame; yaw 2 deg (half per-drone bias, half
  white). Frames carry only this estimated pose.
- **Camera** (CameraSpec): 1280 x 960, HFOV 62.4 deg (f = 1057 px), nadir, survey 40 m, fixed-rate stream at
  `rate_hz` (1 Hz evaluation, 10 Hz demo): every slot on schedule produces a frame while the scout is airborne and
  alive. Pinhole/axis conventions identical to `swarm/perception/geotag.py` (tested against an independent scipy
  implementation). Image = exact homography warp of the ground photo; outside the map is black.
- **Pasted objects** (PLAN 2.1): person crops (victims) and distractor crops, scaled to their length (persons
  1.5-1.8 m), partial Lab colour transfer toward the local background, brightness jitter, soft shadow cast away
  from the photo's sun direction (estimated by eye from tree shadows: azimuth ~8 deg north of east, elevation
  ~45 deg). Default `baked` mode pastes them into the photo at its own 0.1 m/px, so they are exactly as soft as
  the ground (blur-matching by construction); `camera` mode pastes them sharp at camera resolution (for the
  shortcut test). Then whole-frame blur (0.6 px), read noise (2 DN) and JPEG q90. These values are assumptions.
- **Crops**: `data/crops/person/*.png` and `data/crops/distractor/*.png` (RGBA, or RGB + `<stem>_mask.png`).
  **If a directory is missing, procedural PLACEHOLDER cartoons are used** (warning on stderr, flagged in meta.json).
  No detector number may be reported from placeholder frames.
- **Radio** (`comms.py`): drops for dead endpoints, coordinator-link blackout, range (true 3D distance), i.i.d.
  loss; delay = mean + U(-jitter, +jitter). Neighbour state for collision avoidance is local sensing
  (`Observation.neighbors`, 50 m), not radio.
- **Faults** (`faults.py`): kill a scout (it stops talking and auto-lands at 2 m/s), or `silent_drift` (stops
  talking, keeps flying its waypoint list). Coordinator-link blackout. Presets low/high (D3, PENDING) draw times
  in [0.2, 0.6] x T_ref per seed; T_ref = t_max_s or the built-in mission length (small 300, medium 700, large
  2550 s).
- **Trace**: `sep_*` = exact closest approach over each 0.1 s interval (positions are piecewise linear between
  physics steps), counted while both drones are physically airborne (failed ones included), else 1000.
  `nfz_sd_*` = min signed distance over the interval (exact outside). Coordination signals (`fault_det`,
  `orphans`, `orphan_age`, `declared_failed_*`) come from `controller.trace_signals()`; channel signals
  (`blackout`, `pkt_loss`, `link_age_max`, `since_blk_end`) and `truly_failed_*`, `alive_*`, `cov` from the sim.
- **Determinism**: one numpy Generator per concern from `SeedSequence([seed, stream_id])` (`rng.py`); no
  `hash()`, no wall clock in the trace. Frames mode and `--no-frames` give the same trace for a controller that
  ignores image content (tested).

## Plugging in a controller (`brain.py`)

`factory(public_scenario) -> controller`; each 0.1 s the engine calls `controller.step(t, {drone_id: Observation})`
for live drones and applies the returned `{drone_id: Command}`. Observation: estimated pose/velocity, mode,
`path_index`, radio `inbox`, new `frames` [(Frame, image)], local `neighbors`. Command: `task` (an
`interfaces.Task`; its waypoints replace the active list and restart at index 0, so send it only on change),
`waypoints`, `velocity` (per-tick override, e.g. a CBF-filtered velocity), `land`, `outbox` [(dst or "*", msg)],
`events`. Optional `trace_signals()` and `done()`. Drones may only exchange information through `outbox`.
`PublicScenario.cfg` hides `n_victims` / `n_distractors` (-1). The built-in `LawnmowerController` (fixed strips,
no reassignment) is a stand-in so the sim runs alone.

## Ground-truth isolation

`swarm/sim/truth.py` holds victims and distractors. `swarm/tests/test_sim_truth_isolation.py` walks the static
import graph and fails if anything under `swarm/perception` reaches it (or if a public sim module does).

## Known limitations

Flat ground and flat buildings (no parallax, no occlusion); obstacles invisible in imagery; victim placement ignores
roofs and water; the photo itself contains real objects and possibly real people that are not in the ground truth;
wind is independent per drone; mirrored large map; placeholder crops until HERIDAL crops are written.
