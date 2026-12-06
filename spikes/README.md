# Research spikes (reference only)

Throwaway prototypes written by the seven research agents on 2026-10-31 in a cloud container
(Linux, 4 CPU, no GPU). They back the findings in `docs/research/`. They are **not** production
code: reuse ideas and snippets, but build the real system in `swarm/` per `docs/PLAN.md`.

Some scripts contain absolute paths from the cloud scratch directory (`/tmp/claude-0/...`); change
them before running. Datasets, model weights, venvs, cloned third-party repos, raw camera frames and
images containing third-party dataset crops (HERIDAL, VisDrone) were deliberately left out.

| Folder | Report | Most useful files |
|---|---|---|
| `simulator/` | `01-simulator.md` | `sim25d.py` (the recommended 2.5D sim prototype: kinematics, homography camera, compositing), `extract_crops.py`, `bpy_demo.py` (Blender replay), `v2_a/overview.png`, `v2_a/run.json` |
| `perception/` | `02-perception-data.md` | `code/heridal_prep.py` (VOC to YOLO + tiling; convert step untested on the real archive), `code/eval_person.py` (AP50, precision/recall, SAHI), `code/time_finetune.py`, `runs/*/metrics.json` |
| `geotag/` | `03-geotagging.md` | `geotag_core.py` (pixel to ground projection), `noise_profiles.py`, `fusion_sim.py` (association + Kalman + log-odds), `tolerance_tables_full.md`, plots |
| `coordination/` | `04-coordination.md` | `src/cov.py` (DARP-style partition + boustrophedon + failure replan), `src/separation_spike.py` (CBF filter), `src/comms_spike.py`, `src/allocator_spike.py`, `out/*.json`, plots |
| `formal/` | `05-formal.md` | `monitor_rtamt.py` (all STL specs in RTAMT syntax), `falsify_toy.py` (PSY-TaLiRo + optimisers), `counterexample_best.json`, plots (needs Python 3.12) |
| `viz/` | `06-dashboard-video.md` | `dashboard_static/build_dashboard.py`, `gen_trace.py`, `video/render_mpl.py`, `video/capture_dashboard.js`, `video/assemble.py`, `tts/kokoro_test.py`, `deck_reveal/` (reveal.js vendor files not included: `npm i reveal.js@6.0.2`), `video/pipeline_demo_1080p.mp4` |
