# 01 – Simulator choice

Author: simulator research agent. Date: 2026-10-31. Status: recommendation for coordinator review.

Evidence labels used throughout:
**[V]** = verified by something run in this container (commands and outputs below);
**[S]** = sourced (URL in the Sources list, or a file read from the project's own GitHub repo);
**[U]** = uncertain / not verified.

Spike code and outputs live in
`spikes/simulator/`
(referred to below as `SPIKES/`).

---

## 1. Recommendation

**Eval mode (Linux container, headless, CPU): a custom lightweight Python "2.5D" simulator**
- numpy kinematic multirotor model: point mass with velocity tracking, acceleration and speed limits, wind gusts as an OU process, and attitude derived from acceleration.
- Downward pinhole camera, rendered as an exact plane-induced homography of a **real post-disaster orthophoto**.
- **Real aerial person cut-outs** composited at known world positions, in camera space, at the camera's own resolution.
- Only numpy + OpenCV + tifffile at runtime.

**Demo mode (MacBook Pro M4 Pro, macOS arm64, Metal): the same simulator and the same logged traces**
- The same 2.5D renderer makes the top-down overview video and the drone-camera insets.
- **Blender via the `bpy` PyPI wheel** renders an optional cinematic oblique 3D replay of a logged trace (ortho-textured ground plus drone models), offline.
- Both pieces run unchanged on the Linux container and on the Mac:
  - numpy, OpenCV and `bpy` all publish macOS arm64 wheels [V: PyPI JSON].
  - Blender Cycles supports Metal on Apple Silicon [S].
- Nothing in the core loop needs a GPU, so eval results are identical on both machines when the seed is the same. Cross-machine bit-identity is **[U]**: floating-point results can differ between x86 and arm64 BLAS/OpenCV builds. Hash traces per machine, and treat cross-machine comparison as tolerance-based.

**Why not a "real" robotics simulator?** I installed and flew Gazebo Harmonic, gym-pybullet-drones and RotorPy here. Each works, but each fails at least one hard requirement:
- **Gazebo Harmonic** [V]: 2.4x real time with three 640x480 cameras, about 1.0x at 1280x960. The control loop is asynchronous over gz-transport, so runs are not bit-deterministic. Headless rendering needed a hand-extracted Mesa EGL. Its model server (Fuel) is blocked here.
- **gym-pybullet-drones** [V]: deterministic, but its CPU camera takes 877 ms per 1280x960 frame. It models a 27 g Crazyflie, which is the wrong scale for a 40 m survey.
- **RotorPy** [V]: deterministic, but only 1.3x real time for 4 drones at 100 Hz.

T-SIM-4 needs ≥ 45 full missions in < 3 h, and T-FORM-3 needs ≥ 200 runs per spec. Only the custom sim leaves headroom: about 1000x real time without cameras and 15x real time with three 1280x960 cameras at 1 Hz [V].

**Fidelity note for the report.** The 2.5D sim is a kinematic model with acceleration limits and disturbances, not rotor dynamics. That fits a mission-level SAR/coordination/STL project; the min-separation and NFZ specs are about trajectories, not attitude control. If reviewers want dynamics fidelity, there is a drop-in path: validate the kinematic model's step response against RotorPy on a few scenarios. RotorPy is pure Python, MIT-licensed and installs on Python 3.13 [V]. Report the tracking error as a model-error bound. That is optional work, not on the critical path.

---

## 2. Comparison of all candidates

Columns:
- **Headless CPU here**: does it work in this container (4 cores, no GPU)?
- **4 drones**: can it run 3 scouts + 1 coordinator at once?
- **Cam realism**: how realistic the downward camera can be with real aerial imagery.
- **Det.**: deterministic with a seed.
- **Speed**: simulated seconds per wall second for 4 drones.
- **Setup**: setup time and risk.
- **Maint. 2026**: date of the last commit on the default branch, from a shallow `git clone` run here [V].
- **macOS Apple Silicon**: native arm64 and Metal status.

| Candidate | Headless CPU here | 4 drones | Cam realism | Python API | Det. | Speed (4 drones) | Setup / risk | License | Maint. 2026 | macOS Apple Silicon | Demo look |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Custom 2.5D (numpy + OpenCV) — RECOMMENDED eval** | **Yes [V]** | Yes [V] | Real ortho + real person crops at known GT [V] | Native | **Yes, bit-identical trace + PNGs [V]** | ~1078x no cam; 15x with 3×1280×960 @1 Hz [V] | Minutes; risk is our own code | Ours (choose MIT); imagery CC BY 4.0 [V] | n/a (ours) | Yes: numpy/OpenCV/tifffile/imagecodecs arm64 wheels [V] | Top-down map + camera insets; good, not cinematic |
| **Blender `bpy` 5.2.3 (renderer only) — RECOMMENDED demo** | Yes: Cycles CPU and EEVEE on llvmpipe [V] | Any (it's a renderer) | Photoreal ground from ortho; humans would be 3D assets | `bpy` | Cycles is seedable [U] | Not a sim. 960×540: Cycles CPU 16 spp 3.7 s/frame; EEVEE (llvmpipe) 28 s/frame [V] | `pip install bpy` (402 MB Linux wheel, 245 MB macOS arm64 wheel) [V] | GPL-3.0 [V: PyPI] | Active (5.2.3 on PyPI 2026-10-22) [V] | Native arm64 wheel [V]; Cycles Metal GPU [S] | Best "pretty" option available without an engine |
| Gazebo Harmonic (gz-sim 8.10) | Yes, after work-arounds [V] | Yes, 4 quads to waypoints [V] | Textured plane at the texture's resolution [V]; 3D actors possible | gz-transport / gz.sim8 Python bindings [V] | **No** with an async external controller [V by design]; lock-step via `gz.sim8` TestFixture is [U] | 6.6x no cam; 2.4x with 3×640×480 @1 Hz; ~1.0x at 1280×960 [V] | conda-forge install in 59 s [V]; needed Mesa EGL extracted from Ubuntu debs; Fuel blocked [V] | Apache-2.0 [U] | gz-sim 2026-10-30 [V] | Best-effort tier; Homebrew bottles for Sequoia arm64 [S]; PX4 SITL + Gazebo on Apple Silicon in PX4 CI [S] | Good 3D; standard robotics look |
| + PX4 SITL / ArduPilot SITL | Not tried (C++ source builds) | 4 instances possible [U] | — | MAVSDK / pymavlink | No (lockstep exists but multi-process) [U] | Lower than Gazebo alone [U] | High: large builds, many processes | BSD-3 / GPL-3 [U] | Active (2026-10-30) [V] | PX4 docs: works on Apple Silicon [S] | Same as Gazebo |
| gym-pybullet-drones 2.2.0 | Yes [V] | Yes, 4 CF2X with PID [V] | TinyRenderer, textured plane [V]; 184 ms (640×480), 877 ms (1280×960) per frame [V] | Gymnasium | **Yes**, same hash with/without camera [V] | 11.6x physics (240 Hz) [V]; 1.6x with 3 cams @1 Hz 640×480 [V] | pybullet has no cp312/313 wheel; built from sdist in 3m28s [V]; pyproject needs Python ≥ 3.12 + torch (skipped with `--no-deps`) [V] | MIT [V] | 2026-10-28 [V] | README: "Tested on … Apple Silicon/macOS 26" (pybullet built from source) [S] | Plain |
| PyFlyt | Not installed (same pybullet backend as above) | Yes [U] | Same as pybullet | Gymnasium/PettingZoo [S] | Likely, as pybullet [U] | ≈ pybullet [U] | Same pybullet build issue [S] | MIT [V: PyPI] | 2026-04-07 [V] | As pybullet [U] | Plain |
| RotorPy 3.0.0 | Yes [V] | Yes, 4 independent vehicles [V] | **No camera / renderer** | Yes | **Yes** [V] | 1.3x (4 drones, 100 Hz, `solve_ivp`) [V]; batched torch mode untested [U] | `pip install rotorpy` in 1 s on py3.13 [V] | MIT-style [V: LICENSE.md] | 2026-09-07 [V] | Pure Python, so yes [U] | None |
| MuJoCo 3.17 + Menagerie `skydio_x2` / `bitcraze_crazyflie_2` | Not tried; needs EGL/OSMesa for offscreen [U] | Yes [U] | Textured plane [U] | Excellent | Yes, MuJoCo is deterministic [U] | Fast physics [U] | Wheels for cp313 Linux + macOS arm64 [V]; both drone models present in Menagerie [V] | Apache-2.0 [U] | Menagerie 2026-10-30 [V] | Native arm64 wheel [V] | Plain–good |
| Genesis (genesis-world 1.4.5) | Not tried; needs torch (download.pytorch.org is blocked; PyPI torch is the large CUDA build) [V/U] | Has drone examples [U] | Has a ray-traced renderer [S] | Yes | [U] | [U] | Heavy deps, fast-moving API | Apache-2.0 [S] | 2026-10-29 [V] | README lists an Apple Metal backend and Apple Silicon install route [S] | Good |
| Webots | Not tried; official headless via `xvfb-run webots --no-rendering --batch` [S] | Yes [U] | 3D scene, textured ground [U] | Python controllers (one process per robot) | Mostly; docs caveats [U] | [U] | GUI app, separate controller processes | Apache-2.0 [S] | 2026-10-30 [V] | Supported on macOS 12–14; Apple Silicon troubleshooting section in docs [S] | Good |
| CoppeliaSim | Not tried | Yes [U] | 3D | ZMQ remote API | [U] | [U] | Edu license only for education; commercial Pro/Lite [S] | **Not plain open source** (Edu license) [S] | 2026-10-29 [V] | Apple Silicon status unclear [S] | Good |
| Unity + ML-Agents | Not tried; Unity Editor is proprietary | Yes | 3D humans possible | ML-Agents (Apache-2.0) | Hard [U] | GPU-oriented [U] | Large; editor licence | **Engine is proprietary**, so conflicts with "open-source tools only" | ml-agents 2026-10-29 [V] | Unity has Apple Silicon support [S] | Very good |
| Microsoft AirSim | Not tried (Unreal) | Yes | Photoreal | Yes | No [U] | GPU-bound [U] | Unreal build, GPU | MIT plugin; **Unreal Engine EULA (not open source)** | Only maintenance commits since 2022 (last 2026-09-15: CI action pinning) [V]; Microsoft points to Project AirSim [S] | macOS build docs exist [S] | Very good |
| Colosseum (AirSim fork) | Not tried | Yes | Photoreal | AirSim API | No [U] | GPU [U] | Unreal 5.6 only on main [S] | MIT + Unreal EULA | 2025-12-08 ("Remove Codex Labs as supporter") [V] | "Highly experimental and may be dropped" [S] | Very good |
| Cosys-AirSim | Not tried | Yes | Photoreal | AirSim API | No [U] | GPU [U] | UE 5.8; binaries for Win/Linux only [S] | MIT + Unreal EULA | 2026-10-05 [V] | No macOS build listed [S] | Very good |
| Project AirSim (IAMAI) | Not tried | Yes | Photoreal with UE5; also a "Runtime" without rendering [S] | Yes | [U] | [U] | UE 5.2/5.7/5.8, Ubuntu 22.04 primary [S] | MIT + Unreal EULA [S] | 2026-10-23 [V] | Apple Silicon: SimLibs + headless Runtime only (no UE rendering listed) [S] | Very good |
| NVIDIA Isaac Sim + Pegasus | **No**: needs an NVIDIA RTX GPU [S] | Yes | Photoreal | Yes | [U] | GPU | Pegasus v5.1.0 for Isaac 5.1; Ubuntu 22.04 [S] | Pegasus BSD-3; Isaac Sim proprietary "individual license" [S] | Pegasus 2026-07-24 [V] | **No macOS; requires NVIDIA** [S] | Excellent (unusable here or on the Mac) |
| Flightmare | Not tried | Yes | Unity renderer binary | Python wrapper | [U] | [U] | Unity binary + ROS | MIT code; Unity renderer [S] | **2023-05-15, unmaintained** [V] | [U] | Good |

Also seen: `crazyflow` (JAX, differentiable), which gym-pybullet-drones' README points to [S]. It is not evaluated; it has no camera and Crazyflie scale.

**Strict reading of "open-source tools only".** Unity, Unreal Engine (so every AirSim fork), Isaac Sim and CoppeliaSim Edu are not open-source in the OSI sense. I flag this for the coordinator; it is an interpretation, not a fact about the targets.

---

## 3. Hands-on results (exact commands, versions, timings)

**Machine conditions.** The container was shared with other agents during the measurements; the load average was about 9 on 4 cores [V: `uptime`]. All timings are therefore pessimistic, and the parallel-throughput numbers in particular are unreliable.

**Common setup [V].**
- `uv 0.11.32`; system Python 3.13.18.
- `uv python install 3.11` and `3.12` both worked (downloaded from GitHub).
- Network checks: PyPI, GitHub releases, `conda.anaconda.org` (conda-forge), `archive.ubuntu.com` and `nz-imagery.s3.ap-southeast-2.amazonaws.com` are reachable. `fuel.gazebosim.org`, `gazebosim.org`, `packages.osrfoundation.org`, `download.blender.org`, `cyberbotics.com`, `openaerialmap.org`, `drive.google.com` and `dropbox.com` are blocked.

### 3.1 Imagery assets used by all spikes

**Ground [V].** LINZ "Hawke's Bay Cyclone Gabrielle 0.1m Aerial Photos (2023)", STAC collection `hawkes-bay/hawkes-bay-cyclone-gabrielle_2023_0.1m/rgb/2193`.
- `license: CC-BY-4.0`; 6158 tiles.
- Each tile is a COG of 4800×7200 px RGBA (480 m × 720 m at 0.1 m), 10–60 MB.
- Tile `BJ39_1000_3512` shows silt-flooded farmland with buildings, a real disaster scene. Contact sheet: `SPIKES/linz_candidates.jpg`.
```
curl -O https://nz-imagery.s3.ap-southeast-2.amazonaws.com/hawkes-bay/hawkes-bay-cyclone-gabrielle_2023_0.1m/rgb/2193/BJ39_1000_3512.tiff
```
The same catalog also lists other post-event sets [V]: Gisborne Cyclone Gabrielle 0.2 m, Wairoa flood 2024 0.1 m (RGB and **RGB-NIR**), Tasman flood 2025, Westport flood 2021, Top-of-the-South flood 2022.

**Persons, spike only [V].** VisDrone2019-DET-val from Ultralytics' GitHub release (`https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip`, 81.6 MB).
- `extract_crops.py` cut 80 pedestrian/people boxes (no truncation or occlusion, h ≥ 45 px) and made RGBA alpha masks with OpenCV GrabCut, in 3.6 s. Contact sheet: `SPIKES/crops_contact.png`.
- VisDrone people are mostly oblique and upright; some GrabCut masks are silhouettes or have halos. This is a placeholder, not the proposed crop source (see §4).

### 3.2 Custom 2.5D sim (recommended)

**Install [V].**
```
uv venv -p /usr/bin/python3 venvs/simulator/lite
uv pip install -p venvs/simulator/lite/bin/python numpy opencv-python-headless pillow tifffile imagecodecs moderngl pyyaml matplotlib
```
Versions: numpy 2.5.4, opencv-python-headless 5.0.0.93, tifffile 2026.10.15, imagecodecs 2026.10.10.

**Code: `SPIKES/sim25d.py` (~230 lines).**
- **Drones**: 4 drones at 20 Hz.
  - Scouts fly lawnmower patterns at 40 m in three sectors; the coordinator flies to 60 m over the map centre.
  - Each drone is a point mass that tracks a commanded velocity with a 0.6 s time constant, |a| ≤ 4 m/s² and v ≤ 8 m/s, plus OU wind-gust acceleration.
  - Roll and pitch for the camera are derived from acceleration.
- **Camera**: 1280×960, HFOV 70°.
  - Image = `cv2.warpPerspective` of the orthophoto with the exact ground-plane homography `H = K[r1 r2 t]`.
  - Victims are warped into the image with a per-sprite perspective transform and alpha blending.
  - Sensor model: Gaussian blur plus seeded Gaussian noise.
  - Per-frame ground-truth boxes are written to `run.json` and kept separate from the image.

**Run commands.**
```
P=venvs/simulator/lite/bin/python
$P -I sim25d.py BJ39_1000_3512.tiff crops v2_a --seed 7 --duration 900 --overview
$P -I sim25d.py BJ39_1000_3512.tiff crops v2_b --seed 7 --duration 900
$P -I sim25d.py ... --no-frames
```

| Measurement | Result |
|---|---|
| 900 s mission, 4 drones, 3 cameras at 1 Hz, 1280×960 (2685 frames), 25 victims | wall 60.2 s, **RTF 14.9**, render **21.6 ms/frame**, load 1.4 s [V] |
| Same mission, `--no-frames` (physics + logic only) | wall 0.835 s, **RTF ≈ 1078** [V] |
| Determinism (seed 7, two runs) | trace SHA-256 `c2cf0358…7b9e` identical; **every PNG frame and `trace.npy` byte-identical** (only `overview.png`, written in one run only, differs) [V] |
| All waypoints completed | scouts 8/8, coordinator 1/1 [V] |
| Frames containing ≥ 1 victim | 795 / 2685 [V] |
| First version of the noise model (`rng.normal` on the full frame) | 70–77 ms/frame, RTF 4.3–4.7; replaced by `cv2.randn` seeded from the run RNG [V] |
| 4 processes in parallel | 151 s wall for 4 missions with OpenCV threading on, 195 s with `CV_THREADS=1` [V]. Both under heavy contention from other agents, so not representative. |

**Images.**
- `SPIKES/frame_nadir_farm.png`: nadir frame at 40 m over the flooded farm with 3 composited victims. 4.4 cm/px camera GSD; persons about 40 px long.
- `SPIKES/frame_nadir_farm_zoom.png`: 3x zoom on one victim.
- `SPIKES/v2_a/overview.png`: mission overview with trails, camera footprints and GT victims.
- `SPIKES/v2_a/scout*_t*.png`: 24 raw mission frames.

**Lessons from the spike.**
- Use separate RNG streams for dynamics, sensor noise and faults. The trace hash changed when the noise implementation changed, because the camera shared the dynamics RNG.
- The ground is upsampled 2.3x from 0.1 m to 4.4 cm, so it looks soft, while the sprites are sharp. Section 4 covers how to avoid giving the detector a "sharpness" shortcut.

### 3.3 gym-pybullet-drones

**Install [V].**
```
uv venv -p 3.12 venvs/simulator/gpd
uv pip install -p venvs/simulator/gpd/bin/python pybullet==3.2.7 numpy scipy transforms3d matplotlib gymnasium control pillow opencv-python-headless
git clone --depth 1 https://github.com/utiasDSL/gym-pybullet-drones.git   # commit 15c426c, 2026-10-28, v2.2.0
uv pip install -p venvs/simulator/gpd/bin/python --no-deps -e gym-pybullet-drones
```
- The pybullet build from sdist took 3m28s; PyPI only has wheels up to cp311 [V].
- The project's pyproject needs Python ^3.12 and torch/stable-baselines3. I skipped those, which is fine for `CtrlAviary` [V].

**Spike: `SPIKES/gpd_spike.py`.**
- `CtrlAviary`: 4× CF2X, 240 Hz physics, 48 Hz `DSLPIDControl`.
- Carrot-following waypoints at 10 m altitude.
- A 96 m × 144 m ortho-textured quad (`createVisualShape(GEOM_MESH, uvs=…)` + `loadTexture`).
- Custom downward camera via `getCameraImage(..., renderer=ER_TINY_RENDERER)`.

| Measurement | Result |
|---|---|
| 60 s, 3 cams @1 Hz, 640×480 | RTF 1.59; camera 184 ms/frame; RTF without camera time 11.6 [V] |
| 60 s, no camera | RTF 11.63 [V] |
| 41 s, 3 cams @1 Hz, 1280×960 | RTF 0.37; **877 ms/frame** [V] |
| Determinism | trace SHA-256 `25fd15a2…` identical across 3 runs (with and without camera) [V] |

Images: `SPIKES/gpd_d/gpd_scout{0,1,2}_t020.00.png`, `..._t040.00.png` (1280×960, 10 m).

### 3.4 Gazebo Harmonic (gz-sim 8.10.0)

**Install [V].** About 3.0 GB env; the package cache was deleted afterwards.
```
curl -L -o micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64   # 2.10.0
./micromamba create -p venvs/simulator/gz -c conda-forge python=3.12 gz-sim8 gz-sim8-python mesa-libegl-cos7-x86_64      # 59 s
./micromamba install -p venvs/simulator/gz -c conda-forge gz-transport13-python gz-msgs10-python
```

**Failures and fixes [V].**
1. `gz sim -s --headless-rendering` segfaulted:
   `Unable to load Ogre Plugin[.../RenderSystem_GL3Plus] … unable to find OpenGL 3+ Rendering Subsystem`.
   - Cause: no Mesa EGL vendor library. The system has glvnd and llvmpipe DRI drivers but no `libEGL_mesa`.
   - Fix, without touching system packages: download `libegl-mesa0_25.2.8-0ubuntu0.24.04.4_amd64.deb` and `libegl1_1.7.0-1build1_amd64.deb` from `archive.ubuntu.com`, `dpkg -x` them into `venvs/simulator/egl`, then set `__EGL_VENDOR_LIBRARY_FILENAMES=.../50_mesa.json` and `LD_LIBRARY_PATH=.../usr/lib/x86_64-linux-gnu`. Rendering then works on llvmpipe.
2. The example worlds `<include>` X3/X4 models from `fuel.gazebosim.org`, which is blocked. Workaround: `SPIKES/gz_make_world.py` generates self-contained quadrotors (X3 mass, inertia and rotor constants copied from the example world) with `MulticopterMotorModel`, `MulticopterVelocityControl`, `OdometryPublisher` and a downward camera sensor.
3. `<save enabled="true">` on the camera saved nothing in my runs. I subscribed to the image topic from Python instead (`SPIKES/gz_ctrl.py`).
4. The first controller sent world-frame velocities, but the twist command is body-frame, so 2 of the 4 drones diverged. Rotating by the odometry yaw fixed it: **all 4 drones reached all waypoints** [V].

| Measurement (`gz sim -s -r --headless-rendering`, external Python controller at 50 Hz wall) | Result |
|---|---|
| RTF target 1, 60 s | sim 60.7 s in 63.5 s; 4/4 drones finished waypoints; 60 images per scout [V] |
| Max speed (`real_time_factor 0`), 3 cams 640×480 @1 Hz | 103.6 sim s / 43.6 wall s = **2.4x** [V] |
| Max speed, 3 cams 1280×960 @1 Hz | 42.6 / 42.6 = **~1.0x** [V] |
| Max speed, cameras effectively off | 286.3 / 43.5 = **6.6x** [V] |
| Determinism | Not bit-deterministic as built: the controller is asynchronous to sim time over gz-transport (by design of the spike). Lock-step via the `gz.sim8` Python TestFixture is plausible but untested [U]. |

Images: `SPIKES/gz/frames_world_fast_hd/gz_scout*_*.png` (1280×960) and `SPIKES/gz/frames_rt2/*.png` (640×480).

### 3.5 RotorPy 3.0.0 (dynamics only)

**Install [V].** Took 1.1 s.
```
uv venv -p /usr/bin/python3 venvs/simulator/rotorpy
uv pip install rotorpy==3.0.0
```
**Spike: `SPIKES/rotorpy_spike.py`.** 4× `Multirotor(hummingbird_params)` + `SE3Control`, carrot waypoints at 40 m, 100 Hz.
- 120 s simulated in 93–94 s wall: **RTF 1.3**.
- All drones finished their routes.
- Identical trace hash `46790436d272f0ec` across 2 runs [V].

### 3.6 Blender `bpy` (demo renderer)

**Install [V].** Took 5 s, wheel 402 MB.
```
uv venv -p /usr/bin/python3 venvs/simulator/bpy
uv pip install bpy==5.2.3
```
**Spike: `SPIKES/bpy_demo.py`.** Ortho-textured 96×144 m plane, 4 drone proxies, oblique camera, 960×540.
- Cycles CPU at 16 spp: **3.7 s**.
- EEVEE (with the local Mesa EGL env vars; prints `EGL_BAD_MATCH` warnings but renders): **28.4 s** [V].
- On the M4 Pro, Cycles/EEVEE would use Metal [S]. Its speed there is [U] (not measured).

Images: `SPIKES/bpy_cycles_cpu.png`, `SPIKES/bpy_eevee.png`.

### 3.7 Side-by-side

`SPIKES/sim_compare.png` shows four panels:
- (A) the 2.5D frame at 40 m;
- (B) pybullet TinyRenderer at 10 m;
- (C) Gazebo ogre2 at 10 m;
- (D) Blender EEVEE oblique.

Caveat: B and C used a 1024×1536 texture (≈9.4 cm/px) seen from 10 m, so they look blurrier for that reason, not because of the renderer. In every approach, ground-image fidelity is bounded by the orthophoto GSD. The real differentiators are speed, determinism, setup risk and how victims are inserted.

---

## 4. Recommended way to put victims into the imagery

**Recommendation.** Use a real post-disaster orthophoto as the ground and composite real aerial person cut-outs at known world positions, in camera space. Do not use 3D human models in a game engine.

### Pipeline (eval and demo identical)

1. **World texture.** Mosaic one or more LINZ post-event tiles at 0.1 m, licensed CC BY 4.0 [V]; the report needs an attribution line.
   - Pre-convert tiles to PNG/NPY once; the runtime then needs only OpenCV, which simplifies the Mac.
   - Map sizes: small = part of one tile, medium = 1 tile (480×720 m), large = 2×2 tiles.
   - A 4800×7200 RGB tile is about 104 MB in RAM, so a 2×2 mosaic is about 0.4 GB per process [V for tile size; the mosaic figure is arithmetic].
2. **Victim placement.** The scenario generator samples victim world positions (seeded) on valid ground pixels, avoiding water, roofs and so on. A simple mask comes from the ortho's alpha channel [V].
   - Optional: vegetation masks from the Wairoa 2024 **RGB-NIR** collection [V: in catalog].
   - Each victim gets: crop id, yaw, body length 1.5–1.8 m, and a posture class.
3. **Rendering per frame.**
   - Warp the ground by the exact homography (2–3 ms/frame without noise [V]).
   - For each victim in the footprint, project its 4 world-space corners with the same `H`.
   - `warpPerspective` the RGBA crop into that quad at **native camera resolution** and alpha-blend.
   - Implemented and measured in `sim25d.py` [V].
4. **Appearance matching.** This is to do; the spike only adds blur and noise.
   - Match the crop's mean and standard deviation per channel toward the local background (partial colour transfer).
   - Add a soft drop shadow oriented along the sun azimuth.
   - Blur the crop to the ground's effective resolution, then apply the camera-level blur, noise and JPEG to the whole frame.
   - Randomise brightness and scale.
   - Composite **distractors** too (non-person debris/clothing/object crops) so false positives are realistic. T-COORD-1 has a false-victim-rate limit, so the sim must be able to produce false positives.
5. **Ground truth.**
   - World positions go in the scenario file.
   - Per-frame projected boxes are logged to a GT side channel that the perception module never sees (T-PER-1).
   - Geotag error (T-PER-3) is then exact: the true position is known to machine precision.

### Crop source and leakage control (coordinate with the perception agent)

- Prefer nadir SAR person imagery. HERIDAL is reported to include "over 68,750 image patches of people viewed from above" plus about 500 full 4000×3000 test images taken at 40–65 m [S: secondary sources disagree on exact counts]. Its hosting domain is **[U]**.
- Never composite crops from images the detector was trained on, or recall in sim will be inflated.
- Use a crop pool from a split or dataset that is neither the detector's training split nor the T-PER-2 test split, for example a val split or a second dataset.
- Partition that pool into a tuning pool (for tuning seeds) and a held-out pool (for evaluation seeds), consistent with TARGETS rule 3.

### Why not 3D humans in a game engine

- **Domain gap.** A detector trained on real aerial photos (required by T-PER-2) sees CG humans differently, so sim recall would measure the CG-to-real gap rather than our system.
- **Hardware and licensing.** Photoreal humans need GPU engines (Unreal/Isaac) that don't run here and are not open-source. Asset licences (MetaHuman, Mixamo and similar) add risk [U].
- **Speed.** Rendering cost would break T-SIM-4.

### Known weaknesses of compositing (state these as limitations)

- No parallax: buildings and trees are flat.
- No true occlusion by canopy unless masked.
- Lighting mismatch and mask halos (visible in the VisDrone GrabCut crops).
- Ortho GSD (10 cm) is coarser than a 40 m camera (4.4 cm), so sharp sprites on a soft background could become a shortcut cue. Mitigate by blur-matching, or by choosing altitude/resolution so the camera GSD is close to the ortho GSD.

### Fallback / extra validation set

Tile part of the world with whole real SAR frames, such as held-out HERIDAL test images. Their annotations give real victims plus GT, at the cost of visible seams and inconsistent scale.

---

## 5. Meeting T-SIM-4 (and T-FORM-3) with this design

Measured: 21.6 ms per 1280×960 frame and ~1078x real time without frames [V]. Detector cost per frame is the perception agent's number [U].

- **Camera trigger.** Trigger by survey geometry, not at a fixed 1 Hz.
  - At 40 m with a 70°×55° FOV the footprint is about 56 m × 42 m.
  - At 8 m/s with 30% along-track overlap, that means one frame every ~3.7 s per scout, about 725 frames for a 900 s mission instead of 2685 (arithmetic).
  - Rendering cost: ~16 s/mission.
  - Detector cost: if the detector costs 100 ms/frame [U], ~73 s/mission.
  - 45 missions × ~90 s ≈ 68 min serial, under the 3 h budget even before using parallel cores.
- **Specs that don't depend on image content** (separation, NFZ, coverage, recovery timing): falsification can run in `--no-frames` mode with an explicitly documented detection sensor model (T-SIM-3 allows "an explicitly documented sensor model"). At ~1 s per 900 s mission [V], 200 runs per spec take minutes.
  - Whether falsification of the perception-dependent parts must use the real detector is an open question (§8).

---

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Reviewers see a kinematic sim as "too simple" | Medium | State fidelity level; validate against RotorPy step responses [V installable]; dynamics are not what the specs test |
| Compositing artifacts teach the detector shortcuts, or sim recall ≠ real recall | Medium | Appearance matching, distractors, blur-matching; also report T-PER-2 on the real test split (already required) |
| Person-crop dataset not reachable (hosting domain blocked) | Medium | VisDrone via the GitHub release works now [V]; ask for the specific dataset domain |
| x86 vs arm64 numeric differences break hash equality across machines | Medium | Hash per machine; run the T-SIM-2 check on the machine that runs eval |
| OpenCV multithreading interacts with process-level parallelism | Low | `cv2.setNumThreads(1)` per worker when running 4 workers (env `CV_THREADS` in the spike); benchmark when the machine is idle |
| Blender GPL-3 licence of `bpy` | Low | Keep the bpy replay script separate from the core package; licence implications for scripts importing bpy are [U] |
| Large-map memory per process | Low | 2×2 tiles is about 0.4 GB per process; use `np.memmap` if needed |

---

## 7. Domains to allow (only if needed)

- **None are required** for the recommended path. PyPI, GitHub releases and `nz-imagery.s3.ap-southeast-2.amazonaws.com` are reachable [V].
- Only if the team chooses Gazebo anyway: `fuel.gazebosim.org` (models), `gazebosim.org` (docs), `packages.osrfoundation.org` (apt).
- Whichever host serves the chosen SAR person dataset (e.g. HERIDAL's host) — **[U]** domain; the perception agent should name it.

---

## 8. Open questions for the coordinator

1. **Camera GSD.** What target person size in pixels and camera resolution/altitude does the chosen detector need? This fixes altitude, footprint, frame count and therefore eval time.
2. **Falsification and T-PER-1.** May falsification runs for separation/NFZ/coverage/recovery use a documented detection sensor model, or must every simulation run the real detector?
3. **"Open-source tools only".** Does it exclude proprietary engines (Unity/Unreal/Isaac) outright? This matters only if someone argues for them for the demo.
4. **Map sizes.** Confirm small/medium/large as roughly 240×360 m / 480×720 m / 960×1440 m.

---

## Sources

Project repositories. Last-commit dates came from `git clone --depth 1` here; README and LICENSE text was read from the clone.
- https://github.com/microsoft/AirSim (README; announcement page https://microsoft.github.io/AirSim/ and https://www.microsoft.com/en-us/research/project/airsim)
- https://github.com/iamaisim/ProjectAirSim (README: platform table, UE 5.2/5.7/5.8, macOS scope, Microsoft → IAMAI history)
- https://github.com/CodexLabsLLC/Colosseum (README: UE 5.6 on main, macOS "highly experimental")
- https://github.com/Cosys-Lab/Cosys-AirSim and https://github.com/Cosys-Lab/Cosys-AirSim/releases/tag/5.8-v3.5.0
- https://github.com/PegasusSimulator/PegasusSimulator (README: Isaac Sim 5.1, Ubuntu 22.04, BSD-3)
- https://github.com/utiasDSL/gym-pybullet-drones (README: tested on Ubuntu 24.04 and Apple Silicon/macOS 26; pybullet wheel note)
- https://github.com/jjshoots/PyFlyt
- https://github.com/spencerfolk/rotorpy
- https://github.com/uzh-rpg/flightmare
- https://github.com/Genesis-Embodied-AI/Genesis (README: Quadrants backends incl. Apple Metal; Apache-2.0)
- https://github.com/google-deepmind/mujoco_menagerie (`skydio_x2`, `bitcraze_crazyflie_2`)
- https://github.com/cyberbotics/webots (README, Apache-2.0); docs: https://github.com/cyberbotics/webots/blob/master/docs/guide/installation-procedure.md and https://github.com/cyberbotics/webots/blob/master/docs/guide/system-requirements.md
- https://github.com/CoppeliaRobotics/CoppeliaSimLib ; licensing: https://manual.coppeliarobotics.com/en/licensing.htm , https://coppeliarobotics.com/licensing
- https://github.com/Unity-Technologies/ml-agents ; https://blog.unity.com/news/unity-coming-to-apple-silicon
- https://github.com/gazebosim/gz-sim ; docs via GitHub: https://github.com/gazebosim/docs/blob/master/harmonic/install.md (officially supported: Ubuntu Jammy/Noble amd64; macOS/Windows/arm best-effort) and https://github.com/gazebosim/docs/blob/master/harmonic/install_osx.md (Homebrew bottles for macOS Sequoia on Apple Silicon)
- https://github.com/PX4/PX4-Autopilot/blob/main/docs/en/dev_setup/dev_env_mac.md (Gazebo Harmonic SITL works on Intel and Apple Silicon; CI on Apple Silicon)
- https://github.com/ArduPilot/ardupilot
- Isaac Sim requirements: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html ; https://forums.developer.nvidia.com/t/gpu-requirement/305727/2
- Blender Cycles Metal: https://devtalk.blender.org/t/cycles-apple-metal-device-feedback/21868 ; https://lists.blender.org/pipermail/bf-docboard-svn/2022-November/006533.html
- Unreal Engine 5.2 native Apple Silicon: https://www.unrealengine.com/tech-blog/unreal-engine-5-2-brings-native-support-for-apple-silicon-and-other-developments-for-macos
- Webots on Apple Silicon (secondary): https://discourse.openrobotics.org/t/webots-ros-2-now-supported-on-macos/28598
- PyPI metadata (versions, wheels, licences) via `https://pypi.org/pypi/<pkg>/json` for pybullet, PyFlyt, rotorpy, mujoco, genesis-world, moderngl, bpy, opencv-python-headless, imagecodecs, rasterio, cosysairsim, airsim.
- LINZ imagery (CC BY 4.0, STAC): https://nz-imagery.s3.ap-southeast-2.amazonaws.com/catalog.json and https://nz-imagery.s3.ap-southeast-2.amazonaws.com/hawkes-bay/hawkes-bay-cyclone-gabrielle_2023_0.1m/rgb/2193/collection.json
- VisDrone (spike crops): https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
- HERIDAL: https://link.springer.com/doi/10.1007/s11263-019-01177-1 ; https://www.mdpi.com/2072-4292/12/20/3295 ; https://www.bib.irb.hr/994954
- Mesa EGL debs: http://archive.ubuntu.com/ubuntu/pool/main/m/mesa/libegl-mesa0_25.2.8-0ubuntu0.24.04.4_amd64.deb , http://archive.ubuntu.com/ubuntu/pool/main/libg/libglvnd/libegl1_1.7.0-1build1_amd64.deb
- micromamba: https://github.com/mamba-org/micromamba-releases
