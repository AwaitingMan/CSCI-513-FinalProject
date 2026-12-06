# 04 — Swarm coordination: architecture, coverage, allocation, comms, fault tolerance, separation

Author: swarm-coordination research agent. Date: 2026-10-31.
Scope: what makes T-COORD-1..4, T-FAULT-1..3 and T-FORM-2 achievable (see `docs/TARGETS.md`).

Evidence labels used throughout:
- **VERIFIED**: I ran it, or read it in source code / repo files myself.
- **SOURCED**: taken from a web search result. Most non-GitHub hosts (arxiv.org, university sites, publishers) were
  blocked for page fetches in this session, so for literature I could only see **search-result snippets, not the
  papers themselves**. Those entries are marked "(snippet)" and need a human to open the link before they are cited in the final report (T-DEL-2).
- **UNCERTAIN**: my own judgement or memory, not checked.

All spike code, outputs and logs are in
`spikes/coordination/`
(below shortened to `$SPIKE`; the full absolute paths are listed in section 10).

---

## 0. TL;DR recommendation

| Decision | Recommendation | Key evidence |
|---|---|---|
| Team shape | **3 scouts + 1 coordinator** (locked by T-SIM-1), but code is written for **N scouts**. "1 head + 2 sub-drones" is the same architecture with N=2. | With 2 scouts, a single failure halves capacity. Only 40–54% of fault runs reach 95% coverage within 1.5× the nominal time, against 92–97% with 3 scouts (VERIFIED, 420-run sweep, section 6.2). |
| Coordinator role | **High-altitude relay + fusion/planning node** ("overwatch relay"). It flies a station-keeping orbit above the scouts' layer, acts as the only radio hub (range-limited scout↔coordinator links), merges tags, tracks coverage and assigns tasks. It does **not** sweep. | Published SAR work separates roles by altitude: high-altitude overview/relay, low-altitude detail (SOURCED, snippets, section 1). Range-limited links make comms loss physical: a scout out of range, a coordinator blackout or a coordinator failure. |
| Coverage planner | **Own code (~300 lines), DARP-like**: balanced geodesic Voronoi partition (additive weights on BFS distance) plus a boustrophedon sweep per region, with BFS transits that never enter obstacle/NFZ cells. | 100% final coverage in 420/420 runs, 0 NFZ violations, partition imbalance ≤ 4.2% (VERIFIED). DARP-Python itself is CC BY-NC 4.0 and pins numpy 1.20 / numba 0.54 / OpenCV 4.5, which have no Python 3.13 builds at those versions (VERIFIED by reading). |
| Failure reassignment | Heartbeat timeout, then **replan the uncovered cells among survivors**. Compute both "global repartition" and "orphan-only split" and keep the plan with the shorter predicted completion. | 3 scouts: when T_max = 1.1 × (worst nominal t95 per map size), best-of-two meets T-FAULT-2 in 90/90 spike runs. Global-only and orphan-only each meet it in 89/90 (VERIFIED, section 6.2). |
| Allocator | **Hungarian** (`scipy.optimize.linear_sum_assignment`), one confirm task per free scout per round, with geodesic detour cost. Greedy as a baseline. CBBA is not needed. | Greedy was suboptimal in 18.6% of 500 instances (up to 1.75× cost). Hungarian takes < 0.04 ms (VERIFIED). |
| Comms model | Per-link channel: range gate + Bernoulli loss (optional Gilbert–Elliott bursts) + delay jitter + scheduled blackouts. All randomness comes from seeded per-link RNGs. | Section 4. |
| Failure detection | **Telemetry at 5 Hz doubles as heartbeat, timeout 3 s**. Suspect a scout only if some other scout was heard within the timeout, so a coordinator blackout is not read as scout failures. Tasks are resent at 5 Hz until ACK. | At 30% i.i.d. loss: 0 false alarms in 100 × 3-scout × 30-min Monte Carlo runs; conservative closed-form bound 0.003 per mission. At 1 Hz heartbeats, the same 3 s timeout gives 147 false alarms per scout-hour (VERIFIED, section 4.3). |
| Separation | **Altitude layering for coordinator vs scouts**. **Disjoint sectors plus a CBF safety filter** (own code, scipy QP) for scout↔scout during transits and confirm tasks. Neighbour state comes from simulated local sensing, **not** the lossy coordinator channel. pyrvo (ORCA) is the alternative. | CBF and ORCA both kept ρ > 0 in 60/60 random crossings with fresh state. CBF fails with 1 s stale state (ρ_min = −4.9 m). ORCA deadlocked in the symmetric 4-drone swap (VERIFIED, section 5). |
| Framework | **Plain Python, deterministic discrete-time sim** (no ROS) for the coordination layer. | T-FORM-3 needs ≥ 200 sims per spec and T-SIM-4 needs the matrix in < 3 h on 4 CPU cores. The planner+sim spike ran 420 missions in 196 s (VERIFIED). ROS 2 stacks need apt/ROS installs that are not present here: no ROS, and the Docker daemon is not running (VERIFIED). |

---

## 1. Role of the coordinator drone (Q1)

### What published multi-UAV SAR work does

All entries below are SOURCED from search snippets only. The pages could not be opened from this session.

- **Search drones + relay drones.** Yanmaz (2023, *Ad Hoc Networks*), "Joint or decoupled optimization: Multi-UAV path
  planning for search and rescue". Search drones look for a target while relay drones keep a chain to the ground station. The paper proposes joint planning for the searchers and decoupled planning for the relays.
  https://eresearch.ozyegin.edu.tr/handle/10679/8769 (snippet)
- **Mobile relay for a searching team.** "Communication provision for a team of remotely searching UAVs: a mobile
  relay approach". One UAV acts as a delay-tolerant relay between a base station and the searching UAVs.
  https://research-portal.uws.ac.uk/en/publications/communication-provision-for-a-team-of-remotely-searching-uavs-a-m/ (snippet)
- **Relay positioning.** Linköping AIICS, RSS 2010 paper on positioning UAVs as relays between a base and a survey UAV. A single
  relay can keep line of sight to both. https://www.ida.liu.se/divisions/aiics/publications/RSS-2010-Positioning-Unmanned-Aerial.pdf (snippet; full title not visible)
- **Relay selection.** Zhu et al., *Applied Sciences* 7(1):8 (2017): connectivity maintenance by selecting multiple relay UAVs.
  https://mdpi.com/2076-3417/7/1/8 (snippet)
- **High-altitude explorer + low-altitude inspectors.** Southampton ORCHID material by Teacy, Wu, Baker and Beck. A fast high-altitude UAV
  explores. Low-altitude UAVs hover over candidate incidents for detail and are assigned by max-sum.
  https://web-archive.southampton.ac.uk/www.orchid.ac.uk/wp-content/uploads/2013/10/Mosaic_Teacy_Wu_Baker_Beck.pdf
  (snippet; the search tool called it a project document/slide deck, so treat it as illustrative)
- **Altitude for resolution and comms.** An air–ground collaboration paper (arXiv 2505.09108) notes that UAVs trade resolution for altitude and that
  "high-altitude UAVs can act as obstacle-free communication nodes". https://arxiv.org/pdf/2505.09108 (snippet)
- **Maritime SAR.** AutoSOS (arXiv 2005.03409) appeared in the same search. The summary attributed "higher-flying UAVs doing reconnaissance, others lower to classify" to "a maritime SAR paper", so the attribution is **UNCERTAIN**. https://arxiv.org/pdf/2005.03409 (snippet)
- **Mesh networking.** CPSwarm SAR scenario: mixed UAV + rover swarm with a meshed ad-hoc network. A drone sends the casualty position to rovers and the
  control station. https://www.cpswarm.eu/index.php/scenarios/swarm-drones/ (snippet)
- **Multi-UAV SAR system.** Scherer et al., DroNet 2015, https://pervasive.uni-klu.ac.at/BR/pubs/2015/Scherer_DRONET2015.pdf (snippet).
  The title "An Autonomous Multi-UAV System for Search and Rescue" is from my memory: **UNCERTAIN**.

**Pattern (my synthesis, UNCERTAIN as a generalisation).** Heterogeneity in SAR teams comes from *altitude/sensor/role* splits:

- a high-altitude overview/relay node;
- low-altitude detail sensing.

It does not come from a "pure logic" leader. A coordinator that is only a logic node is a ground station in disguise. Its "comms loss" would then be an arbitrary switch, not a physical effect.

### Options compared

| Role | Makes "heterogeneous" real? | Comms-loss physically meaningful? | Cost |
|---|---|---|---|
| Pure logic node (anywhere) | No: identical airframe, just software | No: loss is an arbitrary flag | lowest |
| **Relay at higher altitude, longer range, fusion + planning** | Yes: different altitude layer, radio role, no search camera duty | **Yes**: scouts reach each other only through it; range limit; its blackout or failure cuts everyone off | low (one extra kinematic agent + range-gated channel) |
| Overwatch camera (wide FOV, low resolution) | Yes | Partly | High: a second perception pipeline, and a second detector under T-PER-1 |

### Recommendation

The coordinator is a **"high-altitude relay + fusion node"**:

- It flies at its own altitude layer, e.g. `z_c = 80 m` against scouts at the survey altitude set by perception (e.g. 30–40 m). All numbers here are placeholders for the sim/perception agents.
- It holds a **station point** that minimises the maximum 3D distance to the scouts' sector centroids. Ties go to the map centre. The point is projected outside NFZs. It recomputes the station after every reassignment and flies there at cruise speed.
- It is the **only** message hub. Scout↔coordinator links exist only within range `R_sc`. `R_sc` is chosen so the coordinator at its station covers the whole map, but a scout in a far corner loses link when the coordinator is off-station, in blackout, or failed.
- The overwatch camera is an optional stretch goal. I recommend against it for the 5-week timeline.

---

## 2. Coverage path planning with obstacles and NFZs (Q2)

### Existing implementations (VERIFIED by cloning and reading; none executed)

| Repo | What | License | Last commit | Py 3.13? (from reading deps) | Reuse verdict |
|---|---|---|---|---|---|
| [alice-st/DARP](https://github.com/alice-st/DARP) | DARP partition + STC paths, Python | **CC BY-NC 4.0** | 2024-08-26 | `Dependencies.sh` pins numpy==1.20, numba==0.54.1, opencv-python==4.5.4.60, scipy==1.7.3. Those pinned versions have no cp313 builds (**UNCERTAIN** in detail, but numpy 1.20 predates 3.13 by years). Uses **Euclidean** distance to initial positions and `sys.exit(6)` if free space has more than one connected component. Our NFZ maps routinely create enclosed pockets. | Read for ideas only. Non-commercial licence plus old pins plus a hard exit on disconnected maps. |
| [athakapo/DARP](https://github.com/athakapo/DARP) | original Java DARP | CC BY-NC 4.0 | 2024-09-29 | Java | Reference only |
| [reso1/MSTC-Star](https://github.com/reso1/MSTC-Star) | MSTC*, balanced spanning-tree coverage (ICRA'21) | **GPL-3.0** | 2025-04-24 | heavy deps (pytorch, rasterio, opencv, skimage, per search snippet) | No: GPL plus heavy deps |
| [18alantom/CoveragePathPlanning](https://github.com/18alantom/CoveragePathPlanning) | DARP, STC, boustrophedon, wavefront notebooks | **no license file**, so all rights reserved | 2022-09-20 | notebooks | No (licence) |
| [winwinashwin/Multi-Robot-Coverage-Planning](https://github.com/winwinashwin/Multi-Robot-Coverage-Planning) | BCD on occupancy grid, ROS/Gazebo | MIT | 2023-01-04 | ROS | Ideas only (ROS-bound) |
| [kasperg3/trajgenpy](https://github.com/kasperg3/trajgenpy) | polygon sweep (ETH polygon_coverage_planning bindings) | not checked | not checked | needs CGAL + pybind11 build (snippet) | No: native build cost |

The DARP paper is Kapoutsis, Chatzichristofis and Kosmatopoulos, "DARP: Divide Areas Algorithm for Optimal Multi-Robot Coverage Path Planning", *J. Intell. Robotic Syst.* 86(3–4):663–680, 2017 (SOURCED, DBLP snippet https://dblp.uni-trier.de/pid/16/1418.html; DOI not obtained).

### Recommended method (implemented and tested in the spike)

`$SPIKE/src/cov.py`, own code, about 300 lines, numpy/scipy/shapely only:

1. **Grid and reachability.** Obstacles and NFZ polygons are rasterised **conservatively**: any cell whose square touches an NFZ polygon is NFZ.
   The reachable set is the 4-connected free component that contains the launch pad. Enclosed pockets are excluded.
2. **Partition: balanced geodesic Voronoi (DARP-like).** Each cell goes to `argmin_k d_bfs(seed_k, c) + w_k`. The additive weights `w_k` are
   tuned iteratively until workloads (cells + transit) are within 1–4%.
   - **Connectivity property.** With additive weights on a geodesic distance, every cell's shortest path back to its seed stays in the same region (ties aside).
     So regions are connected without DARP's connectivity multiplier.
   - Seeds come from a cheap geodesic k-means. Regions are matched to scouts with the Hungarian algorithm (scipy) on transit distance.
3. **Paths: boustrophedon.** Horizontal row runs inside the region are visited greedily, entering each run from its nearer end. Transits use BFS through reachable cells only, so they never touch obstacle or NFZ cells.
4. **Replan after failure.** Two strategies are implemented:
   - **global**: repartition *all* uncovered reachable cells among survivors, seeded at their *current positions*. This is DARP's original formulation.
   - **orphan**: split only the dead scout's uncovered cells among survivors and append them after each survivor's own sweep.

**NFZ guarantee (VERIFIED numerically + argument).** Consecutive waypoints are 4-adjacent free cell centres. Their connecting segment lies inside two cell squares, and neither square touches an NFZ polygon. So the distance from any flown segment to any NFZ polygon is ≥ 0.5 cell. The measured minimum over test runs was **0.529 cells** (`$SPIKE/out/nfz_margin_check.txt`).

In metres, the NFZ STL robustness is therefore ≥ 0.5·cell_size − tracking_error. This is what makes T-FORM-2 (NFZ part) provable rather than hoped for.

**Important for the scorer (T-COORD-2).** "Reachable cells" must be computed by **the same function** in the planner and the scoring script: conservative NFZ raster, plus connectivity to the base. If the scorer instead counts cells whose *centres* are outside the NFZ, some cells become "reachable" that the planner never visits. Coverage could then drop below 95% for a purely definitional reason.

---

## 3. Task allocation: search + confirmation, reallocation (Q3)

- **Search tasks** are the sector assignments from section 2 (one per scout, re-issued on failure).
- **Confirm tasks** are created by the coordinator for fused tags with `c_low ≤ conf < c_high` (T-COORD-3).

**Allocation.** Each allocation round (e.g. every 1 s of sim time, or on a new confirm task):

- Build a cost matrix over free alive scouts × open confirm tasks. `cost = 2·d_bfs(scout, target) + hover_time` is the detour from the scout's current sweep position.
- Solve it with `scipy.optimize.linear_sum_assignment`. It handles rectangular matrices; unassigned tasks wait for the next round.
- Each scout takes at most one confirm task at a time. It leaves its sweep at path index `i`, flies a BFS path to the target, hovers or re-images, returns to index `i` and continues.

**Deadline and failure handling.**

- `deadline = issue_time + 2 × planned_detour + margin`. A missed deadline puts the task back in the pool.
- A failed scout's pending tasks are put back in the pool **in the same event** as its sector reassignment (T-FAULT-1 counts both).

**Spike results (VERIFIED, `$SPIKE/out/allocator_summary.json`)**, 500 random instances, 3 scouts, 1–6 tasks, 50×50 map:

- Greedy (lowest-cost pair first) was suboptimal in **18.6%** of instances. Mean cost ratio was 1.026; worst was **1.75×**.
- Hungarian took ≤ 0.032 ms per call.
- Both are deterministic. Greedy needs an explicit tie-break; the spike uses lowest index.

**CBBA.** Not recommended as the primary allocator. The architecture is centralised at the coordinator, and CBBA adds consensus rounds and harder-to-test convergence behaviour. Python implementations exist if the team wants a decentralised fallback during blackout (stretch):

- [zehuilu/CBBA-Python](https://github.com/zehuilu/CBBA-Python): MIT, last commit 2021-04-22, numpy + matplotlib, Python ≥ 3.7 per README. Its README cites Choi, Brunet and How, "Consensus-Based Decentralized Auctions for Robust Task Allocation", IEEE T-RO 25 (2009), https://ieeexplore.ieee.org/abstract/document/5072249 (VERIFIED by reading).
- [kasperg3/trajallocpy](https://github.com/kasperg3/trajallocpy): MIT, active (last commit 2026-05-16), `requires-python >= 3.10`, deps include `extremitypathfinder[numba]`, and it is focused on line-segment coverage tasks (VERIFIED by reading `pyproject.toml` / `requirements.txt`).

Neither was executed, per the safety rule.

**Tag merging (T-COORD-1), design only, not prototyped.**

- **Clustering.** Union-find over tags within `r_merge` metres. Set `r_merge` ≈ 2 × the median geotag error from the perception agent, ~5 m if T-PER-3's 3 m holds.
- **Fused location.** Confidence-weighted mean.
- **Fused confidence.** Noisy-OR `1 − Π(1 − c_i)` across *different* scouts or passes. Repeated detections in consecutive frames of one pass are correlated, so take their max instead.
- **States.** `CANDIDATE → CONFIRM_PENDING → CONFIRMED | REJECTED`. REJECTED means a confirm visit with the target in view produced no detection above `c_low`.
- Tune the thresholds on tuning seeds only (TARGETS rule 3).

---

## 4. Communication model, heartbeat failure detection, comms loss (Q4)

### 4.1 Channel model (recommended, implements T-COORD-4)

The channel is a Python object between every sender and receiver pair. All randomness comes from `np.random.default_rng(hash(scenario_seed, src, dst))`, so runs stay deterministic (T-SIM-2).

```
deliver(msg, t_send):
  if blackout(src, t) or blackout(dst, t): drop
  if dist3d(src, dst) > R(src, dst):       drop        # range gate (coordinator link range R_sc)
  if loss_model.lost():                     drop        # Bernoulli(p), or Gilbert–Elliott (p_mean, burst_s)
  arrive at t_send + d_base + U(0, jitter)              # may reorder; receivers drop stale by (epoch, seq)
```

- Configurable: `p_loss`, `jitter`, `d_base`, `R_sc`, blackout intervals per node, and loss model type.
- Gilbert–Elliott is the standard two-state burst model. A Python reference exists in sim2net (SOURCED, snippet, https://sim2net.readthedocs.io/en/latest/packages/packet_loss.html). A UAV link measurement study reports that burst structure matters more than mean loss for TCP throughput (SOURCED, snippet, https://www.eecs.harvard.edu/~htk/publication/2010-milcom-kung-lin-lin-tarsa-vlah-hague-muccio-poland-suter.pdf).
- **Collision-avoidance neighbour state is NOT sent over this channel.** It is modelled as onboard local sensing within ~50 m at 10 Hz. Without this, a comms-loss experiment would turn into a collision experiment; see section 5. This is a modelling assumption that must be stated in the report.

### 4.2 Messages (dataclasses; JSON-serialisable for the trace)

| Message | Direction | Rate | Fields |
|---|---|---|---|
| `Telemetry` (**doubles as heartbeat**) | scout→coord | 5 Hz | `drone_id, timestamp, seq, x, y, z, vx, vy, vz, status, task_id, path_index, battery` |
| `Heartbeat` (coordinator beacon) | coord→scouts | 5 Hz | `drone_id, timestamp, seq, epoch, station_xy` |
| `Tag` | scout→coord | on detection, resent until ACK | `tag_id (drone_id:seq), drone_id, timestamp, x, y, sigma_xy, confidence∈[0,1], frame_ref, task_id` |
| `Task` | coord→scout | on (re)assignment, resent at 5 Hz until `TaskAck` | `task_id, epoch, type: search\|confirm, sector (cell-id list or run-length mask) \| target_tag_id + xy, assigned_scout, deadline, issued_at` |
| `TaskAck` | scout→coord | once per Task received | `task_id, epoch, drone_id, timestamp, accepted` |
| `Ack` (for Tag) | coord→scout | per Tag | `tag_id` |

- `status` ∈ `{IDLE, TAKEOFF, TRANSIT, SWEEP, CONFIRM, HOLD_NO_LINK, RTL, LANDED, FAILED}`.
- `path_index` lets the coordinator rebuild exactly which cells a scout has covered, without a separate coverage message. The sweep path is deterministic and the coordinator planned it.
- `epoch` increases at every replan. Scouts ignore any Task whose epoch is lower than their current one.

### 4.3 Heartbeat timeout choice (VERIFIED, `$SPIKE/out/comms_summary.json`, PNGs in section 10)

Setup: Monte Carlo, 3 scouts, 30-min mission, 100 trials, delay U(0, 0.3) s. The table gives false alarms per scout-hour.

| HB period | timeout | Bernoulli 10% | Bernoulli 30% | Gilbert–Elliott 10%, 4 s bursts | Gilbert–Elliott 30%, 4 s bursts |
|---|---|---|---|---|---|
| 1.0 s | 3 s | 18.1 | 147 | 56 | 192 |
| 1.0 s | 10 s | 0 | 0.02 | 3.3 | 12.1 |
| **0.2 s** | **3 s** | **0** | **0** | 26 | 90 |
| 0.2 s | 10 s | 0 | 0 | 0.13 | 0.35 |

- Detection latency p99 ≈ the timeout in every case.
- Closed-form conservative bound for i.i.d. loss with jitter: expected false alarms per mission ≤ `n·(1−p)·p^m·N` with `m = ceil((τ − jitter)/HB) − 1`. At HB = 0.2 s, τ = 3 s, p = 0.3 this gives 0.003 per mission (VERIFIED, computed). The Monte Carlo results stay under the bound.

**Recommendation.**

- Use telemetry at 5 Hz as the heartbeat, with **timeout 3 s**. Detection by ~3 s leaves the T-FAULT-1 budget (≤ 10 s after timeout) entirely for replanning and Task delivery.
- If the team chooses a bursty loss model, no timeout ≤ 10 s avoids false alarms. False positives must therefore be **harmless by design**:
  - A "dead" scout that reappears sends Telemetry with an old epoch.
  - The coordinator re-admits it with a fresh global replan.
  - Duplicate coverage costs time but never loses coverage.
- **Task delivery.** With resend-every-1 s until ACK at 30% loss, P(not delivered in 10 s) = 1.2×10⁻³ (closed form; Monte Carlo 1.3×10⁻³). With resend every 0.2 s the closed form is 0.51⁵⁰ ≈ 2×10⁻¹⁵ (computed, not simulated).
- **Blackout discrimination (T-FAULT-3).** The coordinator declares scout *s* failed only if *s* has been silent for > τ **and** at least one other scout was heard within the last τ. If all scouts go silent together, it logs `LINK_OUTAGE` and does not reassign. Two simultaneous scout deaths would be misread as an outage until one survivor is heard again. Accept and document this.
- An adaptive phi-accrual detector (Hayashibara et al., SRDS 2004; implemented e.g. in Apache Pekko, SOURCED, snippet, https://pekko.apache.org/japi/pekko/snapshot/org/apache/pekko/remote/PhiAccrualFailureDetector.html) is a possible upgrade. A fixed timeout is easier to state in STL and to test, so I recommend the fixed timeout.

### 4.4 What scouts do when the coordinator is unreachable

A scout enters `HOLD_NO_LINK` mode after no coordinator Heartbeat for τ_c = 3 s. Mission logic in that mode:

1. Keep executing the current Task (sector sweep). Sectors are pre-assigned, so **coverage continues during blackout**. This is why T-FAULT-3 is achievable.
2. Buffer Tags and keep the latest path_index (store and forward). Flush when the link returns. The coordinator drops duplicates by `tag_id`.
3. Do not self-assign confirm tasks (keeps the logic testable). At most, re-image its own low-confidence tags if they lie on its remaining path.
4. If the sector is finished and there is still no link, fly to the **rally point** (last coordinator station, else the launch pad), which is inside the range gate by construction, and loiter there. Physically, this restores the link.
5. If a scout dies *during* a blackout, it is detected once the link returns (the first heartbeat window with other scouts heard). Document that the T-FAULT-1 clock then starts at that timeout.

---

## 5. Collision avoidance and minimum separation (Q5)

### Layered design (recommended)

1. **Coordinator vs scouts: altitude layering.** The vertical gap (e.g. 80 m vs ≤ 40 m) is much larger than `d_min`, so separation holds whenever altitude-hold error < gap − d_min. During takeoff and landing, pads are spaced ≥ 2·d_min apart horizontally, and vertical climbs happen at the pads.
2. **Scouts vs scouts.** They must share the survey altitude, because the camera footprint and geotag model depend on altitude. During sweeps they are in **disjoint sectors**. The danger is **transits** (from the pad to a sector, and confirm detours through other sectors). The spike's planned paths show these crossings: the green transit through the blue sector in `coverage_before_failure.png`. A **CBF safety filter** runs on every scout at 10 Hz:
   - Objective: `min ||v − v_des||²` subject to `2(p_i−p_j)·(v_i−v_j) ≥ −γ(||p_i−p_j||² − R_safe²)` and speed bounds.
   - Activate only when a neighbour is within ~30 m, so cost is zero most of the time.
   - Fallback: if the QP is infeasible, hover.
   - This is the Robotarium "safety barrier certificate" formulation: [robotarium/robotarium_python_simulator](https://github.com/robotarium/robotarium_python_simulator), `rps/utilities/barrier_certificates.py::create_si_barrier_certificate`, MIT, cvxopt QP, last commit 2026-10-16 (VERIFIED by reading). My implementation is ~40 lines with scipy SLSQP.

### Spike (VERIFIED, `$SPIKE/out/separation_summary.json`, `separation_antipodal.png`)

Setup: planar single integrators, `d_min = 5 m`, `R_safe = 6 m`, `v_max = 5 m/s`, dt = 0.1 s. ρ is the STL robustness `min_t min_ij d_ij − d_min`.

| Scenario | none | ORCA (pyrvo 0.4.3) | CBF (own) |
|---|---|---|---|
| 4 drones antipodal swap | ρ = −5.0 (collision) | ρ = +1.0 but **deadlocked** (no arrival in 60 s) | ρ = +1.0, arrived in 52 s |
| 60 random crossings, fresh state | 50% ρ>0, min −4.82 | **100%**, min +1.00 | **100%**, min +1.00 |
| … neighbour state 0.5 s stale | 63% | 100%, min +0.98 | 100%, min +0.60 |
| … neighbour state 1.0 s stale | 65% | 100%, min +0.64 | **81.7%**, min **−4.94** |
| … 0.5 m position noise | 53% | 100%, min +0.19 | 100%, min +0.91 |

**Caveats.**

- The ORCA run steps all agents in one `RVOSimulator`, so every agent sees the *same* stale snapshot (centralised reciprocity). The CBF run is per-agent, using exact own state and stale neighbour state. The stale-state rows are therefore **not** apples-to-apples.
- Single-integrator only. If the sim agent uses acceleration-limited dynamics, use braking-distance margin or a higher-order CBF.

**Conclusions.**

- (a) Any method works with fresh neighbour state. Use `R_safe ≥ d_min + 2·v_max·latency + tracking_error`.
- (b) Neighbour state must not come over the lossy coordinator link, so use local sensing (section 4.1).
- (c) ORCA's symmetric deadlock is a **liveness** risk: it would show up in the coverage-by-deadline spec, not in separation. Break symmetry with a deterministic right-hand bias or a priority by drone id.
- (d) The CBF has a clean invariant: forward invariance of `h ≥ 0` under the stated assumptions. It is easy to explain in the formal-spec chapter, and falsification (T-FORM-3) can target exactly its assumptions: latency, noise and dynamics mismatch.

**pyrvo details** (VERIFIED: installed and run; metadata read).

- `pip install pyrvo` gave 0.4.3 with a cp313 manylinux wheel.
- It pulls `ir-sim` 2.12.0 (MIT) as a dependency even if unused.
- Classifier "Development Status :: 3 - Alpha".
- The wrapper's own license is not declared in its metadata. The repo ships a `LICENSES/` folder (Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0, CC0); the bundled RVO2 C++ sources carry SPDX Apache-2.0 headers.
- `pip install rvo2` → "No matching distribution found".
- ORCA is from van den Berg, Guy, Snape, Lin and Manocha (UNC). RVO2 C++ is Apache-2.0, https://gamma.cs.unc.edu/RVO2/ and github.com/snape/rvo2 (SOURCED, snippet).

**Recommendation.** CBF (own code, no new dependency, analysable). Keep pyrvo as a drop-in comparison for the report.

---

## 6. Hands-on results: partition, sweep, failure, reassignment

### 6.1 Demo (VERIFIED, `$SPIKE/out/coverage_demo_summary.json`)

Map: 50×50 grid, seed 7, 10% obstacle cells, 3 convex NFZ polygons, 2087 reachable cells, 3 scouts.

- **Partition.** Loads 756 / 742 / 731 (cells + transit offset), imbalance 1.7%, **1 connected component per region**. Initial planning: 1.3 s wall.
- **Paths.** Lengths 795 / 797 / 744 steps. All 4-adjacent, all in reachable cells. No-fault: 100% coverage at step 798.
- **Failure.** Scout 1 killed at step 279 (35%), detected at step 282 (3-step timeout).

| Strategy | Completion (makespan) | Ratio to no-fault | Final coverage |
|---|---|---|---|
| global replan | 1087 | 1.36 | 100% |
| orphan replan | 1047 | 1.31 | 100% |

NFZ/obstacle entries in any trail: **0**.

Figures:

- `coverage_before_failure.png`: partition with seeds, plus sweep paths.
- `coverage_after_failure.png`: post-failure repartition, plus flown trails with ✕ at the crash.
- `coverage_curves.png`: coverage vs time.

### 6.2 Sweep (VERIFIED, `$SPIKE/out/coverage_sweep.csv`, `coverage_sweep_summary.json`, `tmax_slack_analysis.txt`)

Setup:

- Grids: small 30×30, medium 50×50, large 80×80. 10 spike seeds (100–109, **not** the project's held-out seeds).
- k ∈ {2, 3} scouts; 3 random kill times per (map, seed, k), uniform in [0, nominal t95); detection delay 3 steps.
- Total: 420 runs, **196 s wall on 4 cores**. Every run reached 100% final coverage; 0 NFZ violations; max no-fault partition imbalance 4.2%.

t95 is the time to 95% reachable coverage. Ratio = fault t95 / no-fault t95 on the same map:

| k | strategy | mean | p90 | max | fraction ≤ 1.5 |
|---|---|---|---|---|---|
| 3 | global | 1.24 | 1.38 | 2.09 | 0.967 |
| 3 | orphan | 1.29 | 1.45 | 1.67 | 0.922 |
| 3 | best of two | n/a | n/a | 1.67 | 0.967 |
| 2 | global | 1.52 | 1.86 | 2.02 | 0.422 |
| 2 | orphan | 1.56 | 1.94 | 2.09 | 0.400 |

- **Early kills dominate.** Mean ratio for kills in the first 20% of the mission: 1.78 (global, k=3) and 1.59 (orphan, k=3). Kills after 60%: ~1.12–1.15.
- **Lower bound.** Losing 1 of 3 scouts at t≈0 means survivors carry 3/2 of the work, so the ratio is ≥ 1.5 plus transit, whatever the planner. With 2 scouts it is ≥ 2.

**T-FAULT-2 as actually written.** T_max is fixed per map size, and the criterion is "≥ 95% within 1.5 × T_max". Take T_max = s × (max no-fault t95 over seeds for that size). Fraction of fault runs passing:

| s | k=3 global | k=3 orphan | k=3 best-of-two | k=2 best-of-two |
|---|---|---|---|---|
| 1.00 | 0.967 | 0.933 | 0.967 | 0.544 |
| 1.10 | 0.989 | 0.989 | **1.000** | 0.656 |
| 1.20 | 0.989 | 1.000 | 1.000 | 0.922 |

"Best of two" is computed post hoc from both runs. In this deterministic kinematic sim, a planner that compares predicted remaining path lengths would make essentially the same choice. **UNCERTAIN**: it optimises makespan, not t95.

**Implications.**

1. **3 scouts are needed** for T-FAULT-2 with reasonable slack. "1 head + 2 sub" needs T_max ≈ 1.35 × nominal to pass.
2. **T_max must include slack over the nominal t95**, set on tuning seeds before evaluation. ~10% made the k=3 fault target pass in every spike run. T-COORD-2 also needs slack, because no-fault t95 varies across seeds (medium: 731–774 steps, ~6%), and confirm-task detours add time.
3. **Confirm detours and real dynamics** (turns, acceleration) are **not** in this spike. Re-measure the ratio in the real sim before fixing T_max.
4. **Runtime.** Python replan wall time was ≤ 7.4 s on 80×80; initial plan ≤ 11 s. Sim time is unaffected if planning is treated as instantaneous. Otherwise vectorise the BFS (e.g. `scipy.sparse.csgraph`), since the boustrophedon greedy step runs one BFS per row run.

Time units: 1 step = one cell move = `cell_size / v`. Example: 20 m cells at 5 m/s give 4 s/step. Cell size should equal the camera swath width minus overlap, which the perception agent decides.

---

## 7. Framework choice (Q6)

| Option | What it needs here | Fit |
|---|---|---|
| **Aerostack2** | ROS 2 **Humble / Ubuntu 22.04**, per its README on docs.ros.org (SOURCED, snippet, https://docs.ros.org/en/humble/p/aerostack2/generated/program_listing_file__tmp_ws_src_aerostack2_README.md.html, https://github.com/aerostack2/aerostack2). Apt install `ros-humble-aerostack2` or Docker images (snippet, https://github.com/aerostack2/demo_ROSConES25). | Container is **Ubuntu 24.04** (VERIFIED). The **Docker daemon is not running** (VERIFIED: no `/var/run/docker.sock`). Not feasible without a different machine. |
| **MRS UAV System** | ROS 2 **Jazzy** debs from the MRS PPA, `RMW_IMPLEMENTATION=rmw_zenoh_cpp`. The documented check is a *one-drone* tmux session (SOURCED, snippet, https://ctu-mrs.github.io/docs/installation/ros2-installation). | Matches Ubuntu 24.04, but needs sudo apt ROS + PPA and a full control stack per UAV. Real-time-bound, so far too slow for ≥ 200 falsification sims per spec (UNCERTAIN on exact speed). |
| **Crazyswarm2** | ROS 2, `crazyflie_sim` SIL backend (SOURCED, snippet, https://github.com/IMRCLab/crazyswarm2, https://docs.ros.org/en/ros2_packages/humble/api/crazyflie_sim) | Indoor nano-quadcopter scale. Wrong domain for outdoor SAR maps. |
| **PX4 multi-vehicle** | Gazebo (Gz), Linux only, **one PX4 SITL instance per vehicle**, each in its own terminal (SOURCED, snippet, https://docs.px4.io/main/en/sim_gazebo_gz/multi_vehicle_simulation.html) | 4 SITL + Gazebo on 4 CPU cores with no GPU. Near real-time at best (UNCERTAIN), which conflicts with T-SIM-4 (matrix < 3 h) and T-FORM-3. |
| **Plain Python** (recommended) | numpy/scipy/shapely (all have cp313 wheels; VERIFIED, installed) | Deterministic, seedable (T-SIM-2), unit-testable (T-EVAL-2). The spike ran 420 missions in 196 s (VERIFIED). `pybullet` has **no cp313 wheel** (VERIFIED: `pip download --only-binary=:all: pybullet` failed). |

**Budget arithmetic for T-FORM-3.** 4 specs × 200 sims = 800 missions. At real time and ~30 sim-min each, that is 400 h. Only a faster-than-real-time Python sim fits. The sim agent owns the simulator decision. From the coordination side: keep every coordination module a pure function of (state, inbox) → (actions, outbox), with no ROS types, so it can later be wrapped in ROS 2 if anyone wants a demo.

---

## 8. Recommended architecture

```mermaid
flowchart LR
  subgraph Coordinator["Coordinator drone (z = z_c, relay + fusion)"]
    FD[Failure detector<br/>timeout 3 s, outage rule]
    TF[Tag fusion<br/>cluster + noisy-OR + states]
    CP[Coverage planner<br/>balanced geodesic partition<br/>+ boustrophedon]
    AL[Allocator<br/>Hungarian on detour cost]
    CT[Coverage tracker<br/>from path_index]
    ST[Station keeping]
  end
  subgraph Channel["Comms channel model (seeded)"]
    CH[range gate · loss · jitter · blackout]
  end
  subgraph Scout["Scout i (z = z_s), i = 1..N"]
    EX[Task executor<br/>SWEEP / CONFIRM / HOLD_NO_LINK / RTL]
    PER[Perception + geotag]
    SF[CBF safety filter<br/>local sensing of neighbours]
  end
  Scout -- Telemetry 5 Hz / Tag / TaskAck --> CH --> Coordinator
  Coordinator -- Heartbeat 5 Hz / Task / Ack --> CH --> Scout
  PER --> EX --> SF --> DYN[(Sim dynamics)]
  FD --> CP --> AL
  TF --> AL
  CT --> CP
```

ASCII fallback:

```
          +---------------- Coordinator (high altitude, relay + fusion) -----------------+
          | FailureDetector -> CoveragePlanner(partition+sweep) -> Allocator(Hungarian)  |
          | TagFusion(merge, confirm states)   CoverageTracker(path_index)  StationKeep  |
          +---------------------------------------^--------------------|-----------------+
                       Telemetry/Tag/TaskAck      |                    | Heartbeat/Task/Ack
                                         +--------+--------------------v--------+
                                         | Channel: range, loss, jitter, blackout|
                                         +--------^--------------------|--------+
          +-------------------- Scout i (survey altitude), i = 1..N ---v-----------------+
          | Perception+Geotag -> TaskExecutor(SWEEP|CONFIRM|HOLD_NO_LINK|RTL)            |
          |                     -> CBF safety filter (neighbour state by local sensing)  |
          +-------------------------------------> sim dynamics <--------------------------+
```

**Event timeline for a scout failure (T-FAULT-1):**

1. Crash at t₀.
2. Last telemetry at ≤ t₀. Timeout fires at t_d ≤ t₀ + 3 s (+ jitter).
3. **Same tick:**
   - mark the scout FAILED;
   - put its pending confirm tasks back in the pool;
   - compute global and orphan plans and keep the shorter;
   - bump the epoch;
   - send a Task to each survivor;
   - log a `REASSIGN` event (timestamp).
4. TaskAck arrives within a few 0.2 s resend periods.
5. Log both `t_reassign_issued − t_d` and `t_ack − t_d`, and report the stricter one against the 10 s bound.

**STL specs this architecture makes provable or testable** (for the formal-methods agent):

- `G[0,T] min_{i<j} ||p_i − p_j|| ≥ d_min` (CBF invariant + altitude layers).
- `G[0,T] dist(p_i, NFZ) ≥ 0`. The ≥ 0.5-cell margin by construction gives positive robustness.
- `F[0,T_max] coverage ≥ 0.95`.
- `G (failed_i → F[0,τ+10] reassigned_i)`.

---

## 9. Risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| 1 | Early scout death pushes the fault t95 ratio to 1.6–2.1× | T-FAULT-2 fails if T_max has no slack | Set T_max ≈ 1.1 × the worst nominal t95 on tuning seeds; use best-of-two replan; keep 3 scouts. Re-measure with real dynamics and confirm detours. |
| 2 | Bursty loss → heartbeat false alarms | Wasted replans; T-FAULT-1 log noise | 5 Hz heartbeats; idempotent rejoin via epochs; document which loss model T-FAULT-3 uses |
| 3 | Separation depends on fresh neighbour state | T-FORM-2 violation if state comes over the lossy link (CBF ρ = −4.9 m at 1 s staleness) | Local-sensing assumption; `R_safe ≥ d_min + 2·v_max·latency + tracking error` |
| 4 | Deadlock (ORCA showed it; CBF can too in perfectly symmetric cases) | Coverage deadline missed | Deterministic symmetry breaking (right-hand bias / id priority); falsifier should search symmetric crossings |
| 5 | Dynamics mismatch (spike = single integrator) | CBF guarantee no longer holds | Higher-order CBF or braking margin once the sim agent fixes dynamics |
| 6 | "Reachable cell" definition differs between planner and scorer | Coverage < 95% for definitional reasons | One shared function: conservative NFZ raster + base connectivity |
| 7 | Python planning time on large maps (≤ 11 s initial, ≤ 7.4 s replan, wall) | Slower matrix / falsification; T-FAULT-1 only if planning consumes sim time | Vectorise BFS; cache distance fields |
| 8 | Literature claims seen only as snippets | T-DEL-2 (no unsupported citations) | A human must open each "(snippet)" link before citing |
| 9 | Scout dies during a coordinator blackout | Detection delayed by the blackout length | State it explicitly; T-FAULT-1 clock starts at the post-blackout timeout |

---

## 10. Artifacts (absolute paths)

Code (own, MIT-compatible, numpy/scipy/shapely/matplotlib/pyrvo):

- `spikes/coordination/src/cov.py`
- `spikes/coordination/src/demo_coverage.py`
- `spikes/coordination/src/sweep_coverage.py`
- `spikes/coordination/src/separation_spike.py`
- `spikes/coordination/src/comms_spike.py`
- `spikes/coordination/src/allocator_spike.py`

Images:

- `spikes/coordination/out/coverage_before_failure.png`
- `spikes/coordination/out/coverage_after_failure.png`
- `spikes/coordination/out/coverage_curves.png`
- `spikes/coordination/out/separation_antipodal.png`
- `spikes/coordination/out/heartbeat_timeout_tradeoff_hb1.0s.png`
- `spikes/coordination/out/heartbeat_timeout_tradeoff_hb0.2s.png`

Data and logs:

- `spikes/coordination/out/coverage_demo_summary.json`
- `spikes/coordination/out/coverage_sweep.csv`
- `spikes/coordination/out/coverage_sweep_summary.json`
- `spikes/coordination/out/tmax_slack_analysis.txt`
- `spikes/coordination/out/separation_summary.json`
- `spikes/coordination/out/comms_summary.json`
- `spikes/coordination/out/allocator_summary.json`
- `spikes/coordination/out/nfz_margin_check.txt`
- `spikes/coordination/commands_log.txt` (exact commands, versions, errors, cloned repo commits)

Environment: Python 3.13.18, numpy 2.5.4, scipy 1.18.1, shapely 2.2.0, networkx 3.7, matplotlib 3.11.2, pyrvo 0.4.3, ir-sim 2.12.0. Venv: a local venv.

## 11. Reuse table

| Component | Source | License | Reuse mode | Work |
|---|---|---|---|---|
| Partition + sweep + replan | own `cov.py` (DARP idea cited, no DARP code copied) | ours | adopt into repo | ~1–2 days to harden: tests, vectorised BFS, metre units |
| Hungarian | `scipy.optimize.linear_sum_assignment` | BSD-3 (scipy) | dependency | trivial |
| CBF safety filter | own (formulation as in Robotarium `create_si_barrier_certificate`, MIT) | ours | adopt | ~1 day incl. tests |
| ORCA (comparison) | `pyrvo` 0.4.3 on PyPI, RVO2 core Apache-2.0 | wrapper licence undeclared in metadata | optional dependency for an ablation | hours |
| CBBA (stretch) | zehuilu/CBBA-Python (MIT) / trajallocpy (MIT) | MIT | vendor if needed | days; not recommended |
| DARP reference | alice-st/DARP, athakapo/DARP | CC BY-NC 4.0 | cite only | n/a |

## 12. Sources

GitHub repos: VERIFIED, cloned and read; commits in `commands_log.txt`.

- https://github.com/alice-st/DARP
- https://github.com/athakapo/DARP
- https://github.com/reso1/MSTC-Star
- https://github.com/18alantom/CoveragePathPlanning
- https://github.com/winwinashwin/Multi-Robot-Coverage-Planning
- https://github.com/zehuilu/CBBA-Python
- https://github.com/kasperg3/trajallocpy
- https://github.com/hanruihua/pyrvo
- https://github.com/robotarium/robotarium_python_simulator

PyPI: VERIFIED by `pip`. https://pypi.org/project/pyrvo/ ; `rvo2` not found; `pybullet` has no cp313 wheel.

Search snippets only: page not opened; open before citing.

- DARP citation: https://dblp.uni-trier.de/pid/16/1418.html
- CBBA paper: https://ieeexplore.ieee.org/abstract/document/5072249 (link taken from the CBBA-Python README)
- Yanmaz 2023: https://eresearch.ozyegin.edu.tr/handle/10679/8769
- Mobile relay: https://research-portal.uws.ac.uk/en/publications/communication-provision-for-a-team-of-remotely-searching-uavs-a-m/
- RSS 2010 relay positioning: https://www.ida.liu.se/divisions/aiics/publications/RSS-2010-Positioning-Unmanned-Aerial.pdf
- Relay selection: https://mdpi.com/2076-3417/7/1/8
- Southampton ORCHID: https://web-archive.southampton.ac.uk/www.orchid.ac.uk/wp-content/uploads/2013/10/Mosaic_Teacy_Wu_Baker_Beck.pdf
- Air–ground collaboration: https://arxiv.org/pdf/2505.09108
- AutoSOS: https://arxiv.org/pdf/2005.03409
- CPSwarm: https://www.cpswarm.eu/index.php/scenarios/swarm-drones/
- Scherer DroNet 2015: https://pervasive.uni-klu.ac.at/BR/pubs/2015/Scherer_DRONET2015.pdf
- SSRR 2016 heterogeneous area coverage (not used for any claim): https://www.ida.liu.se/divisions/aiics/publications/SSRR-2016-Area-Coverage-Heterogeneous.pdf
- RVO2: https://gamma.cs.unc.edu/RVO2/
- Robotarium paper: https://arxiv.org/pdf/1609.04730
- Phi-accrual: https://pekko.apache.org/japi/pekko/snapshot/org/apache/pekko/remote/PhiAccrualFailureDetector.html
- Gilbert–Elliott: https://sim2net.readthedocs.io/en/latest/packages/packet_loss.html
- UAV channel bursts: https://www.eecs.harvard.edu/~htk/publication/2010-milcom-kung-lin-lin-tarsa-vlah-hague-muccio-poland-suter.pdf
- Aerostack2: https://github.com/aerostack2/aerostack2 and https://docs.ros.org/en/humble/p/aerostack2/generated/program_listing_file__tmp_ws_src_aerostack2_README.md.html and https://github.com/aerostack2/demo_ROSConES25
- MRS UAV System: https://ctu-mrs.github.io/docs/installation/ros2-installation
- Crazyswarm2: https://github.com/IMRCLab/crazyswarm2 and https://docs.ros.org/en/ros2_packages/humble/api/crazyflie_sim
- PX4 multi-vehicle: https://docs.px4.io/main/en/sim_gazebo_gz/multi_vehicle_simulation.html
- Boustrophedon repos seen in search: https://github.com/Greenzie/boustrophedon_planner and https://github.com/kasperg3/trajgenpy
