# 05: Formal specification, STL monitoring and falsification

Author: formal-methods research agent. Date: 2026-10-31. Covers M4 and targets T-FORM-1/2/3 and T-FAULT-1/2/3.

Labels used below: **VERIFIED** means I ran it in this container and the output file is listed. **SOURCED** means a URL from a search result or a page I opened. **UNCERTAIN** means it is neither and should be checked.

All spike code and outputs are in
`spikes/formal/`
(written `$F/` below).

---

## 0. Summary and recommendation

| Role | Recommended | Why |
|---|---|---|
| STL monitor (T-FORM-1) | **RTAMT 0.4.10** (`rtamt`, BSD-3), discrete-time offline monitor on 10 Hz logs | It is maintained (PyPI release 2026-09-19, commits through 2026-09-20). It has a text STL syntax with past and future operators, bounded windows in seconds, `rise`/`fall`, arithmetic, `abs`/`pow`, and quantitative robustness. Its robustness matched an independent numpy computation on every spec that had one, and matched argus on the separation and NFZ specs (VERIFIED). |
| Falsification framework (T-FORM-3) | **PSY-TaLiRo 3.2.0** (`psy-taliro`, BSD-3) with RTAMT as its monitor | This is the Python successor of S-TaLiRo (SOURCED). It is maintained (release 2026-09-29). It has a black-box model API, built-in UniformRandom and DualAnnealing, and a small `Optimizer` base class that wraps CMA-ES or Optuna in about 20 lines (VERIFIED). |
| Search method | **Optuna TPE or CMA-ES (`cma` 4.5.0)**, always with a **uniform-random baseline** at the same budget | On a hard toy instance at 200 simulations, TPE falsified 19/20 runs and CMA-ES 18/20. Uniform random falsified 4/20 and dual annealing 7/20 (VERIFIED). |
| Python version | **Python 3.12** for the formal-methods tooling (`uv python install 3.12`) | RTAMT 0.4.10 and PSY-TaLiRo 3.2.0 declare `Requires-Python <3.13`. On the system Python 3.13, `import rtamt` fails with `ModuleNotFoundError: No module named 'typing.io'` (VERIFIED). Offline monitoring reads logs, so the simulator itself can stay on 3.13. |

Main design decisions this report asks the team to adopt:

1. The simulator logs a **fixed 10 Hz signal table** per run (schema in section 5) plus an event log. Every spec is monitored **offline** from that file by one script, so "monitor output per run" (T-FORM-1) is a by-product of every run.
2. **Timing requirements are logged as "age" clocks**, for example `orphan_age`, so that robustness is in seconds of slack. The textbook event-triggered STL form (`rise(...) -> eventually[0:10] ...`) is kept as a cross-check. Section 4 explains why.
3. Each spec has its own robustness value, in its own units (m, s, or coverage fraction). **Do not conjoin specs with different units into one number.**
4. The toy counterexample (section 7.3) found a real design hazard. When a failed scout's sector is reassigned, the replacement scout flies toward where a silent, drifting failed scout is. **The coordination agent must define what a "killed" scout does physically.** It either leaves the airspace (`alive=0`), or it is treated as an obstacle whose uncertainty radius grows.

---

## 1. Course alignment (USC CSCI 513)

What I could establish:

- **Instructor.** USC Schedule of Classes listings for CSCI 513 "Autonomous Cyber-Physical Systems" (4 units) name **Jyotirmoy (Jyo) Deshmukh**. Fall 2025, 2024 and 2023 show a Monday 2:00–5:20 pm lecture (SOURCED via search-result summaries of https://classes.usc.edu/term-20253/course/csci-513, https://classes.usc.edu/term-20243/course/csci-513, https://web-app.usc.edu/ws/soc_archive/soc/term-20223/course/csci-513/index.html). I could not open these pages myself: `classes.usc.edu` and `web-app.usc.edu` are blocked from this container (proxy 403 / DNS failure).
- **Catalog description.** "Components, software and applications of cyber-physical systems; autonomy; control techniques; development and testing; artificial intelligence and machine learning algorithms" (SOURCED, same listings).
- **Fall 2023 syllabus.** It frames the course around designing systems "like driverless cars and drones", with readings on safe autonomy and autonomy software stacks. Supplementary texts are Alur, *Principles of Cyber-Physical Systems*, and Lee & Seshia (SOURCED via search summary of https://web-app.usc.edu/soc/syllabus/20233/30161.pdf; the PDF itself is blocked here).
- **Instructor research.** Deshmukh's faculty page describes formal methods for CPS, testing of embedded control systems, and learning-enabled components; he was previously at Toyota R&D (SOURCED: https://viterbi.usc.edu/directory/faculty/Deshmukh/Jyotirmoy). He co-authored *Robust Online Monitoring of Signal Temporal Logic* (with Donzé et al., RV 2015 / FMSD 2017), whose algorithm is implemented in Breach and STLRom (SOURCED: https://link.springer.com/article/10.1007/s10703-017-0286-7, https://arxiv.org/pdf/1506.08234). He also co-authored *Conformal Prediction for STL Runtime Verification* (Lindemann, Qin, Deshmukh, Pappas, ICCPS 2023) (SOURCED: https://paperswithcode.com/paper/conformal-prediction-for-stl-runtime) and statistical-verification work using conformal inference over STL robustness (SOURCED: https://dspace.mit.edu/handle/1721.1/153257).
- University of Trieste lecture slides on STL robustness and Breach are credited to "J. Deshmukh and A. Donzé" (SOURCED: https://moodle2.units.it/pluginfile.php/560752/mod_resource/content/1/SignalTemporalLogic.pdf). This suggests his own teaching material uses Breach-style robustness vocabulary.

**UNCERTAIN.** I found no public CSCI 513 homework or tool list. Which tool the course uses in assignments (Breach, S-TaLiRo, PSY-TaLiRo or RTAMT) is unknown. The team should check Brightspace or the syllabus from inside USC.

**Vocabulary the grader is likely to expect** (inferred from the instructor's research, so UNCERTAIN as a statement about the course):

- STL with **quantitative semantics / robustness degree**
- **robustness-guided falsification** (black-box optimisation minimising robustness)
- **counterexample** and **falsification rate**
- **bounded-response** and **event-triggered** requirements
- **offline vs online monitoring**
- optionally **statistical guarantees**, for example conformal prediction or Clopper–Pearson bounds on violation probability (section 8).

Breach and S-TaLiRo are MATLAB-based and excluded by the open-source constraint. PSY-TaLiRo plus RTAMT is the open-source Python equivalent of that workflow.

---

## 2. STL monitoring tools in Python (state in Oct 2026)

Install tests were run with `uv 0.11.32` into venvs under `scratchpad/venvs/formal/`.

| Tool | Latest release / activity | Py 3.13 (system) | Py 3.12 | Offline sampled traces | Robustness | Notes |
|---|---|---|---|---|---|---|
| **RTAMT** `rtamt` 0.4.10 | PyPI 2026-09-19; GitHub `nickovic/rtamt` last commit 2026-09-20 (VERIFIED, git log) | **Installs, but import fails**: `ModuleNotFoundError: No module named 'typing.io'`. The pinned `antlr4-python3-runtime==4.7` and RTAMT's own generated parser use `typing.io`, which Python 3.13 removed. Forcing antlr4 4.9.3 does not help (VERIFIED). `pyproject.toml` declares `requires-python = ">=3.8,<3.13"` with the comment "ANTLR 4.7 imports typing.io, removed in Python 3.13". `uv pip install` did not refuse the install. | **Works** (VERIFIED) | Yes: discrete-time and dense-time `evaluate()` | Yes (classic min/max semantics) | Text syntax; past and future operators; `rise`/`fall`/`prev`; arithmetic, `abs`, `pow`; time units and sampling-period checks. Pure Python, about 0.02–0.3 s per spec on 5,001 samples (VERIFIED). |
| **PSY-TaLiRo** `psy-taliro` 3.2.0 | PyPI 2026-09-29; GitHub `cpslab-asu/psy-taliro` commits 2026-09-29 (VERIFIED) | Installs; `import staliro` works, but its RTAMT backend fails as above | **Works** (VERIFIED) | Uses RTAMT or Banquo (`pybanquo`) as monitor | Yes (via monitor) | Falsification framework: `staliro.test(model, spec, optimizer, TestOptions)`; built-in `UniformRandom` and `DualAnnealing` (scipy). The README example still shows the old v1 API (`staliro.staliro`, `Options`). Use `examples/nonlinear.py` in the repo for the v3 API. Paper: FMICS 2021, https://arxiv.org/pdf/2106.02200 (SOURCED). |
| **argus** `argus-temporal-logic` 0.1.4 | PyPI 2023-10-31; GitHub `anand-bala/argus` last commit 2023-10-31 (VERIFIED) | Builds from source (about 1m44s, Rust) | Wheel installs | Yes | Yes | **Problems found (VERIFIED, `$F/argus_bounded_probe.txt`).** `F[0,3](x >= 5.0)` on the signal x(t)=t returns 5.0 instead of −2.0, and `G[0,3](x <= 1.0)` returns −9.0 instead of −2.0, so time bounds appear to be ignored (cause UNCERTAIN: bug or my API misuse). An integer literal (`x >= 5`) panics in Rust (`Option::unwrap() on None`). Agreed with RTAMT on unbounded `G` specs. Not recommended. |
| `signal-temporal-logic` 0.1.3.post1 | PyPI 2020; repo archived 2023-10-13 "in favor of argus" (VERIFIED, README) | not tried (no 3.12/3.13 wheels listed) | – | – | – | Dead. |
| **stlpy** 0.3.0 | PyPI 2022-04; GitHub last commit 2025-06-13 (VERIFIED) | Installs | Installs | Robustness of numpy signals via Python formula objects | Yes | Built for STL *control synthesis* (MICP). No text parser, no time units. Emits `SyntaxWarning`s on 3.12. Not a monitor of choice. |
| **STLRom** `stlrom` 0.4.0 | PyPI 2026-09-18 (sdist only) | not tried | **Build failed**: `Unknown CMake command "FLEX_TARGET"` (flex not installed) (VERIFIED) | Online/offline robust monitoring (Breach's C++ core per its README) | Interval robustness | Would need `flex` + `bison` + CMake. Not worth it given RTAMT works. |
| `metric-temporal-logic` 0.4.1 | PyPI 2023-02 | not tried | – | Discrete MTL | Yes | Older and less expressive (no arithmetic). Not evaluated. |
| `tltk-mtl` 0.0.27 | PyPI 2020-11 | not tried | – | – | – | Old; PSY-TaLiRo README marks it "Linux only". Not evaluated. |
| `stlcgpp` 0.0.2 | PyPI 2025-04 | not tried | – | PyTorch differentiable STL | Yes | For learning; heavy dependency. Not evaluated. |
| "telex" | PyPI `telex` is an unrelated REST server | – | – | – | – | The STL-learning tool TeLEx was not found on PyPI (UNCERTAIN; not evaluated). |

Robustness cross-check (VERIFIED, `$F/monitor_stdout.txt`, `$F/crosscheck_argus_stdout.txt`). For separation, NFZ and coverage specs on 4 synthetic traces, RTAMT robustness equals an independent numpy computation to 1e-6, and to <1e-3 for the raw-position variant, where the CSV is rounded to 4 decimals. argus agrees with RTAMT on the unbounded `G` specs.

**Multi-signal specs over many pairs.** A 6-pair conjunction over 6 `sep_ij` signals, and the same spec over 12 raw x/y/z signals using `pow(...,0.5)`, both evaluate in under 0.1 s on 5,001 samples (VERIFIED). Generate the formula text programmatically (section 4).

---

## 3. Falsification: tools, practice, budget

- **Breach** (MATLAB, BSD) offers falsification with simulated annealing, genetic algorithms, global Nelder–Mead and CMA-ES (SOURCED: survey https://arxiv.org/pdf/2005.02979; code https://github.com/decyphir/breach, last commit 2024-05-28 tagged 1.11.4, VERIFIED via git). It needs MATLAB, so it is **excluded**.
- **S-TaLiRo** (MATLAB) is excluded. **PSY-TaLiRo** is its Python successor (SOURCED: https://arxiv.org/pdf/2106.02200).
- **FalStar** is a Scala prototype that drives MATLAB/Simulink through a Java API (SOURCED via search summary of https://www.sosy-lab.org/research/pub/2018-ARCH.Results_on_the_Falsification_Benchmarks.pdf and https://group-mmm.org/~gidon/). Repo https://github.com/ERATOMMSD/falstar, last commit 2023-03-16 (VERIFIED via git). It is Simulink-bound, so **excluded**.
- **ARCH-COMP falsification category practice.** These details come from search-result summaries; the easychair and abo.fi PDFs are blocked here, so treat the exact numbers as SOURCED-but-unread:
  - 2019 used a cut-off of **300 simulations per trial** (https://www.sosy-lab.org/research/pub/2019-ARCH.Category_Report_Falsification.pdf, https://easychair.org/publications/open/5VWq).
  - 2022 had no cap and cut trials from 50 to 10 (https://easychair.org/publications/open/fRB5).
  - 2023 reintroduced a cap of **1,500 simulations per trial with 10 trials per requirement** (https://research.abo.fi/ws/files/58616662/ARCH-COMP23_Category_Report_Falsification_1_.pdf).
  - A 2026 paper describes ARCH-COMP baselines as 10 runs with a budget of up to 1,500 (https://pith.science/paper/2609.20752).
  - Reported metrics are the **falsification rate** (runs out of 10 that find a counterexample) and the **mean/median number of simulations** to falsify.
- **Python optimisers available here (VERIFIED installs on 3.12):** `cma` 4.5.0 (CMA-ES, BSD), `optuna` 5.0.0 (TPE, MIT), `scipy` 1.18.1 (`dual_annealing`, `differential_evolution`, Nelder–Mead), and PSY-TaLiRo's `UniformRandom` and `DualAnnealing`.

**Fit for our simulator** (one simulation takes seconds to a minute, 4 cores):

- TPE and CMA-ES are both sample-efficient at a 200-evaluation budget (section 7). TPE handles categorical parameters natively (for example *which* scout fails).
- Parallelism: run **one campaign per spec in parallel on the 4 cores**, each campaign sequential. This is what my spike does with `multiprocessing.Pool(4)`. PSY-TaLiRo's own `TestOptions(processes=4)` produced *identical* results but was *slower* for 50 ms simulations: 72 sims took 27.6 s with `processes=4` vs 3.5 s sequential (VERIFIED, `$F/parallel_check_stdout.txt`). That looks like per-batch pool overhead. It is untested for long simulations.
- Budget: T-FORM-3 requires ≥200 simulations per spec. That is below ARCH-COMP's 1,500×10, so report it honestly as a budget-limited campaign.
  - Proposed plan: per spec, **1 guided campaign of 200–300 simulations (TPE or CMA-ES) plus 1 uniform-random campaign of 200**.
  - Every simulated trace is monitored against **all** specs, not only the one being optimised. This gives extra evidence at no extra simulation cost.
  - Cost: at 20 s per simulation and 4 parallel campaigns, 4 specs × 2 campaigns × 200 sims ≈ 8 × 200 × 20 s / 4 ≈ 2.2 h. At 60 s per simulation it is about 6.7 h, so the simulator needs a fast headless mode (T-SIM-4).

---

## 4. STL specifications (RTAMT syntax)

All formulas are RTAMT `StlDiscreteTimeSpecification` text. Monitor setup: `spec.unit='s'`; `spec.set_sampling_period(100,'ms',0.1)`; declare every used signal as `float`; then `spec.evaluate({'time':[...], name:[...]})[0][1]` gives the robustness at t=0. These exact strings were run in `$F/monitor_rtamt.py`. Parameters, to be fixed in the scenario config before evaluation: `D_MIN` (separation, m), NFZ polygons, `T_MAX` (s, per map size).

### (a) Pairwise minimum separation, 4 drones, 6 pairs

Drones are indexed 0=s0, 1=s1, 2=s2, 3=c (coordinator).

```
always((sep_01 >= 2.0) and (sep_02 >= 2.0) and (sep_03 >= 2.0) and
       (sep_12 >= 2.0) and (sep_13 >= 2.0) and (sep_23 >= 2.0))
```

Robustness is in metres: min over time and pairs of (sep_ij − D_MIN).

Equivalent form over raw positions (VERIFIED identical value), shown for one pair:

```
(pow(((x_s0 - x_s1) * (x_s0 - x_s1)) + ((y_s0 - y_s1) * (y_s0 - y_s1)) + ((z_s0 - z_s1) * (z_s0 - z_s1)), 0.5) >= 2.0)
```

Prefer the derived `sep_ij` signals: they are shorter, faster to monitor, and let the simulator handle the sampling issue below.

**Sampling caveat (important for T-FORM-2 soundness).** With a 10 Hz log and a closing speed of up to 2·v_max, the true minimum distance between samples can be up to v_rel·Δt/2 below the sampled minimum. Example: 10 m/s closing speed at 10 Hz gives 0.5 m. Recommendation: the logger writes `sep_ij[k]` as the **minimum distance over the interval [t_k, t_{k+1}]** under linear interpolation of both drones (closest point of approach of two segments). The sampled robustness is then exact for piecewise-linear motion. Alternatively, require ρ > v_rel_max·Δt/2.

**Failed drones.** `sep_ij` is computed only while both drones are airborne (`alive_i = alive_j = 1`); otherwise log a large constant (1000). Whether a killed scout leaves the airspace is a coordination/simulation decision. Section 7.3 shows why it matters.

### (b) No-fly-zone compliance, K zones

Primary form, using the logger's Euclidean signed distance (positive outside, negative inside, metres), with `nfz_sd_d = min_k sd(p_d, Z_k)` per drone:

```
always((nfz_sd_s0 >= 0.0) and (nfz_sd_s1 >= 0.0) and (nfz_sd_s2 >= 0.0) and (nfz_sd_c >= 0.0))
```

Use `> 0` semantics in reporting: T-FORM-2 requires robustness > 0. If a team wants per-zone diagnostics, log `nfz_sd_<drone>_<k>` (4K signals) and conjoin all of them.

Native STL form for **convex** polygons over raw x,y, with no precomputed distance. "Outside a convex polygon" means some edge's outward half-plane is satisfied. For edge e with outward unit normal n_e and offset c_e:

```
always( (( n1x * x_s0 + n1y * y_s0 - c1 >= 0.0) or ( n2x * x_s0 + n2y * y_s0 - c2 >= 0.0) or ... ) and ... for every drone and zone )
```

Its robustness is the maximum signed distance to the edge *lines*. That is exact inside the zone and a conservative lower bound outside. On the synthetic trace it gave 1.7338 m against a Euclidean 2.0000 m, with the sign always agreeing (VERIFIED). Non-convex zones must be split into convex parts, so the derived `nfz_sd` signal is simpler and is recommended. The generator code is in `$F/monitor_rtamt.py: spec_nfz_raw`.

### (c) Coverage of reachable cells ≥ 0.95 by T_max

```
eventually[0:300](cov >= 0.95)          # 300 = T_MAX for this map size
```

`cov` is the fraction of *reachable* cells (outside NFZs and obstacles) observed so far by any alive scout, in [0,1]. Robustness is max over [0, T_max] of cov − 0.95, in coverage-fraction units.

Two optional companion statistics, outside STL: report t_95 (first time cov ≥ 0.95) in seconds, and T_max − t_95 as a time margin.

The window is measured from mission start (t=0 = takeoff command). RTAMT's offline semantics evaluate `eventually[a:b]` over the part of the window that exists, so **the trace must run to at least T_max**, or the spec can fail just because the trace ended.

### (d) Scout-failure recovery (T-FAULT-1 and T-FAULT-2)

Required signals: `fault_det` (0/1 latch, 1 from the heartbeat-timeout instant on), `orphans` (number of tasks or sectors owned by a failed scout that are not yet reassigned), and `orphan_age` (seconds since the owner's heartbeat timeout, for the oldest orphan; 0 when there are none).

**d1. Reassignment within 10 s.** Recommended "age" form; robustness is the slack in seconds:

```
always(orphan_age <= 10.0)
```

Textbook event-triggered bounded-response form, kept as a cross-check:

```
always[0.1:500](rise(1000 * fault_det >= 500) -> eventually[0:10](orphans <= 0.5))
```

Why the odd parts of this formula:

- **`1000 *` scaling of Boolean flags.** If the antecedent is a 0/1 flag compared with 0.5, its robustness is ±0.5, and in `a -> b` = max(−ρ(a), ρ(b)) that ±0.5 clips the consequent. VERIFIED: the comms spec gives 0.5 unscaled and 1.1 s scaled on the same trace.
- **`always[0.1:...]` instead of `always`.** In RTAMT 0.4.10 discrete-time offline, `prev(phi)` at t=0 returns **+inf**, so `rise`/`fall` can fire spuriously at t=0. The README states −inf. VERIFIED on a 6-sample probe: `prev(b>=0.5)` gives `[inf, -0.5, ...]` and `fall(b>=0.5)` gives `0.5` at t=0. On a no-blackout trace, an unguarded tight comms spec gave −0.4, a false violation; with `always[0.1:500]` it gives +500, vacuously true. The upper bound must cover the trace length. Do **not** use a huge bound like `[0.1:100000]`: that run did not finish within 120 s (VERIFIED; cause not investigated, probably window-size dependent cost).
- **Vacuity.** On no-fault runs the event form returns +500 (vacuously true) and the age form returns 10.0. Report vacuous satisfaction separately; it is not evidence about recovery.

Results (VERIFIED, `$F/monitor_stdout.txt`, `$F/negative_reassign_test.txt`):

| Fault trace | Age form | Event form |
|---|---|---|
| Reassigned 5 s after detection | ρ = 5.1 s | ρ = 0.5 |
| Injected 14 s reassignment | ρ = −3.9 s | ρ = −2.5 |

The age form's 5.1 rather than 5.0 is sampling: the maximum logged age is 4.9 s.

**d2. Coverage after failure (T-FAULT-2):**

```
eventually[0:450](cov >= 0.95)          # 450 = 1.5 * T_MAX
```

On the fault trace this gives ρ = +0.0468, while the nominal deadline `eventually[0:300]` gives ρ = −0.0764, as intended.

**d3. Combined fault-recovery requirement.** Report it as a **pair**, (ρ_d1 in s, ρ_d2 in coverage fraction). The run passes iff both are > 0. Do not min() them, because the units differ.

### (e) Comms-loss recovery (T-FAULT-3)

Required signals: `blackout` (0/1 while the coordinator link is down), `link_age_max` (s, max over live scouts of the time since the coordinator last received that scout's heartbeat), and `since_blk_end` (s since the blackout ended, −1 before).

Within 5 s after the blackout ends, the coordinator hears every live scout again, and stays fresh (age ≤ 2 s) for 10 s:

```
always[0.1:500](fall(1000 * blackout >= 500) -> eventually[0:5](always[0:10](link_age_max <= 2.0)))
```

On the comms trace ρ = 1.1 s (age back under 0.9 s); on no-blackout traces ρ = +500 (vacuous). VERIFIED.

Plus mission completion under blackout and loss (same as T-FAULT-2): `eventually[0:450](cov >= 0.95)`. Plus separation (a), which must hold *during* the blackout, so scouts need local deconfliction that does not depend on the coordinator.

A clock-guarded variant, `always((since_blk_end >= 5.0) -> (link_age_max <= 2.0))`, also matches numpy. But its value on no-blackout traces is the guard's magnitude (6.0), which is meaningless, so prefer the event form.

Additional spec worth adding (my suggestion, not in TARGETS): **no false failure declaration**, `always((1000 * declared_failed_s1 >= 500) -> (1000 * truly_failed_s1 >= 500))` per scout. A comms blackout longer than the heartbeat timeout must not make the coordinator reassign the work of healthy scouts, or it should at least be reported when it does.

---

## 5. Signal schema the simulator must log

The **trace file** is one row per sample at **10 Hz** fixed step (Δt = 0.1 s exactly; RTAMT checks the period within 10% tolerance), in CSV or Parquet. Time t = 0 is the takeoff command. Units are SI, in a world ENU frame in metres.

| Column(s) | Unit | Meaning |
|---|---|---|
| `t` | s | Simulation time, uniform grid |
| `x_<d>`, `y_<d>`, `z_<d>` for d ∈ {s0,s1,s2,c} | m | Ground-truth position (truth, not estimate: specs are about the physical world) |
| `vx_<d>`, `vy_<d>`, `vz_<d>` | m/s | Ground-truth velocity (needed for the sampling bound and diagnostics) |
| `alive_<d>` | 0/1 | Drone physically airborne and controllable |
| `sep_<i><j>` (01,02,03,12,13,23) | m | Min 3D distance over [t_k, t_{k+1}] (closest point of approach); 1000 if either drone is not airborne |
| `nfz_sd_<d>` (optionally `nfz_sd_<d>_<k>`) | m | Euclidean signed distance to the nearest NFZ boundary, >0 outside; min over interval as for `sep` |
| `cov` | fraction | Observed reachable cells / reachable cells (reachable fixed at scenario generation) |
| `fault_det` | 0/1 | Latched: some scout's heartbeat timed out |
| `orphans` | count | Tasks/sectors of failed scouts not yet reassigned |
| `orphan_age` | s | Age of the oldest orphan since its owner's heartbeat timeout; 0 if none |
| `blackout` | 0/1 | Coordinator link down (injected fault) |
| `pkt_loss` | fraction | Configured loss rate (constant per run, for the record) |
| `link_age_max` | s | Max over live scouts of time since the coordinator last received that scout's message |
| `since_blk_end` | s | Time since the last blackout ended; −1 before |
| `declared_failed_<s>`, `truly_failed_<s>` | 0/1 | For the false-detection spec |

**Event log** (JSONL): `{t, type, actor, details}` for `scout_fail`, `hb_timeout`, `reassigned`, `task_assigned`, `tag_created`, `tag_confirmed`, `blackout_start`, `blackout_end`, `nfz_violation` (for debugging).

**Run metadata** (JSON): config, seed, `T_MAX`, `D_MIN`, NFZ polygons, number of reachable cells, git hash, spec-file hash.

Monitor output per run: `robustness.json` with one entry per spec (formula text, ρ, vacuous flag, units). This feeds the T-EVAL-1 CSV and the T-DEL-3 dashboard. RTAMT can also return the robustness *signal* over time for the dashboard: `evaluate` returns `[[t, rho(t)], ...]`.

Logging-rate trade-off: 10 Hz × 900 s × about 50 columns is about 450k numbers per run, which is fine. Use 20 Hz if drones fly faster than 5 m/s and the closest-point-of-approach logging is not implemented.

---

## 6. Hands-on 1: monitoring synthetic 4-drone traces (VERIFIED)

Commands (Python 3.12.13 uv-managed venv):

```
uv python install 3.12
uv venv --python 3.12 $S/venvs/formal/py312
VIRTUAL_ENV=$S/venvs/formal/py312 uv pip install rtamt numpy matplotlib cma scipy psy-taliro argus-temporal-logic stlpy optuna
$F/../../venvs/formal/py312/bin/python -I gen_trace.py   $F/traces
$F/../../venvs/formal/py312/bin/python -I monitor_rtamt.py $F/traces $F/monitor_results.json
$F/../../venvs/formal/py312/bin/python -I plot_traces.py  $F
$F/../../venvs/formal/py312/bin/python -I crosscheck_argus.py $F
```

Versions: rtamt 0.4.10, antlr4-python3-runtime 4.7, psy-taliro 3.2.0, pybanquo 0.1.1, cma 4.5.0, optuna 5.0.0, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, argus-temporal-logic 0.1.4, stlpy 0.3.0. The full freeze is in `$F/pip_freeze_py312.txt`.

Synthetic traces: 500 s at 10 Hz (5,001 rows) on a 200×200 m map. Three scouts fly lawnmower strips at 5 m/s; the coordinator orbits the centre at the same altitude. There are two NFZs (a rectangle and a triangle). Coverage uses a 5 m grid with an 8 m footprint, and D_MIN = 2 m.

| Scenario | sep ρ [m] | NFZ ρ (Euclid) [m] | NFZ ρ (half-plane) [m] | cov by T_max | cov by 1.5 T_max | reassign (age) [s] | comms (event) [s] |
|---|---|---|---|---|---|---|---|
| nominal_nearmiss (s1–s2 pass 2.6 m apart) | **+0.6047** | +2.0 | +1.7338 | +0.05 | +0.05 | +10.0 (no fault) | +500 (vacuous) |
| nominal_violation (1.41 m pass; s0 enters NFZ by 0.5 m) | **−0.5914** | **−0.5000** | **−0.5000** | +0.05 | +0.05 | +10.0 | +500 |
| fault (s2 dies at 120 s, timeout 123 s, reassigned 128 s) | +2.2761 | +2.0 | +1.7338 | **−0.0764** | **+0.0468** | **+5.1** | +500 |
| comms (blackout 200–215 s) | +2.2761 | +2.0 | +1.7338 | +0.05 | +0.05 | +10.0 | **+1.1** |

Every numeric ρ that has a numpy reference matched it. Monitoring time was 0.01–0.3 s per spec per run. Figure: `$F/synthetic_traces.png` (paths with NFZs; pairwise separation around the near-miss).

---

## 7. Hands-on 2: falsification with PSY-TaLiRo + RTAMT (VERIFIED)

### 7.1 Toy model (`$F/toy_swarm.py`, not the project simulator)

- Four drones in 2D at 10 Hz for 60 s. Three scouts cross a 150 m square toward their goals while the coordinator holds station at the crossing point.
- Every drone runs the same reactive separation controller (R = 12 m, K = 10 m/s, v_max = 10 m/s), using neighbour positions received over a **delayed** link.
- At `t_fail`, scout s2 goes silent: it stops broadcasting and its position hold degrades, so it drifts at 0.3 × wind. After a 3 s heartbeat timeout, the coordinator reassigns s2's goal to s1.
- Search space (7-D): v0, v1, v2 ∈ [3,8] m/s; tau ∈ [0,1] s; wind_x, wind_y ∈ [−1.5,1.5] m/s; t_fail ∈ [5,40] s.
- Spec: the 6-pair separation formula from §4(a) with D_MIN as a parameter.
- Simulation plus monitoring costs about 60 ms per evaluation.

The optimisers all go through `staliro.test(model, rtamt.parse_discrete(phi), optimizer, TestOptions(iterations=200, seed=...))`:

- `random`: PSY-TaLiRo `UniformRandom`.
- `annealing`: PSY-TaLiRo `DualAnnealing` (scipy, no local search).
- `cmaes`: a custom `staliro.optimizers.Optimizer` around `cma` (unit cube, σ0=0.3, IPOP restarts).
- `tpe`: a custom Optimizer around Optuna `TPESampler`.

Each optimiser had 20 independent seeds × 200 simulations, without early stopping, so full curves exist. The four optimisers ran in parallel on 4 processes.

Command: `D_MIN=<d> python -I falsify_toy.py $F 20 200`. Wall time was 275 s for D_MIN=1.0 and 292 s for D_MIN=0.15, each covering 80 runs × 200 simulations.

Ground-truth difficulty: 8,000 uniform samples (`$F/baseline_rate.json`). The minimum-separation quantiles are 0.1% → 0.102 m, 0.2% → 0.150 m, 1% → 0.545 m and 2% → 0.987 m. So P(violation) ≈ 2.0% for D_MIN = 1.0 m ("easy") and ≈ 0.2% for D_MIN = 0.15 m ("hard"). For the hard instance, random search would be expected to succeed within 200 simulations in about 1 − 0.998^200 ≈ 33% of runs.

### 7.2 Results

| D_MIN | Optimizer | Runs falsified (of 20) | Median sims to 1st counterexample | Median best ρ [m] |
|---|---|---|---|---|
| 1.0 (easy) | random | 19 | 30 | −0.711 |
| | dual annealing | 19 | 25 | −0.817 |
| | CMA-ES | **20** | 23.5 | −0.945 |
| | TPE | 19 | **16** | **−0.965** |
| 0.15 (hard) | random | **4** | 67 | +0.139 |
| | dual annealing | 7 | 120 | +0.033 |
| | CMA-ES | **18** | 72.5 | −0.095 |
| | TPE | **19** | **50** | **−0.115** |

Sources: `$F/falsification_summary_dmin1.0.json`, `$F/falsification_summary_dmin0.15.json`, raw per-evaluation logs in `$F/falsification_runs_dmin*.json`, and the plot `$F/falsification_robustness_vs_iteration.png` (best-so-far robustness, median with IQR, and fraction of runs falsified vs simulations).

Interpretation:

- On the hard instance, guided search (TPE, CMA-ES) is clearly better than uniform random and than PSY-TaLiRo's built-in dual annealing at the T-FORM-3 budget.
- The difference between TPE and CMA-ES (19 vs 18 of 20) is not significant with 20 runs.
- Random search with the same seed produced the same samples in both instances. Its best ρ differs by exactly 0.85 m (−0.98006 vs −0.13006), which is a sanity check on the pipeline.

### 7.3 Counterexample saved and replayed

The most negative counterexample is stored in `$F/counterexample_best.json`. It was found by TPE (seed 1005) with ρ = −0.1446 m:

| Parameter | Value |
|---|---|
| v0 | 5.17 m/s |
| v1 | 7.64 m/s |
| v2 | 7.24 m/s |
| tau | 0.25 s |
| wind | (−1.43, −0.56) m/s |
| t_fail | 31.66 s |

Replaying the inputs through the simulator and a fresh RTAMT monitor gives a **bit-identical** robustness (`replay_identical: true`). Figure: `$F/counterexample_replay.png`.

The mechanism is a **fault-recovery-induced collision**. s1 is reassigned to s2's goal and flies straight to it, while the silent s2 drifts near that goal. s1 avoids s2's *last broadcast* position, not its real one, and the minimum sep_12 occurs at t = 45.9 s.

This is the kind of finding T-FORM-3 wants. The real project faces the same design question: after a "kill", does the scout fall or land (leave the airspace), or does it stay as an unobservable obstacle? The coordinator's reassignment planner should treat a failed scout's last known position as an obstacle with a growing radius.

---

## 8. Proposed falsification campaign for the real simulator (T-FORM-3)

- **Specs to falsify, each with ≥200 simulations:** separation (a), NFZ (b), coverage by deadline (c) on no-fault runs, and fault recovery (d1/d2). Comms recovery (e) is optional.
- **Objective:** the RTAMT robustness of that spec, minimised.
- **Parameter space.** The coordinator and simulation agents must confirm these are injectable:

| Parameter | Range |
|---|---|
| Failed scout id | categorical {s0, s1, s2} (TPE native; CMA-ES: round a continuous value) |
| Failure time | [0.1, 0.9]·T_max |
| Packet loss | [0, 0.30] |
| Comms delay | [0, 1] s |
| Blackout start | [0, T_max] |
| Blackout duration | [0, 30] s |
| Wind | (vx, vy) ∈ [−w, w]² |
| Pose-noise σ | within the configured range |
| NFZ offsets | small translations of each NFZ centre (K×2, bounded so the map stays valid) |
| Start positions | perturbations |
| Victim positions | perturbations (these drive confirmation detours, a likely source of NFZ and separation near-misses) |

  The scenario seed (map, obstacles) is fixed per campaign. Run one campaign per map size if time allows. Use **tuning seeds/maps only** (TARGETS rule 3).
- **Method:** TPE (Optuna) or CMA-ES via PSY-TaLiRo, plus a uniform-random campaign at the same budget as the baseline. Use 4 campaigns in parallel. Log every evaluation (inputs, ρ for *all* specs, trace path).
- **Counterexamples:** for each ρ < 0, save inputs, config, seed and trace; provide `replay.py <cex.json>`, which re-simulates and re-monitors and must reproduce ρ (as done in §7.3). Then fix and re-verify, or explain. Never weaken the spec.
- **Statistical statement** (optional, ties to the instructor's research). If all N held-out runs satisfy a spec, the one-sided 95% Clopper–Pearson upper bound on violation probability is 1 − 0.05^(1/N): **6.44% for N = 45** (the T-EVAL-1 matrix) and **1.49% for N = 200** (VERIFIED with `scipy.stats.beta.ppf(0.95,1,N)`). Falsification campaigns are *not* i.i.d. samples, so this bound applies only to the random-baseline runs or to the evaluation matrix. Conformal prediction over robustness values (Lindemann et al., ICCPS 2023, SOURCED above) is a possible extension; it was not implemented here.

---

## 9. Risks

1. **Python 3.13 incompatibility.** RTAMT and PSY-TaLiRo do not run on the system Python 3.13 (VERIFIED). Mitigation: a dedicated 3.12 venv for `formal/`, with offline monitoring reading log files. The `make check` / CI target must create it (`uv python install 3.12` downloads from GitHub, which works here).
2. **Sampled-signal unsoundness** for separation and NFZ: mitigate with closest-point-of-approach logging (§4a).
3. **RTAMT `prev`/`rise`/`fall` at t=0** behaves differently from its README (VERIFIED). Mitigate with `always[0.1:T_END]` guards, or prefer age/clock signals.
4. **Mixed-unit robustness:** report per-spec robustness; never min() across units.
5. **Vacuous satisfaction** of event-triggered specs on no-fault runs: report it as vacuous.
6. **Simulation cost.** With 4 specs × (200 guided + 200 random) simulations at up to 60 s each, campaigns take hours. A fast headless mode is needed. If perception is replaced by a detection-event model for speed during falsification, that is an abstraction and must be stated in the report. It may not be used for T-PER numbers.
7. **Dead-drone semantics** are undefined (§7.3) and affect T-FORM-2 directly.
8. **PSY-TaLiRo's `processes=` parallelism** was slower for short simulations (§3); parallelise at campaign level instead.
9. **argus gave wrong values for bounded operators** in my test (§2); do not use it as a second monitor without investigating. numpy reference checks served as the independent check here.
10. **Course tool expectations** are UNCERTAIN (§1).

---

## 10. Artifacts (all VERIFIED to exist)

Under `spikes/formal/`:

- Code:
  - `gen_trace.py`
  - `monitor_rtamt.py` (all spec strings)
  - `plot_traces.py`
  - `crosscheck_argus.py`
  - `toy_swarm.py`
  - `falsify_toy.py`
  - `baseline_rate.py`
  - `plot_falsification.py`
  - `parallel_check.py`
- Traces: `traces/trace_{nominal_nearmiss,nominal_violation,fault,comms}.csv` and `.meta.json`
- Monitoring outputs:
  - `monitor_results.json`, `monitor_stdout.txt`
  - `negative_reassign_test.txt`, `edge_operator_check.txt`
  - `crosscheck_argus.json`, `crosscheck_argus_stdout.txt`, `argus_bounded_probe.txt`
- Falsification outputs:
  - `falsification_runs_dmin1.0.json`, `falsification_runs_dmin0.15.json`
  - `falsification_summary_dmin1.0.json`, `falsification_summary_dmin0.15.json`
  - `falsify_stdout_dmin1.0.txt`, `falsify_stdout_dmin0.15.txt`
  - `baseline_rate.json`, `parallel_check_stdout.txt`
  - `counterexample_best.json`, `replay_stdout.txt`
- Figures: `synthetic_traces.png`, `falsification_robustness_vs_iteration.png`, `counterexample_replay.png`
- Environment: `pip_freeze_py312.txt`

## 11. Sources

- RTAMT: https://github.com/nickovic/rtamt (cloned; README semantics and time units; `pyproject.toml`); paper https://arxiv.org/abs/2501.18608v1
- PSY-TaLiRo: https://github.com/cpslab-asu/psy-taliro (cloned); paper https://arxiv.org/pdf/2106.02200; docs https://psy-taliro.readthedocs.io/
- argus: https://github.com/anand-bala/argus (cloned); signal-temporal-logic (archived): https://github.com/anand-bala/signal-temporal-logic
- stlpy: https://github.com/vincekurtz/stlpy (cloned)
- Breach: https://github.com/decyphir/breach (cloned metadata); https://www-verimag.imag.fr/PEOPLE/donzeal/software/breach/
- FalStar: https://github.com/ERATOMMSD/falstar (cloned metadata); https://group-mmm.org/~gidon/; https://www.sosy-lab.org/research/pub/2018-ARCH.Results_on_the_Falsification_Benchmarks.pdf
- ARCH-COMP falsification reports:
  - 2019: https://www.sosy-lab.org/research/pub/2019-ARCH.Category_Report_Falsification.pdf, https://easychair.org/publications/open/5VWq
  - 2022: https://easychair.org/publications/open/fRB5
  - 2023: https://research.abo.fi/ws/files/58616662/ARCH-COMP23_Category_Report_Falsification_1_.pdf, https://easychair.org/publications/download/wFh9
  - 2024: https://easychair.org/publications/paper/fKVR/open
  - 2025: https://easychair.org/publications/paper/xX5W/open
  - (all seen only as search-result summaries; blocked from this container)
- Survey of black-box safety validation (Breach optimisers): https://arxiv.org/pdf/2005.02979
- Robust online monitoring of STL (Deshmukh, Donzé et al.): https://link.springer.com/article/10.1007/s10703-017-0286-7, https://arxiv.org/pdf/1506.08234
- Conformal prediction for STL runtime verification: https://paperswithcode.com/paper/conformal-prediction-for-stl-runtime
- Statistical verification with conformal inference: https://dspace.mit.edu/handle/1721.1/153257
- USC course listings: https://classes.usc.edu/term-20253/course/csci-513, https://classes.usc.edu/term-20243/course/csci-513, https://web-app.usc.edu/ws/soc_archive/soc/term-20223/course/csci-513/index.html; syllabus https://web-app.usc.edu/soc/syllabus/20233/30161.pdf; instructor page https://viterbi.usc.edu/directory/faculty/Deshmukh/Jyotirmoy
- STL slides credited to Deshmukh and Donzé: https://moodle2.units.it/pluginfile.php/560752/mod_resource/content/1/SignalTemporalLogic.pdf
- PyPI metadata (release dates, Requires-Python) fetched from https://pypi.org/pypi/<name>/json for rtamt, psy-taliro, stlrom, argus-temporal-logic, stlpy, signal-temporal-logic, metric-temporal-logic, tltk-mtl, stlcgpp, cma, optuna.
