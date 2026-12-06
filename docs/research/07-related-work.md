# 07 — Related work, course context and closest prior work

Owner: related-work research agent. Date: 2026-10-31. Targets served: T-DEL-1 (related-work section of the report), T-DEL-2 (every reference resolves and supports its claim; no invented sources).

BibTeX: [`references.bib`](references.bib). Keys in this file are the BibTeX keys.

## 0. How the references were checked (read this first)

- **Metadata APIs could not be reached.** From this environment, `api.crossref.org`, `doi.org`, `api.semanticscholar.org`, `dblp.org`, `api.openalex.org`, `export.arxiv.org`, IEEE Xplore, Springer, ACM DL, ScienceDirect and MDPI all returned a proxy `403 CONNECT` error through curl, and WebFetch failed with DNS errors. **No DOI was resolved by machine.**
- **What I used instead:**
  1. Web search. Each reference was found with a targeted query, and the bibliographic data was cross-checked against the publisher, institutional repository, DBLP or author pages that the search returned. The confirming URL is recorded in each `.bib` `note` field.
  2. `raw.githubusercontent.com`, which was reachable. I read the official citation blocks in the READMEs of PSY-TaLiRo, VisDrone and TinyBenchmark, plus the CSCI 513 course website source (`jdeshmukh/jdeshmukh.github.io`).
  3. The Google Drive connector, used to read the public course project templates linked from the course site.
- **Verification levels used below:**
  - **V**: title, authors, venue and year agree across at least two sources (or one publisher/repository page). The DOI or URL was seen in a search result.
  - **P (partial)**: the work exists, but one field (venue, DOI, pages or some author names) could not be confirmed. The `.bib` note names the missing field.
  - **U (uncertain)**: not in the `.bib`. Do not cite without checking it first.
- The "contribution" sentences come only from the abstracts and repository descriptions that the search returned. I did not read full texts.
- **Action before submission (T-DEL-2):** run a link checker over every `doi`/`url` in `references.bib` from a machine with normal internet access, and fill in the fields that are marked missing.

## 1. Annotated references by theme

### (a) UAV and multi-UAV search and rescue (6 V/P)

| Key | Status | What it contributes (from abstract/listing) |
|---|---|---|
| `lyu2023uavsar` | V | Survey of UAVs for SAR in *Remote Sensing* 15(13):3266. Covers sensors for target perception and localization, path planning, task assignment and collision avoidance. A good umbrella citation. |
| `queralta2020collaborative` | V | IEEE Access survey of multi-robot SAR covering planning, coordination, perception and active vision. Lists coordination in **heterogeneous** multi-robot systems and sim-to-real transfer as open problems. Co-author given names are missing from the bib. |
| `scherer2015autonomous` | V | DroNet'15. A modular architecture for an autonomous multi-UAV SAR system (multicopters, distributed control, ROS, live video to a base station). Notes that a heterogeneous mix of UAVs and sensors means losing one vehicle does not defeat the mission. |
| `alotaibi2019lsar` | V | LSAR: a layered SAR algorithm for multi-UAV task distribution. Compared in simulation against max-sum, auction-based, LIAM and opportunistic allocation (rescue rate and time). |
| `hayat2017multiobjective` | P (no DOI) | ICRA 2017. A genetic-algorithm multi-objective planner for a UAV team that must find a target and then relay its information. Compares data-mule, relay-chain and hybrid communication strategies. |
| `waharte2009coordinated` | P (DOI only on an aggregator) | SECON 2009 workshop. Multiple quadrotors autonomously search for a stationary target. |
| *Goodrich et al., J. Field Robotics 2008, "Supporting wilderness search and rescue using a camera-equipped mini UAV"* | **U** | The DOI 10.1002/rob.20226 appeared in one reference list, but the authors, title wording and pages were not confirmed. Left out of the bib. |
| *Waharte & Trigoni 2010, "Supporting search and rescue operations with UAVs"* | **U** | Exists (Oxford pages), but the venue name could not be pinned down. Left out of the bib. |

### (b) Heterogeneous teams and coordinator/worker architectures (4 V + 2 in other themes)

| Key | Status | What it contributes |
|---|---|---|
| `surmann2019integration` | V | SSRR 2019. A USAR framework with **heterogeneous UAVs, a UAV task planner**, a UAV bridge, an image hub and 3D point-cloud generation. Developed in the EU TRADR project. The closest "central planner over several UAVs" system architecture. |
| `gunn2015dynamic` | V | J. Comput. Syst. Sci. 2015. Dynamic team formation for heterogeneous USAR robots. Teams adapt when robots are lost or added, evaluated in a simulated disaster victim search. A search snippet said simple robots that cannot tell victims from false victims create a **victim-verification task that a team coordinator assigns** to a more capable robot. That is a direct precedent for our coordinator-issued confirmation tasks (T-COORD-3). Confirm against the full text before relying on that detail. |
| `maza2011experimental` | V (given names missing) | JIRS 2011, AWARE project. A distributed decisional architecture for multi-UAV disaster management, with real-UAV experiments covering task allocation, conflict resolution and plan refining. |
| `parker1998alliance` | V (no DOI) | ALLIANCE: fault-tolerant cooperative control of **heterogeneous** robot teams (also listed under theme g). |
| `queralta2020collaborative` | V | Discusses heterogeneous SAR teams (see theme a). |

**"1 head + 2 sub drones" versus "1 coordinator + 3 scouts".** I found no paper that uses either exact configuration as a named design. Related patterns that do exist:

- "Mothership" UAVs that carry and launch small copters for SAR mapping, e.g. Emerald *Aircraft Engineering and Aerospace Technology*, DOI 10.1108/AEAT-12-2020-0320 (**U**: authors not confirmed). This is a physical carrier concept, not a coordination architecture.
- Leader-drone or relay roles. arXiv 2305.07862 uses a fixed-wing UAV as a communication relay for rotor UAVs (**U**: not checked further).
- Shriwastav & Song's "super-agent" at higher altitude that collects survivor information and recomputes coverage after UAV losses (`shriwastav2020coordinated`, theme g).

Our 1-coordinator + 3-scout split is a **centralized task-allocation design within a heterogeneous-role team**. Frame it with Gerkey & Matarić's MRTA taxonomy (`gerkey2004taxonomy`) and contrast it with decentralized CBBA and market methods (theme e), not as a new architecture.

### (c) Aerial person detection for SAR: datasets and detectors (8 V/P)

| Key | Status | What it contributes |
|---|---|---|
| `bozicstulic2019heridal` | V | IJCV 2019. Introduces **HERIDAL** (Mediterranean wilderness SAR imagery; a follow-up describes about 500 labelled 4000×3000 images plus about 68,750 patches) and a person detector for SAR. The search summary of the abstract gives 88.9% detection rate and 34.8% precision. |
| `sambolek2021sard` + `sambolek2021sarddata` | V | IEEE Access 2021 plus the IEEE DataPort dataset (DOI 10.21227/ahxm-k331). **SARD** has 1,981 drone frames of actors simulating injured or exhausted people, with poses labelled (standing, walking, running, sitting, lying). Compares Faster R-CNN, YOLOv4, RetinaNet and Cascade R-CNN on VisDrone and SARD, picks YOLOv4, and studies weather and motion-blur robustness. |
| `zhu2022visdrone` | V (DOI from a third party) | TPAMI 2022. **VisDrone** benchmark: 288 clips, 10,209 static images, more than 2.6M boxes, including pedestrians (from the official README). |
| `yu2020scalematch` | V | WACV 2020. **TinyPerson** and Scale Match for detecting very small people in aerial and long-range imagery. |
| `broyles2022wisard` | V | IROS 2022. **WiSARD**: visual and thermal drone imagery of wilderness SAR (Washington State), with synchronized visual-thermal pairs. Image counts differ between sources, so quote the dataset site. |
| `redmon2016yolo` | V | CVPR 2016. The original YOLO one-stage detector. Cite it as the detector family. |
| `jocher2023yolov8` | V (software) | Ultralytics YOLOv8 software citation, per the official docs. Use only if the perception agent uses Ultralytics. |

Relevance: T-PER-2 needs a real, public aerial-person or SAR dataset. HERIDAL and SARD are SAR-specific, TinyPerson and VisDrone are general aerial-person data, and WiSARD adds thermal.

### (d) Target geolocation from UAV imagery and multi-observation fusion (4 V/P)

| Key | Status | What it contributes |
|---|---|---|
| `barber2006vision` | V | JIRS 2006. Computes the GPS location of a ground object imaged from a fixed-wing MAV using camera geometry and vehicle pose. This is the classic pixel + pose + camera model geolocation reference (T-PER-3). A related ACC 2006 paper reports localization to within 11 m. |
| `rudol2008human` | P (venue from file name only) | Human detection from fused thermal and colour imagery on board a UAV, with geolocalization, for SAR. |
| `rudol2024fusion` | V (preprint) | arXiv 2024. Detections (boxes and confidences) from one or more UAVs are fused by a probabilistic algorithm into a **geolocated map of the probability that each location contains or does not contain an object class**, using a sensor model for positive and negative observations. The closest prior work for our coordinator's duplicate-tag merging and confidence fusion. |
| `bourgault2003optimal` | V (STAR volume missing) | FSR 2003. Recursive Bayesian search for a lost target over a gridded probability map. Background for probability-of-detection and coverage maps. |

Deduplication note: one 2025 multi-robot triage paper (arXiv 2512.08754, **U**) fuses repeated UAV detections by spatial clustering and assigns a persistent casualty ID. It is a plausible secondary citation if our merge step clusters tags, but it was not verified beyond the search snippet.

### (e) Coverage path planning and task allocation (6 V/P)

| Key | Status | What it contributes |
|---|---|---|
| `choset1997boustrophedon` | V | FSR'97. **Boustrophedon cellular decomposition**: exact decomposition into cells, each covered by back-and-forth sweeps. Provably complete. (Search results date it 1997, not 1998.) |
| `galceran2013survey` | V | RAS 2013. The standard survey of coverage path planning. |
| `kapoutsis2017darp` | V | JIRS 2017. **DARP** divides an area into equal per-robot regions, then plans each region with Spanning Tree Coverage. Open-source implementation at github.com/alice-st/DARP. |
| `choi2009cbba` | V | T-RO 2009. **CBAA/CBBA**: decentralized auction plus consensus. Converges to conflict-free assignments with worst-case performance guarantees. |
| `gerkey2004taxonomy` | V | IJRR 2004. Taxonomy of multi-robot task allocation (MRTA) and its links to optimal assignment. |
| `dias2006market` | V (no DOI) | Proc. IEEE 2006. Survey of market- and auction-based multirobot coordination. |

### (f) Signal Temporal Logic, robustness and falsification (15 V/P + 4 closest-work items)

Foundations:

| Key | Status | What it contributes |
|---|---|---|
| `maler2004monitoring` | V | FORMATS/FTRTFT 2004. Introduces the temporal logic for continuous signals now called **STL**, with monitoring. |
| `fainekos2009robustness` | P (no DOI page seen) | TCS 410(42) 2009. **Robustness (quantitative) semantics** of temporal logic over continuous-time signals. Positive robustness means satisfaction, negative means violation. Confirmed only through citing papers' reference lists. |
| `donze2010robust` | V | FORMATS 2010. **Space and time robustness** for STL over real-valued signals. |
| `deshmukh2017robust` | V (no DOI) | FMSD 2017. Robust **online** monitoring of STL on partial traces (robust satisfaction intervals). Its first author teaches CSCI 513. |
| `bartocci2018survey` | V | LNCS 10457, 2018. Survey of specification-based monitoring of CPS: theory, tools and applications. |

Tools and falsification:

| Key | Status | What it contributes |
|---|---|---|
| `donze2010breach` | V | CAV 2010. **Breach** (MATLAB) toolbox. |
| `annapureddy2011staliro` | V (no DOI or pages) | TACAS 2011. **S-TaLiRo**: falsifies MTL properties of Simulink/hybrid models by minimizing robustness with stochastic global optimization, and returns the lowest-robustness trace. |
| `thibeault2021psytaliro` | V | **PSY-TaLiRo** (Python): a modular falsification toolbox with swappable robustness backends and optimizers. Citation taken from the official README. A natural fit for T-FORM-3. |
| `nickovic2020rtamt` | V | ATVA 2020. **RTAMT**: online and offline STL robustness monitors (discrete and dense time), plus ROS integration. A natural fit for T-FORM-1. |
| `menghi2023archcomp` | V | **ARCH-COMP 2023 Falsification** category report (benchmarks, tools, results). Use it to justify the falsification method and budget. |
| `corso2021survey` | V | JAIR 2021. Survey of black-box safety validation of CPS (optimization, path planning, RL, importance sampling). |

STL applied to drones and swarms:

| Key | Status | What it contributes |
|---|---|---|
| `raman2014mpc` | V | CDC 2014. MPC with STL constraints encoded as MILP. The standard "STL for control" citation. |
| `pant2017smooth` | V (no DOI) | CCTA 2017. Smooth robustness used for control, including **two quadrotors** in an air-traffic scenario. |
| `pant2018flybylogic` | V | ICCPS 2018. **Fly-by-Logic**: maximizes STL robustness to plan multi-quadrotor fleet trajectories. Simulation plus Crazyflie experiments. |
| `bartocci2017strel` | V | MEMOCODE 2017. **STREL** spatio-temporal logic for mobile, spatially distributed CPS. Cite it if separation specs are discussed as spatial properties of a swarm. |

### (g) Fault tolerance in multi-robot systems (4 V/P + 1 closest-work item)

| Key | Status | What it contributes |
|---|---|---|
| `parker1998alliance` | V (no DOI) | ALLIANCE: behaviour-based, fully distributed architecture. Motivations (impatience, acquiescence) let robots take over tasks from failed teammates. |
| `chandra1996failure` | V | JACM 1996. Formal unreliable failure detectors (completeness and accuracy). The theoretical basis for the timeout-based heartbeat detection in T-FAULT-1. |
| `ozkan2010faulttolerant` | V | IJARS 2010. Fault-tolerant multi-robot **coverage** architecture that detects robot failure with a **heartbeat** strategy. Real P3-DX robots and simulation. |
| `shriwastav2020coordinated` | P (venue from a citing paper) | Fixed-wing UAV coverage that tolerates simultaneous UAV losses. A higher-altitude "super-agent" collects survivor info and recomputes coverage. |
| `giacomossi2026market` | V (co-authors missing) | See §3. |

## 2. Course findings: USC CSCI 513

Sources: the course website source at `raw.githubusercontent.com/jdeshmukh/jdeshmukh.github.io/master/teaching/cs513-autocps-fall-2026/{index,schedule,projects,policies}.html` (served at `https://jdeshmukh.github.io/teaching/cs513-autocps-fall-2026/`), the earlier Fall 2022 to Fall 2025 versions of the same pages, the USC Schedule of Classes (found by search: `https://classes.usc.edu/term-20253/course/csci-513`), and the course's public Google Docs templates, read through the Drive connector. Raw copies were saved during research but are not kept in the repo.

- **Instructor:** Prof. Jyotirmoy V. Deshmukh, USC Viterbi (CS and ECE). He has taught every listed offering, Fall 2020 to Fall 2026. He is a co-author of `deshmukh2017robust` and `bartocci2018survey`, so cite his STL monitoring work accurately.
- **Scope (Fall 2026 page):** building autonomous systems "while keeping safety as the foremost concern". Part 1 covers models of computation and linear/nonlinear control. Part 2 covers formal specification languages and advanced testing. Part 3 covers perception, planning, navigation and RL. Learning objectives include "write formal requirements for CPS models and perform testing" and "basics of simulation-based testing and falsification".
- **Fall 2026 schedule:** Temporal Logic (10/6), **Signal Temporal Logic** (10/13), Verification I/II, **Modern Perception for Autonomy** (10/27), **Path Planning** (11/10), RL, Multi-agent Systems (11/24), **Project Presentations 12/1**, and **"12/10 Hard Deadline! Final Project Reports Due"**. That matches our Dec 10 deadline. Our project covers STL, falsification, perception, path planning and multi-agent topics, which lines up well with the syllabus.
- **Report template** (course "Report Template" Google Doc): Title and authors; Abstract (one paragraph); 1 Introduction (motivation, problem statement); **2 Background/Preliminaries and Related Work (technical background, prior approaches)**; 3 Solution Overview (architecture, assumptions and constraints); 4 Methods/Algorithms ("**Highlight what's new**"); 5 Implementation (software stack, integration details); 6 Experimental Results (quantitative, qualitative, and "**Analysis and Discussion: This is important**"); 7 Conclusion.
- **Proposal template** asked for a literature survey of at least 3 papers, reports, blog posts or websites.
- **Policies:** collaborative projects should have an equal distribution of work. **GenAI is allowed, but "every use of a Gen AI tool should be properly cited and indicated"**. Homework answers that look chatbot-generated without the student's own explanation get 0. This supports the AI-use declaration in T-DEL-1 and the AI-use log in T-DEL-6.
- **Not found publicly:** a page limit (our 15-page limit is not on the public pages, so it presumably comes from the team or registration), grading weights, and a rubric. The Fall 2026 index page still carries a "Fall 2025" heading (template carry-over). The time listed there is 3:30–6:50pm in SGM 101.
- **Suggestion to the coordinator:** T-DEL-1's skeleton and the course template are compatible. Map "related work" to §2, "architecture" to §3, "perception, coordination, formal specs, fault tolerance" to §4/5, "evaluation" to §6, and keep "limitations, contributions, AI-use declaration" at the end. Put a short "What's new" paragraph at the top of §4, because the template asks for it.

## 3. Closest prior work and how we differ

I searched specifically for papers that combine UAV swarms, SAR, STL, falsification and fault tolerance. **None of the searches found a work that combines all of them.** This is a limited search (web search only, no Scholar or DBLP access), so the report should say "to our knowledge", not "first".

1. **Giacomossi et al. 2026, "Market-Based Replanning for Safety-Critical UAV Swarms in Search and Rescue Missions"** (`giacomossi2026market`; arXiv 2606.01970; MIPRO 2026 per the MDU listing). A fault-tolerant SAR swarm. A reverse-auction market reallocates search sectors with distance-weighted bids when agents degrade (battery, crash). A geometric consensus protocol verifies targets. Evaluated in physics-based simulation with 8 agents and stochastic fault injection. *Closest on fault-tolerant SAR coordination and target confirmation.*
   - **How we differ:** (i) a heterogeneous centralized coordinator with 3 scouts instead of a decentralized market; (ii) safety and liveness requirements written in **STL and checked by robustness monitoring plus optimization-based falsification** over scenario and fault parameters. The snippets I saw did not mention temporal-logic specs for this paper, but that needs checking against its full text. (iii) A **trained image detector** evaluated on a public SAR dataset, with geotags computed from pixels, pose and camera, instead of abstract target sensing. Detail (iii) about their sensing is also unverified.
2. **Duarte 2016, MSc thesis (IST Lisbon), "Multi-UAV Mission Coordination using Signal Temporal Logic Specifications"** (`duarte2016stl`), plus the related Fly-by-Logic line (`pant2018flybylogic`) and Fiaz & Baras (`fiaz2019mtl`, MTL rescue-mission planning). These use temporal logic to **synthesize** multi-UAV SAR plans and trajectories.
   - **How we differ:** we use STL to **monitor and falsify** a closed-loop system that includes perception, comms loss and scout failure, rather than for planning or synthesis. The specs act as test oracles, and counterexamples are replayed (T-FORM-3).
3. **Tuncali, Fainekos & Hoxha, NFM 2018 talk, "Application of Falsification Methods on the UxAS System"** (`tuncali2018uxas`, slides only). Robustness-guided falsification of the UxAS/AMASE UAV mission software, including area-search tasks, with disturbances as inputs.
   - **How we differ:** a multi-agent SAR team with learned perception and explicit fault injection (heartbeat-detected scout loss, comms blackout and packet loss) as falsification parameters. It uses open-source Python tooling (e.g., RTAMT, PSY-TaLiRo) and is evaluated across map sizes and failure rates.

Also worth one sentence each:

- `gunn2015dynamic` is a precedent for coordinator-issued victim-verification tasks.
- `rudol2024fusion` is a precedent for probabilistic fusion of geolocated detections.
- LiTelFuzz/RSFuzz (arXiv 2409.04736; Zhang et al., Xidian; **P**, not in the bib) is robustness-guided fuzzing of drone swarms using **LTL** behavioural constraints. It is the closest swarm-testing precedent, but it targets attack-induced logic bugs, not STL requirements of a SAR mission.

**Suggested contribution statement (no overclaiming):**
> "We integrate, in one reproducible open-source simulation, (1) learned aerial person detection with geometric geotagging and coordinator-side tag fusion, (2) a heterogeneous coordinator–scout task-allocation scheme with heartbeat-based failure detection and reallocation, and (3) STL specifications of separation, no-fly-zone, coverage-deadline and recovery requirements that are monitored on every run and falsification-tested over scenario and fault parameters. Prior work addresses these pieces separately [refs]; to our knowledge, few works evaluate a SAR swarm end-to-end against formal STL requirements under injected faults."

The novelty is the **integration and the evaluation methodology**, not any single algorithm. Do not claim new detection, coverage or STL algorithms.

## 4. Suggested one-page related-work outline for the report (about 450–550 words, about 25 citations)

1. **UAVs for SAR** (2–3 sentences): surveys `lyu2023uavsar`, `queralta2020collaborative`; multi-UAV SAR systems `scherer2015autonomous`, `alotaibi2019lsar`, `hayat2017multiobjective`; heterogeneous/USAR frameworks `surmann2019integration`, `maza2011experimental`. Gap: most of these evaluate mission performance but do not state formal requirements.
2. **Team organisation and allocation** (2–3 sentences): MRTA taxonomy `gerkey2004taxonomy`; auctions and markets `dias2006market`, CBBA `choi2009cbba`; coverage `choset1997boustrophedon`, `kapoutsis2017darp`, `galceran2013survey`. Position our coordinator–scout design as centralized allocation with sector-based coverage, and note coordinator-assigned verification tasks in `gunn2015dynamic`.
3. **Aerial person detection and geolocation** (3 sentences): datasets `bozicstulic2019heridal`, `sambolek2021sard`, `zhu2022visdrone`, `yu2020scalematch`, `broyles2022wisard`; detector `redmon2016yolo` (plus `jocher2023yolov8` if used); geolocation `barber2006vision`, `rudol2008human`; probabilistic fusion `rudol2024fusion`, `bourgault2003optimal`.
4. **STL, robustness and falsification** (3–4 sentences): `maler2004monitoring`, `fainekos2009robustness`, `donze2010robust`, `deshmukh2017robust`, survey `bartocci2018survey`; tools `donze2010breach`, `annapureddy2011staliro`, `thibeault2021psytaliro`, `nickovic2020rtamt`; benchmarks `menghi2023archcomp`; black-box validation survey `corso2021survey`. STL for drones: `raman2014mpc`, `pant2018flybylogic`, `duarte2016stl`; falsification of a UAV mission system `tuncali2018uxas`.
5. **Fault tolerance** (2 sentences): `parker1998alliance`, `chandra1996failure`, `ozkan2010faulttolerant`, `shriwastav2020coordinated`, `giacomossi2026market`.
6. **Positioning** (2 sentences): the contribution statement from §3.

## 5. Open items and uncertainties

- No DOI in this file was resolved by machine (all APIs were blocked). Run a link check (T-DEL-2) before submission.
- Fields that are missing or marked partial in the bib:
  - DOI: `fainekos2009robustness`, `annapureddy2011staliro`, `deshmukh2017robust`, `dias2006market`, `parker1998alliance`, `pant2017smooth`, `hayat2017multiobjective`
  - venue: `rudol2008human`, `shriwastav2020coordinated`
  - co-author names: `giacomossi2026market`, `menghi2023archcomp`, `maza2011experimental`, `queralta2020collaborative`, `raman2014mpc`, `bartocci2017strel`, `bartocci2018survey`, `redmon2016yolo`, `shah2017airsim`
  - DOI source: the VisDrone DOI comes from a third-party reference list.
- Left out as **U**: Goodrich et al. JFR 2008; Waharte & Trigoni 2010; the mothership AEAT paper; arXiv 2305.07862; arXiv 2512.08754 (triage clustering); the 2026 "dual-altitude UAV swarm" ScienceDirect paper (not confirmed at all).
- `shah2017airsim` (AirSim) is in the bib only because the course resources doc lists it. Cite it only if the simulation agent uses it.
