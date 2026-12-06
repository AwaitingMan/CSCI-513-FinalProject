# Requirements

Version 2, 2026-12-05. Version 1 (locked 2026-10-31) listed 26 pass/fail targets that the AI coordinator
wrote before the research phase. Most of them were our own additions, not course requirements, and cost
time without being asked for. On 2026-12-05 Hirak Desai removed every requirement that is not a course
requirement or part of the registered pitch. The change log at the bottom lists each one.

Only a human team member changes this file, and every change goes in the change log.

## 1. Course requirements (CSCI 513, Fall 2026)

Source: the course website (`https://jdeshmukh.github.io/teaching/cs513-autocps-fall-2026/`, schedule and
policies pages) and the course report template, as recorded in `docs/research/07-related-work.md` section 2.

| ID | Requirement |
|---|---|
| C-1 | Final project report, due **Dec 10, 2026** (hard deadline). |
| C-2 | Report follows the course template `docs/course/final_report_template.pdf` (section 1.1 below). |
| C-3 | Team project presentation: a **recorded 10-minute talk** (date still to be confirmed). Rubric: `docs/course/presentation_rubric.pdf`. |
| C-4 | Every use of a GenAI tool is cited and indicated (`AI_LOG.md`, plus a declaration in the report). |
| C-5 | Equal distribution of work across team members. |

The template sets no page limit, and no report rubric was found.

### 1.1 Report template (from `docs/course/final_report_template.pdf`)

| Section | What it must contain |
|---|---|
| Title, authors | All team members (template shows five) |
| Abstract | One self-contained paragraph: problem, motivation, approach, principal results |
| 1 Introduction | Motivation (why important and challenging); problem statement (inputs, outputs, objectives, requirements), kept separate from the solution |
| 2 Background and related work | Math concepts, notation, models; prior work with citations and how we differ |
| 3 Solution overview | Architecture (diagram where useful); assumptions and constraints |
| 4 Methods / algorithms | Methods in enough detail (equations, pseudocode, formal definitions); **novelty**: our contributions vs existing tools |
| 5 Implementation | Software stack, libraries, simulators, hardware; new components, integration, nontrivial challenges |
| 6 Experimental results | Setup (scenarios, datasets, metrics, baselines, parameters); quantitative results with labelled axes, units, captions; qualitative examples; **analysis and discussion ("this is important")**: interpret, failure cases, limitations, evidence vs conjecture |
| 7 Conclusion | Contributions, key challenge overcome, limitations, future work |
| References | All papers, software, datasets, consistent style |
| Appendices | Optional |

Throughout the report: explain how, where and why formal reasoning was used, its assumptions, and what it
established. **Distinguish formal guarantees from empirical evidence.**

### Presentation rubric (from `docs/course/presentation_rubric.pdf`)

Suggested structure, about 10 minutes in total:

| Time | Section | What it must do |
|---|---|---|
| 1 min | Motivation | Why the problem matters |
| 2 min | Problem definition | Precise problem, assumptions, objectives, constraints; no solution yet |
| 3 min | Solution approach | Key technical ingredients and why we chose them |
| 3 min | Results and findings | What the results tell us, not just the numbers |
| 1 min | Challenges and conclusion | Hardest challenge, contributions, key takeaway |

Graded on 5 criteria, 20 points each (100 total):

| Criterion | What earns points |
|---|---|
| A. Novelty | Say clearly what is new: a new domain, approach, or combination of existing methods counts |
| B. Perceived difficulty | Convince the audience why it was hard (uncertainty, integration, scale), not that it took long |
| C. Technical rigor and formal reasoning | Precise formulation; correct techniques; formal reasoning that actually contributed; evidence; known assumptions and limits |
| D. Clarity of slides | Readable fonts, logical order, meaningful figures; unrefined AI-generated slides lose points |
| E. Communication | Clear narrative, time management, key takeaways |

Rules that apply:
1. The talk must explain **how, where and why formal reasoning was used**, and what it let us establish.
   Naming a method or showing an equation is not enough.
2. Narration must be the students' own voices. **No AI-generated voice.**
3. GenAI may help make slides, but the team is responsible for their accuracy and quality.
4. Negative results and limitations are acceptable if they are investigated rigorously.
5. Not every member has to speak.

## 2. Project scope (registered pitch)

| ID | Scope |
|---|---|
| P-1 | Heterogeneous UAV swarm for search and rescue: 3 scout drones + 1 coordinator drone. |
| P-2 | Simulation only. |
| P-3 | Open-source tools only. |

## 3. What we build (no pass/fail bars)

This is the project as built, so the report has something to describe. None of these items has a numeric
threshold. Results are measured and reported as they come out.

- Simulator: generated scenarios, 3 scouts + 1 coordinator, downward cameras streaming frames.
- Perception: a person detector trained on real aerial images (HERIDAL) that sees only camera frames, geotags
  computed from pixel, pose and camera model, a confidence on every tag.
- Coordination: tag merging, coverage planning, task allocation, a lossy and delayed radio model.
- Fault tolerance: heartbeat failure detection and reassignment of a failed scout's area.
- Formal methods: STL specs (separation, no-fly zones, coverage, fault recovery) monitored on runs, and
  falsification over scenario and fault parameters (both are course topics).
- Experiments: whatever runs we report, from scripts, with the configuration recorded.

## 4. Honesty rules (kept: they cost nothing)

1. No invented facts, numbers or references.
2. Tune on tuning seeds and the train/val split only; report from held-out seeds and the test split.
3. Simulation numbers are labelled as simulation.

## Change log

| Date | Target (v1) | Old | New | Reason | Approved by |
|---|---|---|---|---|---|
| 2026-12-05 | T-SIM-1 | One command, 4 drones, headless, on CPU-only Linux (4 cores, no GPU) | Removed (one command still exists) | Linux/4-core constraint described the old cloud container; not a course requirement | Hirak Desai |
| 2026-12-05 | T-SIM-2 | Parametric and deterministic generator, identical trace hash | Removed (already true in code) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-SIM-3 | Simulated downward camera | Moved to section 3 (no bar) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-SIM-4 | Full matrix in under 3 h on "this machine" | Removed | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-PER-1 | Real detector, never reads ground truth | Moved to section 3 (no bar) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-PER-2 | Test-split AP50 >= 0.50 | Removed bar; AP50 measured and reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-PER-3 | Median geotag error <= 3.0 m on >= 3 held-out scenarios | Removed bar; error measured and reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-PER-4 | Confidence and location on every tag | Moved to section 3 (no bar) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-COORD-1 | Recall >= 0.90, false-victim rate <= 0.10 | Removed bar; measured and reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-COORD-2 | >= 95% coverage within T_max on 100% of no-fault runs | Removed bar; measured and reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-COORD-3 | Confirmation tasks change tag state | Removed | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-COORD-4 | Comms channel with configurable loss and delay | Moved to section 3 (no bar) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-FAULT-1 | Reassignment within 10 s of timeout | Removed bar; measured and reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-FAULT-2 | >= 95% coverage within 1.5 x T_max in >= 90% of fault runs | Removed | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-FAULT-3 | Mission completes under blackout and 30% loss | Removed | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-FORM-1 | STL specs with an open-source monitor | Moved to section 3 (no bar) | Course topic, but no course requirement on the project | Hirak Desai |
| 2026-12-05 | T-FORM-2 | Separation and NFZ specs hold on 100% of matrix runs | Removed bar; robustness reported | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-FORM-3 | Falsification budget >= 200 simulations per spec | Removed budget minimum | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-EVAL-1 | Matrix >= 45 runs (3 sizes x 3 failure levels x >= 5 seeds) | Removed minimum | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-EVAL-2 | Stats-check script and `make check` must pass | Removed (tool stays, optional) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-DEL-1 | Report <= 15 pages with our own skeleton | Replaced by C-1, C-2 (official course template `docs/course/final_report_template.pdf`; it sets no page limit) | 15-page limit had no course source | Hirak Desai |
| 2026-12-05 | T-DEL-2 | Every reference link-checked | Removed; honesty rule 1 stays | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-DEL-3 | Interactive replay dashboard | Removed | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-DEL-4 | Offline browser-based deck | Replaced by C-3 (any presentation format) | Not a course requirement | Hirak Desai |
| 2026-12-05 | T-DEL-5 | Narrated 3-5 min 1080p video | Replaced by C-3: the recorded 10-minute presentation, narrated by students (no AI voice) | The course rubric requires a recorded talk, not a separate explainer | Hirak Desai |
| 2026-12-05 | T-DEL-6 | Clean-clone reproduction; AI log | Clean-clone check removed; AI log kept as C-4 | Only the AI log is a course requirement | Hirak Desai |
