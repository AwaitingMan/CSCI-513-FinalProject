# Top-level targets. Formal & evaluation agent owns: check, monitor, falsify, eval (+ calibrate, selftest helpers).
# All Python runs in the project venv (Python 3.12; RTAMT and PSY-TaLiRo do not import on 3.13).

PY        ?= .venv/bin/python
CHECK_DIR ?= runs/check
REPORT    ?= docs/report/report.md
RESULTS   ?= results/matrix.csv
FALSIFY_CSV ?= results/falsification.csv
TRACE     ?= $(CHECK_DIR)/synth/fault_ok/trace.csv
SIM       ?= swarm.formal.toy_sim
SIM_RUNNER ?= swarm.formal.sim_adapter:run_config
OUT       ?= runs/falsify
BUDGET    ?= 200
REPEATS   ?= 1
SIM_SEED  ?= 0
PROCS     ?= 4
SPLIT     ?= held_out
EVAL_FLAGS ?=

.PHONY: check test monitor-sample selftest report-check monitor falsify calibrate eval

## check: unit tests + monitors on sample traces + stats-check self-test + stats check of the real report (T-EVAL-2)
check: test monitor-sample selftest report-check
	@echo "make check: all steps passed"

test:
	$(PY) -m pytest -q -p no:warnings swarm/tests

# Monitors on synthetic sample traces (one satisfying and one violating per spec). Exit != 0 on a numpy mismatch.
monitor-sample:
	rm -rf $(CHECK_DIR)/synth
	$(PY) -m swarm.formal.synth $(CHECK_DIR)/synth > /dev/null
	$(PY) -m swarm.formal.monitor $(CHECK_DIR)/synth/fault_ok/trace.csv
	$(PY) -m swarm.formal.monitor $(CHECK_DIR)/synth/separation_violation/trace.csv
	@for d in $(CHECK_DIR)/synth/*/; do $(PY) -m swarm.formal.monitor $$d/trace.csv --quiet || exit 1; done
	@echo "monitors: all synthetic sample traces evaluated, RTAMT == numpy reference"

# Synthetic end-to-end run of the evaluation pipeline: must pass on a correct report and fail on a corrupted one.
selftest:
	$(PY) -m swarm.experiments.selftest $(CHECK_DIR)/selftest

# Stats check of the real report against the real results CSVs. Skipped (with a loud note) until the report exists.
report-check:
	@if [ -f "$(REPORT)" ]; then \
	  srcs="--csv matrix=$(RESULTS)"; [ -f "$(FALSIFY_CSV)" ] && srcs="$$srcs --csv falsify=$(FALSIFY_CSV)"; \
	  $(PY) -m swarm.experiments.stats_check $(REPORT) $$srcs; \
	else echo "NOTE: $(REPORT) does not exist yet; the real report was NOT checked (only the self-test report)."; fi

## monitor: make monitor TRACE=runs/X/trace.csv   -> runs/X/robustness.json + robustness_signals.csv
monitor:
	$(PY) -m swarm.formal.monitor $(TRACE)

## falsify: make falsify SIM=swarm.formal.toy_sim OUT=runs/falsify_toy REPEATS=5
##          make falsify SIM=swarm.formal.sim_adapter OUT=runs/falsify_sim SIM_SEED=<tuning seed>
falsify:
	$(PY) -m swarm.formal.falsify --sim $(SIM) --out $(OUT) --budget $(BUDGET) --repeats $(REPEATS) \
	  --sim-seed $(SIM_SEED) --procs $(PROCS)

## calibrate: T_max per map size on tuning seeds (writes swarm/experiments/t_max.json)
calibrate:
	$(PY) -m swarm.experiments.calibrate --sim $(SIM_RUNNER) --procs $(PROCS)

## eval: the 45-run matrix on held-out seeds -> results/matrix.csv, results/plots/, results/dashboard.html
eval:
	$(PY) -m swarm.experiments.runner --split $(SPLIT) --sim $(SIM_RUNNER) --procs $(PROCS) $(EVAL_FLAGS)
