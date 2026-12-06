"""STL specifications, offline monitoring and falsification (T-FORM-1..3).

Modules:
  trace_io  read/write/validate 10 Hz trace files (swarm.interfaces.trace_columns()) and run metadata
  specs     the STL formulas (RTAMT syntax), derived signals and independent numpy references
  monitor   trace.csv -> robustness.json + robustness_signals.csv  (CLI: python -m swarm.formal.monitor)
  synth     synthetic traces with the exact column schema (satisfying and violating, per spec)
  toy_sim   small toy 4-drone model used to test the falsifier (NOT the project simulator)
  falsify   PSY-TaLiRo + Optuna TPE vs uniform random, counterexample saving (CLI: python -m swarm.formal.falsify)
  replay    re-simulate and re-monitor a saved counterexample (CLI: python -m swarm.formal.replay)
  sim_adapter  falsification parameters -> ScenarioConfig, and the plug for the real simulator
"""
