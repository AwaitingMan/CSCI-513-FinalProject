"""Falsification harness on the toy simulator: schema, determinism, campaign bookkeeping, counterexample replay."""
import json
from pathlib import Path

import numpy as np

from swarm.formal import falsify, replay, toy_sim, trace_io
from swarm.interfaces import trace_columns

P0 = {k: (lo + hi) / 2 for k, (lo, hi) in toy_sim.BOUNDS.items()}


def test_toy_trace_schema_and_determinism():
    a = toy_sim.simulate(P0, seed=3)
    b = toy_sim.simulate(P0, seed=3)
    assert list(a) == trace_columns()
    trace_io.validate(a)
    assert all(np.array_equal(a[c], b[c]) for c in a)
    c = toy_sim.simulate({**P0, "pkt_loss": 0.3}, seed=4)
    assert not np.array_equal(a["link_age_max"], c["link_age_max"])


def test_toy_landed_scout_leaves_separation():
    tr = toy_sim.simulate({**P0, "kill_scout_u": 0.5, "silent_drift_u": 0.0, "t_fail": 10.0})
    dead = tr["t"] >= 10.1
    assert np.all(tr["alive_s0"][dead] == 0)
    assert np.all(tr["sep_s0s1"][dead] == 1000.0)
    assert tr["truly_failed_s0"][-1] == 1 and tr["declared_failed_s0"][-1] == 1


def test_campaign_bookkeeping_and_replay(tmp_path):
    camp = falsify.CampaignSpec("detection", "random", 0, 12, 1000, 0, "swarm.formal.toy_sim", str(tmp_path))
    r = falsify.run_campaign(camp)
    assert r["n_sims"] == 12
    lines = Path(r["log"]).read_text().splitlines()
    assert len(lines) == 12
    rec = json.loads(lines[0])
    assert set(rec["params"]) == set(toy_sim.BOUNDS) and "separation" in rec["robustness"]
    assert r["falsified"], "detection is violated in ~25 % of uniform samples; 12 seeded samples should hit it"
    cex_files = sorted(p for p in (tmp_path / "detection" / "random_r0" / "cex").glob("*.json")
                       if not p.name.endswith(".replay.json"))
    assert cex_files
    kept = [p for p in cex_files if "trace" in json.loads(p.read_text())]
    assert kept and all(json.loads(p.read_text())["resim_identical"] for p in kept)
    out = replay.replay(kept[0])
    assert out["identical"] and out["still_violated"]
    # non-applicable specs (coverage_tmax on fault runs) are never saved as counterexamples
    assert not any(p.name.startswith("coverage_tmax") for p in cex_files)


def test_tpe_and_random_spend_the_same_budget(tmp_path):
    for m in falsify.METHODS:
        r = falsify.run_campaign(falsify.CampaignSpec("separation", m, 0, 15, 7, 0, "swarm.formal.toy_sim",
                                                      str(tmp_path)))
        assert r["n_sims"] == 15
        assert len(r["best_so_far"]) == 15 and all(np.diff(r["best_so_far"]) <= 0)

