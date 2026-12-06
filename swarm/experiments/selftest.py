"""End-to-end self-test of the evaluation pipeline on SYNTHETIC runs (no simulator needed). Used by `make check`.

    .venv/bin/python -m swarm.experiments.selftest runs/check/selftest

Steps: fake runner writes synthetic traces (swarm.formal.synth) for the tuning seeds -> T_max calibration -> the full
held-out matrix (45 runs) -> monitors -> results CSV, plots, dashboard -> a sample report whose tags are filled from
the CSV -> stats check must PASS -> one number and one figure are corrupted -> stats check must FAIL.
Every number produced here is synthetic and must never be reported.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from swarm.experiments import calibrate, runner, stats_check
from swarm.experiments import config as xcfg
from swarm.formal import synth

SIZE_T_FULL = {"small": 100.0, "medium": 130.0, "large": 160.0}


def fake_run_config(cfg, out_dir) -> Path:
    """Synthetic stand-in for the simulator: deterministic in (seed, map size, failure level)."""
    rng = np.random.default_rng([cfg.seed, ["small", "medium", "large"].index(cfg.map_size)])
    t_full = SIZE_T_FULL[cfg.map_size] * (1 + 0.08 * rng.random())
    level = cfg.faults.level
    tmax = cfg.t_max_s or 1.2 * SIZE_T_FULL[cfg.map_size]
    k = replace(synth.BASE, t_end=round(1.6 * tmax, 1), t_max=cfg.t_max_s, fault_level=level,
                sep_pass_m=2.0 + 3.0 * rng.random(), t_full=t_full, pkt_loss=cfg.comms.loss)
    if level in ("low", "high"):
        k = replace(k, blackout_start=round(0.3 * tmax, 1), blackout_len=cfg.faults.blackout_len_s,
                    recover_delay_s=0.5, t_full=t_full * 1.15)
    if level == "high":
        k = replace(k, kill_scout=f"s{cfg.seed % 3}", t_fail=round(0.25 * tmax, 1),
                    reassign_delay_s=2.0 + 4.0 * rng.random())
    p = synth.write_scenario(k, out_dir, name=f"selftest {cfg.map_size}/{level}", seed=cfg.seed)
    meta = json.loads((Path(out_dir) / "meta.json").read_text())
    meta["config"] = json.loads(json.dumps(meta["config"]) )
    meta["config"].update(map_size=cfg.map_size, d_min_m=cfg.d_min_m)
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=1))
    n_true = 20
    matched = int(rng.integers(17, 21))
    n_rep = matched + int(rng.integers(0, 3))
    (Path(out_dir) / "score.json").write_text(json.dumps({
        "source": "selftest (synthetic)", "n_true": n_true, "n_reported": n_rep, "matched": matched,
        "recall": matched / n_true, "precision": matched / n_rep, "false_victim_rate": 1 - matched / n_rep,
        "geotag_err_median_m": float(1.5 + rng.random())}))
    return p


SAMPLE_REPORT = """# Sample report (synthetic self-test data, not results)

The matrix has <!--num:matrix.n_runs-->0 runs over <!--num:matrix.n_seeds-->0 held-out seeds.
Separation and no-fly-zone specs held on <!--num:form2.pass_pct-->0.0 % of runs; the smallest separation
robustness was <!--num:form2.min_rho_separation_m-->0.00 m.
No-fault coverage met the deadline in <!--num:coord2.pass_pct-->0.0 % of runs; mean time to 95 % coverage on the small
map was <!--num:mean(t95_s | map_size=small, failure_level=none)-->0.0 s.
With one scout killed, <!--num:pct(coverage_ok==1 | failure_level=high)-->0.0 % of runs met 1.5 x T_max.
Pooled victim recall: <!--num:coord1.recall_pooled-->0.000.

![coverage](plots/coverage_curves.png)
![robustness](plots/robustness_distributions.png)
"""


def run(out: Path, procs: int = 4) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = xcfg.load()
    # 1. calibration on tuning seeds with the fake runner
    calib_rows = [calibrate._job((cfg["_path"], xcfg.RunSpec(m, "none", s, "tuning"),
                                  "swarm.experiments.selftest:fake_run_config", str(out / "calib"), False, False))
                  for m in cfg["matrix"]["map_sizes"] for s in xcfg.seeds(cfg, "tuning")]
    tmax_doc = {"t_max": calibrate.compute(cfg, calib_rows), "split": "tuning", "source": "selftest (synthetic)"}
    tmax_file = out / "t_max.json"
    tmax_file.write_text(json.dumps(calibrate.clean(tmax_doc), indent=1))
    # 2. held-out matrix
    res = runner.run_matrix(cfg["_path"], "held_out", "swarm.experiments.selftest:fake_run_config", out / "runs",
                            out / "matrix.csv", procs=procs, frames=False, allow_unfrozen=True,
                            t_max_file=str(tmax_file), plots_dir=out / "plots", dashboard=out / "dashboard.html")
    # 3. sample report: fill, check (must pass), corrupt, check (must fail)
    rep = out / "sample_report.md"
    rep.write_text(SAMPLE_REPORT)
    srcs = {"matrix": out / "matrix.csv"}
    stats_check.check(rep, srcs, fill=True)
    good = stats_check.check(rep, srcs)
    txt = rep.read_text()
    bad_rep = out / "sample_report_corrupted.md"
    i = txt.index("<!--num:form2.min_rho_separation_m-->") + len("<!--num:form2.min_rho_separation_m-->")
    j = i + txt[i:].index(" ")
    corrupted = txt[:i] + f"{float(txt[i:j]) + 0.01:.2f}" + txt[j:]
    bad_rep.write_text(corrupted.replace("plots/robustness_distributions.png", "plots/missing.png"))
    bad = stats_check.check(bad_rep, srcs)
    return {"t_max": {m: r["t_max_s"] for m, r in tmax_doc["t_max"].items()}, **res, "sample_report": str(rep),
            "good_check_ok": good["ok"], "good_checked": len(good["checked"]), "good_figures": len(good["figures"]),
            "corrupted_check_ok": bad["ok"], "corrupted_problems": bad["problems"], "good_problems": good["problems"]}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "runs/check/selftest")
    r = run(out)
    print(json.dumps({k: v for k, v in r.items() if k != "plots"}, indent=1))
    ok = r["good_check_ok"] and not r["corrupted_check_ok"] and r["n_runs"] == 45 and len(r["corrupted_problems"]) == 2
    print("selftest", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
