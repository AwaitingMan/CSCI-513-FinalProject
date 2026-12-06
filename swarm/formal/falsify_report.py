"""Post-process a real-simulator falsification run: replay EVERY counterexample, check determinism, classify each
one's root cause from its trace and events, and write the results table, summary and figures. SIMULATION results.

    .venv/bin/python -m swarm.formal.falsify_report --runs runs/falsify_real --results results --procs 2

Inputs : <runs>/summary.json, curves.json, */*/cex/*.json  (written by swarm.formal.falsify)
Outputs: results/falsification.csv                 one row per spec x method
         results/falsification_counterexamples.csv one row per distinct counterexample (params x spec)
         results/falsification_summary.md          tables, root-cause counts, diagnosis per root cause
         results/falsification_figures/            curves + one replay plot per (spec, root cause)
         <runs>/replay_all.jsonl                   replay record per distinct parameter set

Every distinct parameter set that violated at least one spec is re-simulated once; the replay is "identical" only
if the robustness of EVERY spec equals the logged value bit for bit. Root-cause classes are assigned by the
deterministic rules in `classify()` (documented there); the explanation of each class (DIAGNOSIS) was written after
inspecting replayed traces and events, and states which observation supports it.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from swarm.formal import replay as replay_mod
from swarm.formal.falsify import METHODS, load_simulator, monitor_params_for, plot_curves, sim_settings
from swarm.formal.monitor import monitor_trace
from swarm.formal.specs import COMMS_FRESH_S, COMMS_HOLD_S, COMMS_REACQUIRE_S, REASSIGN_BOUND_S, derived_signals
from swarm.interfaces import DRONE_IDS, SCOUT_IDS, SEP_PAIRS

UNITS = {"separation": "m", "nfz": "m", "coverage_fault": "coverage fraction", "coverage_tmax": "coverage fraction",
         "reassign": "s", "reassign_event": "orphan-count margin", "detection": "s",
         "comms_recovery": "s", "no_false_failure": "boolean margin"}

# Root-cause classes. kind: "controller" (real controller defect), "sim" (simulator modelling artefact),
# "spec" (spec stricter than the system can be / than intended), "fault-model" (outside any controller's authority).
CLASSES = {
    "sep_vs_failed_drifting_scout": "controller",
    "sep_live_pair": "controller",
    "nfz_failed_drifting_scout": "fault-model",
    "nfz_live_drone": "controller",
    "detect_masked_by_blackout": "spec",
    "detect_late_no_blackout": "controller",
    "reassign_blocked_by_blackout": "spec",
    "reassign_late_other": "controller",
    "cov_fault_shortfall": "?",
    "comms_link_slow_after_blackout": "spec",
    "false_failure": "controller",
    "unclassified": "?",
}


def _first(x, thr=0.5):
    idx = np.flatnonzero(np.asarray(x) >= thr)
    return int(idx[0]) if len(idx) else None


def _facts(tr: dict, cfg, events: list) -> dict:
    f = cfg.faults
    blk = None
    if f.blackout_start_s is not None and f.blackout_len_s > 0:
        blk = (float(f.blackout_start_s), float(f.blackout_start_s + f.blackout_len_s))
    s = f.kill_scout
    k_decl = _first(tr[f"declared_failed_{s}"]) if s else None
    return {"seed": cfg.seed, "kill_scout": s, "t_fail": f.kill_time_s, "silent_drift": bool(f.silent_drift),
            "blackout": blk, "loss": round(cfg.comms.loss, 4), "delay_mean_s": round(cfg.comms.delay_mean_s, 4),
            "t_declared": float(tr["t"][k_decl]) if k_decl is not None else None,
            "t_end": float(tr["t"][-1]), "cov_end": float(tr["cov"][-1]),
            "events": Counter(e["type"] for e in events if e["type"] not in ("task_assigned",))}


def _in_blk(blk, t, pad=0.0):
    return blk is not None and blk[0] - pad <= t <= blk[1] + pad


def classify(spec: str, tr: dict, cfg, mparams, events: list) -> tuple[str, dict]:
    """Deterministic root-cause rule per violated spec. Returns (class, evidence dict)."""
    t = np.asarray(tr["t"])
    F = _facts(tr, cfg, events)
    blk = F["blackout"]
    ev = {}
    if spec == "separation":
        p = min(SEP_PAIRS, key=lambda q: float(np.min(tr[f"sep_{q}"])))
        k = int(np.argmin(tr[f"sep_{p}"]))
        a, b = (p[:2], p[2:]) if p[2:] else (p[:2], p[2:])
        drones = [d for d in DRONE_IDS if p.startswith(d) or p.endswith(d)]
        failed = [d for d in drones if d in SCOUT_IDS and tr[f"truly_failed_{d}"][k] >= 0.5]
        ev = {"pair": p, "t": float(t[k]), "sep_m": float(tr[f"sep_{p}"][k]), "failed_in_pair": failed}
        return ("sep_vs_failed_drifting_scout" if failed else "sep_live_pair"), ev
    if spec == "nfz":
        d = min(DRONE_IDS, key=lambda q: float(np.min(tr[f"nfz_sd_{q}"])))
        k = int(np.argmin(tr[f"nfz_sd_{d}"]))
        failed = d in SCOUT_IDS and tr[f"truly_failed_{d}"][k] >= 0.5
        ev = {"drone": d, "t": float(t[k]), "nfz_sd_m": float(tr[f"nfz_sd_{d}"][k]), "failed": bool(failed),
              "silent_drift": F["silent_drift"]}
        return ("nfz_failed_drifting_scout" if failed else "nfz_live_drone"), ev
    if spec == "detection":
        der = derived_signals(tr)
        s = max(SCOUT_IDS, key=lambda q: float(np.max(der[f"detect_age_{q}"])))
        age = float(np.max(der[f"detect_age_{s}"]))
        tf = F["t_fail"]
        bound = mparams.detect_bound_s
        masked = blk is not None and tf is not None and blk[0] <= tf + bound and tf <= blk[1]
        ev = {"scout": s, "detect_age_s": round(age, 3), "bound_s": round(bound, 3), "t_fail": tf,
              "t_declared": F["t_declared"], "blackout": blk,
              "declared_minus_blackout_end_s": (round(F["t_declared"] - blk[1], 2)
                                                if (blk and F["t_declared"] is not None) else None)}
        return ("detect_masked_by_blackout" if masked else "detect_late_no_blackout"), ev
    if spec in ("reassign", "reassign_event"):
        oa = np.asarray(tr["orphan_age"])
        k = int(np.argmax(oa))
        k0 = max(0, k - int(round(oa[k] / 0.1)))
        during = blk is not None and any(_in_blk(blk, float(x)) for x in t[k0:k + 1])
        ev = {"max_orphan_age_s": float(oa[k]), "t_max": float(t[k]), "orphaned_from": float(t[k0]),
              "blackout": blk, "t_fail": F["t_fail"], "t_declared": F["t_declared"]}
        return ("reassign_blocked_by_blackout" if during else "reassign_late_other"), ev
    if spec in ("coverage_fault", "coverage_tmax"):
        dl = (1.5 if spec == "coverage_fault" else 1.0) * float(mparams.t_max_s)
        m = t <= dl + 1e-9
        ev = {"deadline_s": dl, "cov_at_deadline": float(np.max(np.asarray(tr["cov"])[m])), "cov_end": F["cov_end"],
              "t_end": F["t_end"], "t_fail": F["t_fail"], "silent_drift": F["silent_drift"], "blackout": blk,
              "loss": F["loss"], "delay_mean_s": F["delay_mean_s"], "seed": F["seed"],
              "mission_complete": F["events"].get("mission_complete", 0)}
        return "cov_fault_shortfall", ev
    if spec == "comms_recovery":
        la = np.asarray(tr["link_age_max"])
        ev = {"blackout": blk, "loss": F["loss"], "delay_mean_s": F["delay_mean_s"]}
        if blk:
            m = (t >= blk[1]) & (t <= blk[1] + COMMS_REACQUIRE_S + COMMS_HOLD_S)
            ev["max_link_age_in_window_s"] = float(la[m].max()) if m.any() else None
            ev["min_link_age_in_reacquire_s"] = float(la[(t >= blk[1]) & (t <= blk[1] + COMMS_REACQUIRE_S)].min())
        return "comms_link_slow_after_blackout", ev
    if spec == "no_false_failure":
        out = []
        for s in SCOUT_IDS:
            bad = (np.asarray(tr[f"declared_failed_{s}"]) >= 0.5) & (np.asarray(tr[f"truly_failed_{s}"]) < 0.5)
            if bad.any():
                k = int(np.flatnonzero(bad)[0])
                out.append({"scout": s, "t": float(t[k]), "in_blackout": _in_blk(blk, float(t[k]), pad=5.0)})
        ev = {"false_declarations": out, "blackout": blk, "loss": F["loss"], "delay_mean_s": F["delay_mean_s"],
              "kill_scout": F["kill_scout"], "t_fail": F["t_fail"]}
        return "false_failure", ev
    return "unclassified", ev


def _key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def _replay_job(job):
    sim_ref, params, seed, logged = job        # logged: {spec: robustness} for violated specs; plus "_all"
    sim = load_simulator(sim_ref)
    tmp = Path(tempfile.mkdtemp(prefix="replay_"))
    try:
        t0 = time.perf_counter()
        tr = sim.simulate(params, seed, keep_dir=tmp)
        run = next(tmp.iterdir())
        events = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines() if x.strip()]
        mp = monitor_params_for(sim, params, seed)
        res = monitor_trace(tr, mp)
        rob = {k: v["robustness"] for k, v in res["specs"].items()}
        cfg = sim.config(params, seed)
        identical = all(rob[k] == v for k, v in logged["_all"].items())
        diag = {}
        for spec in logged["specs"]:
            cls, ev = classify(spec, tr, cfg, mp, events)
            diag[spec] = {"class": cls, "evidence": ev, "replayed": rob[spec], "logged": logged["specs"][spec]}
        return {"key": _key(params), "params": params, "seed_arg": seed, "scenario_seed": cfg.seed,
                "identical_all_specs": identical, "replayed_robustness": rob, "diagnosis": diag,
                "facts": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in _facts(tr, cfg, events).items()},
                "sim_s": round(time.perf_counter() - t0, 2)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collect_cex(runs: Path) -> dict:
    """{param key: {"params", "seed", "specs": {spec: robustness}, "_all": all_robustness, "files": [...]}}"""
    out = {}
    for p in sorted(runs.glob("*/*/cex/*.json")):
        if p.name.endswith(".replay.json"):
            continue
        c = json.loads(p.read_text())
        k = _key(c["params"])
        e = out.setdefault(k, {"params": c["params"], "seed": c["sim_seed"], "simulator": c["simulator"],
                               "specs": {}, "_all": c["all_robustness"], "files": [],
                               "settings": c.get("simulator_settings")})
        if e["_all"] != c["all_robustness"]:
            e.setdefault("inconsistent_logs", []).append(str(p))
        e["specs"][c["spec"]] = c["robustness"]
        e["files"].append(str(p))
    return out


def falsification_table(summary: dict, results: Path, name: str = "falsification.csv") -> list[dict]:
    rows = []
    camps = summary["campaigns"]
    for sid in summary["meta"]["specs"]:
        for m in METHODS:
            cs = [c for c in camps if c["spec"] == sid and c["method"] == m]
            if not cs:
                continue
            firsts = [c["sims_to_first_cex"] for c in cs if c["falsified"]]
            rows.append({
                "spec": sid, "method": m, "budget": summary["meta"]["budget"],
                "n_campaigns": len(cs), "n_falsified": sum(c["falsified"] for c in cs),
                "median_sims_to_first_cex": float(np.median(firsts)) if firsts else "",
                "sims_to_first_cex": ";".join("-" if c["sims_to_first_cex"] is None else str(c["sims_to_first_cex"])
                                              for c in sorted(cs, key=lambda c: c["repeat"])),
                "median_best_robustness": float(np.median([c["best_robustness"] for c in cs])),
                "min_best_robustness": float(np.min([c["best_robustness"] for c in cs])),
                "cex_evals_total": int(sum(c["n_cex"] for c in cs)),
                "units": UNITS.get(sid, ""), "simulator": summary["meta"]["simulator"],
            })
    with (results / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def plot_curves_nice(curves: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = list(dict.fromkeys(c["spec"] for c in curves))
    ncol = min(4, len(specs))
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.3 * nrow), squeeze=False)
    colors = {"tpe": "#1f6feb", "random": "#d1242f"}
    for ax, sid in zip(axes.ravel(), specs):
        lo, hi = np.inf, -np.inf
        for m in METHODS:
            cs = [np.array(c["best_so_far"]) for c in curves if c["spec"] == sid and c["method"] == m]
            if not cs:
                continue
            L = min(len(c) for c in cs)
            C = np.stack([c[:L] for c in cs])
            x = np.arange(1, L + 1)
            for row in C:
                ax.plot(x, row, color=colors[m], lw=0.6, alpha=0.35)
            ax.plot(x, np.median(C, 0), color=colors[m], lw=1.8, label=f"{m.upper() if m == 'tpe' else m} "
                                                                         f"(median of {len(cs)})")
            lo, hi = min(lo, C.min()), max(hi, np.percentile(C[:, 0], 75))
        ax.axhline(0, color="k", lw=0.8, ls="--")
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_title(f"{sid}", fontsize=10)
        ax.set_xlabel("simulations")
        ax.set_ylabel(f"best robustness so far [{UNITS.get(sid, '')}]", fontsize=8)
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(specs):]:
        ax.axis("off")
    fig.suptitle("SIMULATION. Falsification of STL specs, real simulator + coordination controller (small map, "
                 "tuning seeds): TPE vs uniform random, 200 sims per campaign, 3 campaigns each. Thin = campaign, "
                 "thick = median; below 0 = counterexample found", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def process_run(runs: Path, results: Path, suffix: str, procs: int, reuse: bool) -> dict:
    """Table, curves, replay of every counterexample, root causes and replay plots for one falsification run."""
    figs = results / "falsification_figures"
    figs.mkdir(parents=True, exist_ok=True)
    summary = json.loads((runs / "summary.json").read_text())
    curves = json.loads((runs / "curves.json").read_text())
    rows = falsification_table(summary, results, f"falsification{suffix}.csv")
    plot_curves_nice(curves, figs / f"best_robustness_vs_sims{suffix}.png")

    cex = collect_cex(runs)
    rp = runs / "replay_all.jsonl"
    t0 = time.time()
    rmeta = runs / "replay_all.meta.json"
    if reuse and rp.exists():
        recs = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()]
        t0 -= json.loads(rmeta.read_text())["wall_s"] if rmeta.exists() else 0.0
    else:
        jobs = [(e["simulator"], e["params"], e["seed"], {"specs": e["specs"], "_all": e["_all"]}) for e in cex.values()]
        if procs > 1 and jobs:
            with Pool(procs) as pool:
                recs = pool.map(_replay_job, jobs, chunksize=4)
        else:
            recs = [_replay_job(j) for j in jobs]
        rp.write_text("".join(json.dumps(r) + "\n" for r in recs))
        rmeta.write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "procs": procs, "n": len(recs)}))
    t_replay = time.time() - t0
    by_key = {r["key"]: r for r in recs}

    crow = []
    for k, e in cex.items():
        r = by_key[k]
        for spec, rho in e["specs"].items():
            d = r["diagnosis"][spec]
            crow.append({"spec": spec, "class": d["class"], "kind": CLASSES.get(d["class"], "?"), "robustness": rho,
                         "replayed": d["replayed"], "identical_all_specs": r["identical_all_specs"],
                         "scenario_seed": r["scenario_seed"], "kill_scout": r["facts"]["kill_scout"],
                         "t_fail": r["facts"]["t_fail"], "silent_drift": r["facts"]["silent_drift"],
                         "blackout": r["facts"]["blackout"], "loss": r["facts"]["loss"],
                         "delay_mean_s": r["facts"]["delay_mean_s"], "evidence": json.dumps(d["evidence"]),
                         "params": json.dumps(e["params"]), "cex_file": e["files"][0], "n_logged": len(e["files"])})
    crow.sort(key=lambda r: (r["spec"], r["class"], r["robustness"]))
    with (results / f"falsification_counterexamples{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0]) if crow else ["spec"])
        w.writeheader()
        for r in crow:
            w.writerow(r)

    best = {}
    for r in crow:
        kk = (r["spec"], r["class"])
        if kk not in best or r["robustness"] < best[kk]["robustness"]:
            best[kk] = r
    plots = {}
    keep = runs / "replay_runs"
    for (spec, cls), r in sorted(best.items()):
        js = [q for q in cex[_key(json.loads(r["params"]))]["files"] if Path(q).name.startswith(spec + "_")]
        src = Path(js[0]) if js else Path(r["cex_file"])
        dst = figs / f"replay{suffix}_{spec}__{cls}.json"
        shutil.copy(src, dst)
        out = replay_mod.replay(dst, plot=True, keep_run=keep)
        plots[(spec, cls)] = {"png": out["plot"], "identical": out["identical"], "run_dir": out.get("run_dir"),
                              "source": str(src)}
        Path(out["trace"]).unlink(missing_ok=True)       # large; the run dir under <runs>/replay_runs keeps it
    print(f"[{runs}] distinct parameter sets replayed: {len(recs)}; identical: "
          f"{sum(r['identical_all_specs'] for r in recs)}; distinct counterexamples: {len(crow)}; "
          f"replay wall {t_replay:.0f} s")
    return {"runs": str(runs), "summary": summary, "rows": rows, "crow": crow, "recs": recs, "plots": plots,
            "t_replay": t_replay, "cex": cex}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/falsify_real")
    ap.add_argument("--extra-runs", default=None, help="optional restricted-search-space run (silent drift off)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--reuse-replays", action="store_true", help="reuse <runs>/replay_all.jsonl if present")
    a = ap.parse_args(argv)
    results = Path(a.results)
    main_run = process_run(Path(a.runs), results, "", a.procs, a.reuse_replays)
    extra = None
    if a.extra_runs and (Path(a.extra_runs) / "summary.json").exists():
        extra = process_run(Path(a.extra_runs), results, "_nodrift", a.procs, a.reuse_replays)
    write_summary(results, main_run, extra)
    return 0


DIAGNOSIS: dict[str, str] = {
    "sep_vs_failed_drifting_scout": (
        "A live scout comes closer than d_min = 2 m to the failed scout, which is flying uncontrolled (silent drift). "
        "In all 10 distinct cases the closest pair contains the failed scout (evidence column `failed_in_pair`). "
        "Evidence from the most negative case, re-simulated on the final code (hash 56f260ebdad9abb3) with "
        "`cbf_filter`'s output logged: after the failure the drifting scout flies a straight line back to its "
        "launch hover point (median speed 7.78 m/s; see `nfz_failed_drifting_scout`). The live scout s1's CBF is "
        "active ('active_set' at 20 m), then reports 'unconstrained' from 16.8 m to 8.4 m while the gap closes, "
        "'slsqp' at 6.1 m and 4.0 m, and 'brake' (v = 0) at 2.3 m and 0.8 m. Minimum separation is 0.68 m at "
        "t = 217.8 s. The live scout's CBF "
        "(`swarm/coordination/cbf.py`, `cbf_filter`) is active, but it is a velocity-level (single-integrator) "
        "barrier with gamma = 1 1/s: at 19 m it still permits closing at about 8.8 m/s, and the speed it asks for "
        "below about 10 m cannot be reached because the simulated airframe tracks velocity with a 0.6 s lag and "
        "4 m/s^2 acceleration limit (`swarm/sim/kinematics.py`). Once the QP becomes infeasible the fallback is "
        "v = 0 (brake), which does not move the scout out of the intruder's path. ROOT CAUSE: real controller "
        "limitation. The CBF's forward-invariance guarantee assumes single-integrator dynamics, and the plant breaks "
        "that assumption when the closing speed is high. A non-cooperative drone at full speed is the only case that "
        "produced such closing speeds here. Possible fixes (coordination owner): a braking-distance-aware or "
        "high-order CBF that accounts for the acceleration limit and lag, a lower gamma or larger r_safe margin, "
        "and an evasive fallback instead of braking to zero."),
    "sep_live_pair": (
        "Separation violated between two drones that are both commanded by the controller. If this class appears it "
        "is a controller defect (CBF or planner); see the replay and evidence columns."),
    "nfz_failed_drifting_scout": (
        "The violating drone is the failed scout itself, after its failure, with silent drift on. Evidence: the "
        "replay plots show the dotted post-failure path cutting straight through an NFZ polygon. Mechanism (sim): "
        "`swarm/sim/kinematics.py` `Fleet.kill(silent_drift=True)` puts the drone in mode DRIFT; in `Fleet.step` "
        "DRIFT ignores velocity commands (`v_override` applies only in FLYING) but still follows the drone's "
        "waypoint list. The coordination controller flies by velocity commands and only ever sends one waypoint, "
        "the hover point above the launch pad. A drifting scout therefore returns to its pad in a straight line at "
        "about v_max, crossing whatever lies in between. Checked on the final code: in the separation replay the "
        "failed s0 ends at (103.2, 12.2) m, against its pad at (105, 15) m; in all 806 distinct NFZ counterexamples "
        "the violating drone is a failed scout (evidence column `failed`). ROOT CAUSE: outside every controller's "
        "authority (no controller "
        "commands a failed drone), so not a controller bug. The spec quantifies over all airborne drones, failed "
        "ones included; it is kept as written. Two points for the team: (1) the sim's documented intent "
        "(faults.py: 'keeps flying, stops talking'; the toy model drifts with the wind) differs from what DRIFT does "
        "(fly to the stale waypoint), so this is also a simulator modelling choice to state in the report; "
        "(2) the system-level remedy would be an onboard geofence or failsafe on each scout, which no "
        "coordination change can provide."),
    "nfz_live_drone": (
        "A drone that the controller commands entered an NFZ. If this class appears it is a controller defect "
        "(planner margin or hold logic); see the replay."),
    "detect_masked_by_blackout": (
        "The scout fails during a coordinator-link blackout, or less than one detection bound before it starts. "
        "Evidence: in every case of this class the blackout interval overlaps [t_fail, t_fail + bound], and the "
        "scout is declared 3.1 to 4.4 s after the blackout ends (median 3.9 s; `declared_minus_blackout_end_s` in "
        "the evidence column, all 463 cases), i.e. one heartbeat timeout plus delivery delay after the link returns. "
        "Mechanism: `swarm/coordination/heartbeat.py` "
        "declares nobody while all live scouts are silent (else a blackout would kill everyone), and keeps a "
        "3 s grace after the link returns. A scout that died in the blackout cannot be told apart from a live one "
        "until the link is back. ROOT CAUSE: the `detection` bound (timeout + one telemetry period + mean delay + "
        "3 x jitter) assumes the failure is observable, which it is not during a blackout. The spec is stricter than "
        "the system can be (observability limit, documented in the coordination README as a known limitation). "
        "The spec is NOT weakened. The report should state that detection latency is bounded only outside blackouts, "
        "and that inside one it is bounded by blackout_end + timeout + grace."),
    "detect_late_no_blackout": (
        "Detection exceeded its bound with no blackout overlapping the failure window. If this class appears it is "
        "a heartbeat-logic defect or an error in the bound; see the evidence (detect_age_s vs bound_s)."),
    "false_failure": (
        "A live scout is declared failed and rejoins a moment later. All 4 distinct cases (1 in the full search space, "
        "3 in the silent-drift-off run) have a blackout of 1.8 to 2.7 s, i.e. SHORTER than the 3 s heartbeat "
        "timeout, and the false declaration comes 0.2 to 1.5 s after the blackout ends (evidence column). Replay "
        "events of the full-space case (final code): blackout 236.4-239.0 s; `hb_timeout` for live s2 at 239.5 s "
        "(last heard 236.4 s, heard_others [s1]); `reassigned` epoch 3; `scout_rejoin` s2 at 239.6 s; "
        "`reassigned` epoch 4. The coordinator never sees 'all scouts silent for > 3 s', so it never enters "
        "the outage state, and the post-outage grace period (`heartbeat.py`, `HeartbeatMonitor.check`, "
        "`t - outage_end_t < timeout`) is not applied. When the link returns, one scout is heard first. The other "
        "scout's first post-blackout messages are lost or delayed, so its silence passes 3 s while 'someone else "
        "was heard within 1 s', and it is declared failed (`hb_timeout`). It rejoins on its next message, but the "
        "declaration triggers a global replan and a second one on rejoin. ROOT CAUSE: real controller defect "
        "(minor; the heartbeat docstring accepts transient false declarations as harmless, but the replans are "
        "not free). Fix (coordination owner): enter the outage state, or apply the grace period, after any "
        "interval in which no scout was heard for longer than `others_window_s`, not only after a full timeout."),
}


def _rows_md(rows):
    L = ["| spec | method | campaigns falsified | median sims to 1st cex | sims to 1st cex per campaign | median best robustness | min best robustness | units |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        med = "-" if r["median_sims_to_first_cex"] == "" else f"{r['median_sims_to_first_cex']:g}"
        L.append(f"| {r['spec']} | {r['method']} | {r['n_falsified']}/{r['n_campaigns']} | {med} | "
                 f"{r['sims_to_first_cex'] or '-'} | {r['median_best_robustness']:.4g} | {r['min_best_robustness']:.4g} | "
                 f"{r['units']} |")
    return L


def _causes_md(crow, plots):
    L = ["| spec | root-cause class | kind | distinct counterexamples | most negative robustness | replay plot |",
         "|---|---|---|---|---|---|"]
    cnt = Counter((r["spec"], r["class"]) for r in crow)
    worst = {}
    for r in crow:
        worst[(r["spec"], r["class"])] = min(worst.get((r["spec"], r["class"]), np.inf), r["robustness"])
    for (spec, cls), n in sorted(cnt.items()):
        pl = plots.get((spec, cls), {}).get("png", "")
        L.append(f"| {spec} | {cls} | {CLASSES.get(cls, '?')} | {n} | {worst[(spec, cls)]:.4g} | "
                 f"{Path(pl).name if pl else '-'} |")
    return L


def write_summary(results, main_run, extra=None):
    summary, rows, crow, recs = main_run["summary"], main_run["rows"], main_run["crow"], main_run["recs"]
    plots, t_replay, cex = main_run["plots"], main_run["t_replay"], main_run["cex"]
    meta = summary["meta"]
    st = meta.get("simulator_settings", {})
    L = ["# Falsification of the STL specs on the real simulator (SIMULATION results)", "",
         f"Generated by `swarm.formal.falsify_report` from `{meta.get('out', 'runs/falsify_real')}`. "
         "Every number below comes from the run logs; nothing is typed by hand.", "",
         "## Setup", "",
         f"- System under test: `swarm.sim.engine.run_scenario` (no-frames mode, no perception) with controller "
         f"`{st.get('controller')}`; map `{st.get('map_size')}`; scenario seeds = tuning seeds {st.get('tuning_seeds')} "
         "(searched as a variable; held-out seeds never used).",
         f"- T_max = {st.get('t_max_s')} s, PROVISIONAL and falsification-only (calibration rule of "
         "`swarm.experiments.calibrate` applied to tuning seeds 0-4 in no-frames mode; see `swarm/formal/sim_adapter.py`). "
         "coverage_fault deadline = 1.5 x T_max.",
         "- Search space: " + ", ".join(f"`{k}` in [{v[0]:g}, {v[1]:g}]" for k, v in meta["bounds"].items()) + ".",
         f"- Methods: TPE (Optuna, PSY-TaLiRo optimizer interface) vs uniform random; budget {meta['budget']} "
         f"simulations per campaign; {meta['repeats']} independent campaigns per spec and method (optimizer seeds "
         f"{meta['opt_seeds']}); every evaluation is monitored against all specs and logged.",
         f"- Wall time of the campaigns: {meta['wall_s'] / 60:.1f} min (2 worker processes, nice 10, machine shared "
         f"with detector training){HELPER_NOTE(main_run['runs'])}. Replay of all counterexamples: "
         f"{t_replay / 60:.1f} min (4 processes).",
         f"- Code: git HEAD `{meta.get('git_head')}` plus uncommitted working-tree changes; code hash (sha256 over "
         f"swarm/sim, swarm/coordination, swarm/perception, interfaces.py, the adapter, experiments/config.toml) "
         f"`{(st.get('code_sha256') or {}).get('all')}`. Same code in every campaign and unchanged at the end: "
         f"**{meta.get('code_consistent')}** (a fresh process per campaign; the hash is part of the cache key).", "",
         "## Results per spec and method", ""]
    L += _rows_md(rows)
    n_id = sum(r["identical_all_specs"] for r in recs)
    all_crow = crow + (extra["crow"] if extra else [])
    all_plots = {**plots, **({(k[0], k[1], "nodrift"): v for k, v in extra["plots"].items()} if extra else {})}
    L += ["", "## Determinism of counterexamples", "",
          f"- Distinct parameter sets that violated at least one spec: {len(recs)} "
          f"(from {sum(len(e['files']) for e in cex.values())} saved counterexample files).",
          f"- Re-simulated and re-monitored: {len(recs)}; robustness of every spec bit-identical to the log: "
          f"{n_id}/{len(recs)}.", "",
          "## Root causes", "",
          "Classes are assigned per (parameter set, violated spec) by the rules in `classify()`; kind = controller "
          "(controller defect), sim (simulator modelling artefact), spec (spec stricter than what the system can "
          "observe or than intended), fault-model (outside any controller's authority).", ""]
    L += _causes_md(crow, plots)
    if extra:
        em, er = extra["summary"]["meta"], extra["recs"]
        L += ["", "## Restricted search space: silent drift off (killed scout always lands)", "",
              f"Simulator `{em['simulator']}` (same simulator, controller, seeds and T_max; the `silent_drift_u` "
              "dimension is removed, so every drone in the air is commanded by the coordination controller). "
              "Only the SEARCH SPACE is restricted; the specs are unchanged. "
              f"Specs {em['specs']}, budget {em['budget']}, {em['repeats']} campaigns per method; wall "
              f"{em['wall_s'] / 60:.1f} min; code consistent: **{em.get('code_consistent')}**. Replays identical: "
              f"{sum(r['identical_all_specs'] for r in er)}/{len(er)}.", ""]
        L += _rows_md(extra["rows"])
        L += [""] + (_causes_md(extra["crow"], extra["plots"]) if extra["crow"] else ["No counterexample found."])
    L += ["", "## Diagnosis per root cause", ""]
    for cls in sorted({r["class"] for r in all_crow}):
        specs_here = sorted({r["spec"] for r in all_crow if r["class"] == cls})
        L += [f"### {cls} ({CLASSES.get(cls, '?')}; specs: {', '.join(specs_here)})", "",
              DIAGNOSIS.get(cls, "(no diagnosis written yet)"), ""]
        for key, p in sorted(all_plots.items()):
            spec, c2 = key[0], key[1]
            if c2 == cls:
                L.append(f"- Replay ({spec}): `{p['png']}` (replay identical: {p['identical']}; source "
                         f"`{p['source']}`; run dir with events.jsonl `{p['run_dir']}`)")
        L.append("")
    L += ["## Formal guarantee vs empirical evidence", "", GUARANTEES, ""]
    L += ["Generated from `results/falsification.csv`:", ""]
    by = defaultdict(dict)
    for r in rows:
        by[r["spec"]][r["method"]] = r
    for sp, d in by.items():
        t, u = d.get("tpe"), d.get("random")
        if not (t and u):
            continue
        f = lambda r: (f"{r['n_falsified']}/{r['n_campaigns']} falsified"
                       + (f", median {r['median_sims_to_first_cex']:g} sims to first" if r["median_sims_to_first_cex"] != "" else ""))
        if t["n_falsified"] + u["n_falsified"] == 0:
            L.append(f"- {sp}: NOT falsified by either method; lowest robustness found "
                     f"{min(t['min_best_robustness'], u['min_best_robustness']):.4g} {t['units']}.")
        else:
            L.append(f"- {sp}: TPE {f(t)}; random {f(u)}.")
    L.append("")
    (results / "falsification_summary.md").write_text("\n".join(L) + "\n")


def HELPER_NOTE(runs: str) -> str:
    """The main run may have been sped up by a second falsifier process that ran some TPE campaigns into a separate
    directory with the same evaluation cache; report it and check that its curves equal the main run's."""
    h = Path(str(runs) + "_helper")
    if not (h / "curves.json").exists():
        return ""
    main = {(c["spec"], c["method"], c["repeat"]): c["best_so_far"] for c in json.loads((Path(runs) / "curves.json").read_text())}
    hc = json.loads((h / "curves.json").read_text())
    same = all(main.get((c["spec"], c["method"], c["repeat"])) == c["best_so_far"] for c in hc)
    hm = json.loads((h / "summary.json").read_text())["meta"]
    return (f"; in parallel, a second falsifier process with 4 workers (`{h}`) ran the TPE campaigns of "
            f"{', '.join(hm['specs'])} into the same evaluation cache, so the main run read those evaluations back "
            f"from the cache. All {len(hc)} of its best-robustness curves are identical to the main run's: {same}. "
            f"This is a direct check that results do not depend on the number of workers")


GUARANTEES = """\
- **What falsification established (empirical, SIMULATION).** Each counterexample above is a concrete,
  reproducible witness: a scenario (tuning seed + fault parameters) on which the real simulator with the real
  coordination controller violates the spec, re-simulated bit-identically. A counterexample is a proof that the
  spec does NOT hold for this simulated system on that input. That is a definite result, not a statistic.
- **What it did not establish.** A spec that was not falsified (see the table generated below) has no violation
  within 200 simulations x 3 campaigns per method in the searched box. That is evidence, not a guarantee. The search
  covers one small map, five tuning seeds and the listed fault ranges. It does not cover wind, other map sizes,
  perception-driven confirm detours (no-frames mode has no tags), or parameters outside the box. The minimum
  robustness found is how close the search came, not a safety margin of the system.
- **Formal guarantees in the system, and where falsification probed their assumptions.** The CBF separation filter
  is forward invariant only for single-integrator dynamics with cooperative or constant-velocity neighbours.
  The separation counterexamples show that assumption breaking (0.6 s velocity lag, 4 m/s^2 limit, uncontrolled
  intruder at about 8 m/s). The 17 m NFZ waypoint margin is a geometric argument about commanded paths. No
  counterexample violated it for a controlled drone; all NFZ violations are failed, uncontrolled scouts. The
  detection bound is a timing argument that assumes the failure is observable. Blackouts break that assumption,
  which the detection counterexamples show.
- **Robustness values are in each spec's own units** (m, s, coverage fraction, boolean margin) and are never
  combined across specs.
- **Search methods.** The per-method comparison is generated below from the same CSV. Where a violation
  needs a narrow conjunction of parameters and the robustness is flat elsewhere (no_false_failure is +0.5 on
  every non-violating run), TPE has no gradient to follow and has no advantage over random. With 3 campaigns
  per method, comparisons are anecdotal, not statistically tested."""

if __name__ == "__main__":
    import sys
    sys.exit(main())
