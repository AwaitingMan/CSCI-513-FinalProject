"""Replay a saved counterexample: re-simulate with the logged params and seed, re-monitor, compare robustness.

    .venv/bin/python -m swarm.formal.replay runs/falsify_toy/separation/tpe_r0/cex/separation_i0042.json [--plot]
    .venv/bin/python -m swarm.formal.replay <cex.json> --plot --keep-run <dir>   # also keep events.jsonl, meta.json

Writes <cex>.replay.json (and <cex>.replay.png with --plot). Exit code 0 only if the replayed robustness of the
counterexample's spec is bit-identical to the logged one and still <= 0. If the counterexample logged simulator
settings (controller, T_max, code hash) and the current ones differ, the replay says so (`settings_match`).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

from swarm.formal import trace_io
from swarm.formal.falsify import load_simulator, monitor_params_for, sim_settings
from swarm.formal.monitor import monitor_trace
from swarm.interfaces import DRONE_IDS, SCOUT_IDS, SEP_PAIRS


def _simulate(sim, params, seed, keep_dir):
    if keep_dir and "keep_dir" in inspect.signature(sim.simulate).parameters:
        return sim.simulate(params, seed, keep_dir=keep_dir)
    return sim.simulate(params, seed)


def replay(cex_path: str | Path, plot: bool = False, keep_run: str | Path | None = None) -> dict:
    cex_path = Path(cex_path)
    cex = json.loads(cex_path.read_text())
    sim = load_simulator(cex["simulator"])
    trace = _simulate(sim, cex["params"], cex["sim_seed"], keep_run)
    res = monitor_trace(trace, monitor_params_for(sim, cex["params"], cex["sim_seed"]))
    r = res["specs"][cex["spec"]]["robustness"]
    now = sim_settings(sim)
    out = {"cex": str(cex_path), "spec": cex["spec"], "logged_robustness": cex["robustness"],
           "replayed_robustness": r, "identical": r == cex["robustness"], "still_violated": r <= 0,
           "all_replayed_robustness": {k: v["robustness"] for k, v in res["specs"].items()},
           "simulator": cex["simulator"], "sim_seed": cex["sim_seed"], "params": cex["params"],
           "settings_match": (cex.get("simulator_settings") == now) if "simulator_settings" in cex else None,
           "simulator_settings": now}
    events = []
    if keep_run and hasattr(sim, "run_dir_name"):
        run_dir = Path(keep_run) / sim.run_dir_name(cex["params"], cex["sim_seed"])
        out["run_dir"] = str(run_dir)
        ev = run_dir / "events.jsonl"
        if ev.exists():
            events = [json.loads(line) for line in ev.read_text().splitlines() if line.strip()]
    tp = cex_path.with_suffix(".replay.trace.csv")
    trace_io.write_trace(trace, tp)
    out["trace"] = str(tp)
    if plot:
        nfz = []
        try:
            from swarm.sim.scenario import generate_public
            nfz = [z.vertices for z in generate_public(sim.config(cex["params"], cex["sim_seed"])).nfz]
        except Exception:       # toy simulator configs are not project scenarios
            nfz = []
        out["plot"] = str(plot_replay(trace, cex, cex_path.with_suffix(".replay.png"), events, nfz))
    cex_path.with_suffix(".replay.json").write_text(json.dumps(out, indent=1))
    return out


_EV_STYLE = {"scout_fail": ("k", "-"), "hb_timeout": ("#d1242f", ":"), "scout_declared_failed": ("#d1242f", "--"),
             "reassigned": ("#1f6feb", "--"), "blackout_start": ("#8250df", "-."), "blackout_end": ("#8250df", "-."),
             "scout_rejoin": ("#1a7f37", "--"), "mission_complete": ("#1a7f37", "-")}


def _mark_events(ax, events):
    seen = set()
    for e in events:
        st = _EV_STYLE.get(e["type"])
        if st is None:
            continue
        who = e.get("details", {}).get("scout") or e.get("actor", "")
        lab = e["type"] if e["type"] not in seen else None
        seen.add(e["type"])
        ax.axvline(e["t"], color=st[0], ls=st[1], lw=0.8, alpha=0.8, label=lab)
        ax.text(e["t"], ax.get_ylim()[1], f" {e['type'].replace('scout_', '')} {who}", rotation=90, fontsize=6,
                va="top", ha="right", color=st[0])


def plot_replay(trace: dict, cex: dict, path: Path, events: list | None = None, nfz: list | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = trace["t"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    for d in DRONE_IDS:
        air = trace[f"alive_{d}"] >= 0.5
        line, = a1.plot(np.where(air, trace[f"x_{d}"], np.nan), np.where(air, trace[f"y_{d}"], np.nan), label=d, lw=1.0)
        a1.plot(trace[f"x_{d}"][0], trace[f"y_{d}"][0], "o", ms=4, color=line.get_color())
        if d in SCOUT_IDS and trace[f"truly_failed_{d}"].max() >= 0.5:
            k = int(np.argmax(trace[f"truly_failed_{d}"] >= 0.5))
            dead = np.arange(len(t)) >= k
            a1.plot(np.where(dead, trace[f"x_{d}"], np.nan), np.where(dead, trace[f"y_{d}"], np.nan), ":",
                    color=line.get_color(), lw=1.0, label=f"{d} after failure")
            a1.plot(trace[f"x_{d}"][k], trace[f"y_{d}"][k], "x", ms=8, color=line.get_color())
    for k, z in enumerate(nfz or []):
        v = np.asarray(z, float)
        a1.fill(v[:, 0], v[:, 1], color="#d1242f", alpha=0.25, label="NFZ" if k == 0 else None)
    a1.set_aspect("equal")
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    a1.legend(fontsize=7)
    a1.set_title("true drone paths (x = failure)")
    sid = cex["spec"]
    mp = cex.get("monitor_params", {})
    if sid == "separation":
        for p in SEP_PAIRS:
            a2.plot(t, np.where(trace[f"sep_{p}"] >= 999, np.nan, trace[f"sep_{p}"]), lw=1, label=p)
        a2.axhline(mp.get("d_min_m", 2.0), color="k", ls="--", lw=0.8, label="d_min")
        a2.set_ylim(0, 30)
        a2.set_ylabel("separation [m]")
    elif sid == "nfz":
        for d in DRONE_IDS:
            a2.plot(t, trace[f"nfz_sd_{d}"], lw=1, label=d)
        a2.axhline(0, color="k", ls="--", lw=0.8)
        a2.set_ylim(-10, 40)
        a2.set_ylabel("signed distance to NFZ [m]")
    elif sid.startswith("coverage"):
        a2.plot(t, trace["cov"], lw=1.2, label="coverage (true footprints)")
        a2.axhline(0.95, color="k", ls="--", lw=0.8, label="0.95 goal")
        tmax = mp.get("t_max_s")
        if tmax:
            dl = (1.5 if sid == "coverage_fault" else 1.0) * tmax
            a2.axvline(dl, color="k", lw=0.8, label=f"deadline {dl:g} s")
        a2.plot(t, trace["blackout"], lw=0.8, label="blackout")
        a2.set_ylabel("coverage fraction / flag")
    elif sid == "detection":
        for i, s in enumerate(SCOUT_IDS):
            a2.plot(t, trace[f"truly_failed_{s}"] + 0.04 * i, lw=1.2, label=f"truly_failed_{s}")
            a2.plot(t, trace[f"declared_failed_{s}"] + 0.04 * i, "--", lw=1.2, label=f"declared_failed_{s}")
        a2.plot(t, trace["blackout"] * 0.5, lw=0.8, color="#8250df", label="blackout (x0.5)")
        a2.set_ylabel("flag")
    elif sid == "comms_recovery":
        a2.plot(t, trace["link_age_max"], lw=1, label="link_age_max [s]")
        a2.plot(t, trace["blackout"] * 5, lw=0.8, label="blackout (x5)")
        a2.axhline(2.0, color="k", ls="--", lw=0.8, label="2 s freshness")
        a2.set_ylim(0, 12)
        a2.set_ylabel("s")
    else:
        for c in ("orphan_age", "orphans", "fault_det", "blackout"):
            a2.plot(t, trace[c], lw=1, label=c)
        for s in SCOUT_IDS:
            if trace[f"truly_failed_{s}"].max() >= 0.5 or trace[f"declared_failed_{s}"].max() >= 0.5:
                a2.plot(t, trace[f"truly_failed_{s}"], lw=1, label=f"truly_failed_{s}")
                a2.plot(t, trace[f"declared_failed_{s}"], "--", lw=1, label=f"declared_failed_{s}")
        a2.set_ylabel("signal")
    blk = trace["blackout"] >= 0.5
    if blk.any():
        a2.fill_between(t, 0, 1, where=blk, transform=a2.get_xaxis_transform(), color="#8250df", alpha=0.08,
                        label="blackout")
    if events:
        _mark_events(a2, events)
    a2.set_xlabel("t [s]")
    a2.legend(fontsize=6, loc="best")
    a2.set_title(f"{sid}: robustness {cex['robustness']:.4g} {cex['units']}")
    p = cex["params"]
    ptxt = ", ".join(f"{k}={v:.3g}" for k, v in p.items())
    fig.suptitle(f"SIMULATION counterexample replay ({cex['simulator']}, seed arg {cex['sim_seed']}, {cex['method']})\n"
                 f"{ptxt}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cex", nargs="+", help="counterexample JSON file(s)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--keep-run", default=None, help="keep the simulator run directory (events.jsonl) here")
    a = ap.parse_args(argv)
    ok = True
    for c in a.cex:
        r = replay(c, plot=a.plot, keep_run=a.keep_run)
        ok &= r["identical"] and r["still_violated"]
        print(f"{c}: spec {r['spec']} logged {r['logged_robustness']!r} replayed {r['replayed_robustness']!r} "
              f"identical={r['identical']} still_violated={r['still_violated']} settings_match={r['settings_match']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
