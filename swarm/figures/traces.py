"""Figures from one logged simulator run: STL robustness over time (3) and the fault timeline (4).

Inputs: <run>/trace.csv, <run>/robustness_signals.csv (written by `make monitor`), <run>/events.jsonl,
<run>/meta.json. Each figure first writes the small CSV it plots, then plots only from that CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from swarm.figures.common import (CSV_DIR, C, SLIDE, Skip, data_sidecar, fnum, footer, jload, read_csv, rel, save, style,
                                  write_csv)
from swarm.formal import trace_io
from swarm.formal.specs import NOT_AIRBORNE_SEP, REASSIGN_BOUND_S
from swarm.interfaces import DRONE_IDS, SEP_PAIRS

GEN = "swarm.figures.traces"
DEFAULT_RUN = Path("runs/verify_coord_high")


def _run_label(meta: dict) -> str:
    cfg = meta.get("config", {})
    return (f"{cfg.get('map_size', '?')} map, seed {cfg.get('seed', '?')}, fault level "
            f"{cfg.get('faults', {}).get('level', '?')}")


# ---------------------------------------------------------------- figure 3: STL robustness over time

def stl_csv(run: Path, csv_path: Path, block_s: float = 1.0) -> Path:
    tp, rp, mp = run / "trace.csv", run / "robustness_signals.csv", run / "meta.json"
    for p in (tp, rp, mp):
        if not p.exists():
            raise Skip(f"STL robustness figure: {p} missing (run `make monitor TRACE={tp}` first)")
    meta = jload(mp)
    tr = trace_io.read_trace(tp)
    rs = read_csv(rp)
    t = tr["t"]
    if len(rs) != len(t):
        raise Skip(f"STL robustness figure: {rp} has {len(rs)} rows, trace has {len(t)} (stale monitor output)")
    S = np.stack([tr[f"sep_{p}"] for p in SEP_PAIRS])
    S = np.where(S >= NOT_AIRBORNE_SEP - 1e-6, np.nan, S)          # not airborne -> not a separation
    N = np.stack([tr[f"nfz_sd_{d}"] for d in DRONE_IDS])
    rho_sep = np.array([float(r["rho_separation"]) for r in rs])
    rho_nfz = np.array([float(r["rho_nfz"]) for r in rs])
    d_min = float(meta.get("D_MIN") or meta["config"]["d_min_m"])
    k = max(1, int(round(block_s / trace_io.TRACE_DT_S)))
    rows = [("meta", None, None, None, None, None, d_min, f"{rel(run)}: {_run_label(meta)}")]
    with np.errstate(all="ignore"):
        for i in range(0, len(t), k):
            sl = slice(i, i + k)
            blk = S[:, sl]
            ms = float(np.nanmin(blk)) if np.isfinite(blk).any() else None
            rows.append(("block_min", round(float(t[i]), 3), ms, float(np.min(rho_sep[sl])),
                         float(np.min(N[:, sl])), float(np.min(rho_nfz[sl])), d_min, ""))
    return write_csv(csv_path, ["kind", "t_s", "min_sep_m", "rho_sep_m", "min_nfz_sd_m", "rho_nfz_m", "d_min_m",
                                "note"], rows)


def stl_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    meta = next(r for r in rows if r["kind"] == "meta")
    d = [r for r in rows if r["kind"] == "block_min"]
    t = np.array([float(r["t_s"]) for r in d])
    sep = np.array([fnum(r["min_sep_m"]) if fnum(r["min_sep_m"]) is not None else np.nan for r in d])
    rsep = np.array([float(r["rho_sep_m"]) for r in d])
    nfz = np.array([float(r["min_nfz_sd_m"]) for r in d])
    rnfz = np.array([float(r["rho_nfz_m"]) for r in d])
    d_min = float(meta["d_min_m"])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=SLIDE, sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.135, hspace=0.42)
    fig.suptitle("STL robustness on a simulated mission: how far from violating each spec", y=0.975)

    # separation
    a1.set_yscale("symlog", linthresh=10, linscale=0.8)
    a1.axhspan(-1e3, d_min, color=C["red"], alpha=0.10, lw=0)
    a1.plot(t, sep, color=C["blue"], lw=1.6, label="closest pair now")
    a1.plot(t, d_min + rsep, color=C["black"], lw=2.6, label=r"closest pair from $t$ on $= d_{min} + \rho(t)$")
    a1.axhline(d_min, color=C["red"], ls="--", lw=2.2)
    a1.text(t[0] + 0.62 * (t[-1] - t[0]), d_min * 1.25, f"d_min = {d_min:g} m", color=C["red"], ha="left",
            va="bottom", fontsize=15, weight="bold")
    blk = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    i = int(np.nanargmin(sep))
    a1.annotate(f"closest approach {sep[i]:.1f} m at t = {t[i]:.0f}-{t[i] + blk:.0f} s\nρ_sep = {rsep[0]:+.2f} m  (> 0: satisfied)",
                xy=(t[i], sep[i]), xytext=(0.03, 0.70), textcoords="axes fraction", fontsize=15,
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"), va="bottom",
                bbox=dict(fc="white", ec="#BBBBBB", pad=4))
    a1.set_ylim(0, max(1000.0, np.nanmax(sep)) * 8)
    a1.set_ylabel("separation [m]\n(log above 10 m)")
    a1.set_title("Separation:  always (every pair ≥ d_min)", loc="left")
    a1.legend(loc="upper right", ncol=2, framealpha=0.9)

    # no-fly zones
    a2.axhspan(-1e3, 0, color=C["red"], alpha=0.10, lw=0)
    a2.plot(t, nfz, color=C["green"], lw=1.6, label="nearest drone to an NFZ now")
    a2.plot(t, rnfz, color=C["black"], lw=2.6, label=r"worst from $t$ on $= \rho(t)$")
    a2.axhline(0, color=C["red"], ls="--", lw=2.2)
    a2.text(t[0] + 0.62 * (t[-1] - t[0]), 1.5, "NFZ boundary", color=C["red"], ha="left", va="bottom", fontsize=15,
            weight="bold")
    j = int(np.argmin(nfz))
    a2.annotate(f"closest to an NFZ {nfz[j]:.1f} m at t = {t[j]:.0f}-{t[j] + blk:.0f} s\nρ_nfz = {rnfz[0]:+.2f} m  (> 0: satisfied)",
                xy=(t[j], nfz[j]), xytext=(0.30, 0.50), textcoords="axes fraction", fontsize=15,
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"), va="bottom",
                bbox=dict(fc="white", ec="#BBBBBB", pad=4))
    top = float(np.percentile(nfz, 95)) * 1.3
    a2.set_ylim(min(-8.0, float(nfz.min()) - 3), max(top, float(rnfz[0]) * 2.5) * 1.35)
    a2.set_ylabel("signed distance\nto NFZ [m]")
    a2.set_xlabel("mission time [s]")
    a2.set_title("No-fly zones:  always (every drone outside every NFZ)", loc="left")
    a2.legend(loc="upper right", ncol=2, framealpha=0.9)
    footer(fig, f"SIMULATION. {meta['note']}. Per-second minima of the 10 Hz trace; ρ(t) from the RTAMT "
                "monitor. Shaded = violation.")
    return save(fig, png)


def stl_robustness(out_dir: Path, run: Path = DEFAULT_RUN) -> list[Path]:
    run = Path(run)
    csv_path = stl_csv(run, out_dir / CSV_DIR / "03_stl_robustness.csv")
    png = stl_plot(csv_path, out_dir / "03_stl_robustness.png")
    data_sidecar(png, csv_path, GEN, [run / "trace.csv", run / "robustness_signals.csv", run / "meta.json"])
    return [png]


# ---------------------------------------------------------------- figure 4: fault timeline

CHAIN = (("scout_fail", "scout killed"), ("hb_timeout", "heartbeat timeout"),
         ("scout_declared_failed", "declared failed"), ("reassigned", "work reassigned"))


def fault_csv(run: Path, csv_path: Path) -> Path:
    tp, ep, mp = run / "trace.csv", run / "events.jsonl", run / "meta.json"
    for p in (tp, ep, mp):
        if not p.exists():
            raise Skip(f"fault timeline figure: {p} missing")
    meta = jload(mp)
    ev = [json.loads(line) for line in ep.open() if line.strip()]
    if not any(e["type"] == "scout_fail" for e in ev):
        raise Skip(f"fault timeline figure: {ep} has no scout_fail event (pick a run with a scout kill)")
    tr = trace_io.read_trace(tp)
    rows = [("meta", None, None, f"{rel(run)}: {_run_label(meta)}"),
            ("param", None, float(meta["config"]["comms"]["heartbeat_timeout_s"]), "heartbeat_timeout_s"),
            ("param", None, REASSIGN_BOUND_S, "reassign_bound_s")]
    keep = {"scout_fail", "hb_timeout", "scout_declared_failed", "reassigned", "blackout_start", "blackout_end",
            "mission_complete"}
    for e in ev:
        if e["type"] not in keep:
            continue
        det = e.get("details", {})
        who = det.get("scout") or (e["actor"] if e["type"] == "scout_fail" else "")
        if e["type"] == "reassigned":
            who = "+".join(det.get("scouts", []))
        rows.append(("event", float(e["t"]), None, f"{e['type']}:{who}"))
    t, cov = tr["t"], tr["cov"]
    step = max(1, int(round(1.0 / trace_io.TRACE_DT_S)))
    idx = list(range(0, len(t), step)) + ([len(t) - 1] if (len(t) - 1) % step else [])
    rows += [("coverage", round(float(t[i]), 3), float(cov[i]), "") for i in idx]
    return write_csv(csv_path, ["kind", "t_s", "value", "label"], rows)


def fault_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    meta = next(r for r in rows if r["kind"] == "meta")["label"]
    par = {r["label"]: float(r["value"]) for r in rows if r["kind"] == "param"}
    ev = [(float(r["t_s"]), *r["label"].split(":", 1)) for r in rows if r["kind"] == "event"]
    cov = np.array([(float(r["t_s"]), float(r["value"])) for r in rows if r["kind"] == "coverage"])
    t_fail, killed = next((t, w) for t, k, w in ev if k == "scout_fail")
    chain = []
    for kind, name in CHAIN:
        hit = next(((t, w) for t, k, w in ev if k == kind and t >= t_fail), None)
        if hit:
            chain.append((name, hit[0], hit[1]))

    fig = plt.figure(figsize=SLIDE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], left=0.15, right=0.975, top=0.86, bottom=0.13,
                          hspace=0.55)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # zoomed event chain
    t_last = chain[-1][1]
    t_to = next((t for n, t, _ in chain if n == "heartbeat timeout"), t_last)
    fig.suptitle(f"Scout failure: detected {t_to - t_fail:.1f} s after the kill, work reassigned "
                 f"{t_last - t_to:.1f} s later", y=0.975)
    lo, hi = t_fail - 3.0, max(t_last, t_to + par.get("reassign_bound_s", 10.0)) + 1.5
    ys = np.arange(len(chain))[::-1]
    if "reassign_bound_s" in par:
        a1.axvspan(t_to, t_to + par["reassign_bound_s"], color=C["green"], alpha=0.12, lw=0)
        a1.text(t_to + par["reassign_bound_s"] - 0.15, ys[-1] - 0.55,
                f"spec: reassign within {par['reassign_bound_s']:g} s of the timeout", ha="right", va="center",
                fontsize=14, color="#00694D")
    for (name, t, who), y in zip(chain, ys):
        a1.plot([t], [y], "o", ms=14, color=C["red"] if name == "scout killed" else C["blue"], zorder=3)
        lab = {"scout killed": f"  {who} killed", "work reassigned": f"  work reassigned to {who.replace('+', ', ')}",
               "declared failed": f"  {who} declared failed", "heartbeat timeout": f"  heartbeat timeout ({who})"}[name]
        a1.text(t + 0.25, y, f"{lab}   t = {t:.1f} s", va="center", fontsize=15)
    for (n0, t0, _), (n1, t1, _), y0, y1 in zip(chain[:-1], chain[1:], ys[:-1], ys[1:]):
        a1.annotate("", xy=(t1, y1 + 0.12), xytext=(t0, y0 - 0.12),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#444444", mutation_scale=18))
        if t1 - t0 > 0.5:
            a1.text((t0 + t1) / 2 - 0.1, (y0 + y1) / 2 - 0.1, f"+{t1 - t0:.1f} s", ha="right", va="top", fontsize=14,
                    color="#444444", bbox=dict(fc="white", ec="none", pad=1))
        else:
            a1.text(t0 - 0.2, (y0 + y1) / 2, f"+{t1 - t0:.1f} s", ha="right", va="center", fontsize=14,
                    color="#444444")
    a1.set_yticks(ys, [n for n, _, _ in chain])
    a1.set_ylim(ys[-1] - 0.9, ys[0] + 0.6)
    a1.set_xlim(lo, hi)
    a1.grid(axis="y", alpha=0)
    a1.set_xlabel("mission time [s] (zoomed)")
    if "heartbeat_timeout_s" in par:
        a1.set_title(f"Event chain from events.jsonl (heartbeat timeout = {par['heartbeat_timeout_s']:g} s)", loc="left",
                     fontsize=17)

    # coverage over the whole mission
    a2.plot(cov[:, 0], 100 * cov[:, 1], color=C["blue"], lw=2.6)
    bs = [t for t, k, _ in ev if k == "blackout_start"]
    be = [t for t, k, _ in ev if k == "blackout_end"]
    for i, (s, e) in enumerate(zip(bs, be)):
        a2.axvspan(s, e, color=C["purple"], alpha=0.22, lw=0, label="radio blackout" if i == 0 else None)
    a2.axvline(t_fail, color=C["red"], lw=2.2, ls="--", label=f"{killed} killed")
    done = next((t for t, k, _ in ev if k == "mission_complete"), None)
    if done is not None:
        a2.axvline(done, color=C["green"], lw=2.2, ls=":", label="mission complete")
    a2.axvspan(lo, hi, color="#999999", alpha=0.25, lw=0, label="zoom above")
    a2.set_ylim(0, 102)
    a2.set_xlim(0, cov[-1, 0])
    a2.set_ylabel("coverage of\nreachable cells [%]")
    a2.set_xlabel("mission time [s]")
    a2.set_title("Coverage of the whole mission", loc="left", fontsize=17)
    a2.legend(loc="lower right", ncol=2, framealpha=0.95)
    footer(fig, f"SIMULATION. {meta}. Events from events.jsonl, coverage from trace.csv (1 Hz samples).")
    return save(fig, png)


def fault_timeline(out_dir: Path, run: Path = DEFAULT_RUN) -> list[Path]:
    run = Path(run)
    csv_path = fault_csv(run, out_dir / CSV_DIR / "04_fault_timeline.csv")
    png = fault_plot(csv_path, out_dir / "04_fault_timeline.png")
    data_sidecar(png, csv_path, GEN, [run / "trace.csv", run / "events.jsonl", run / "meta.json"])
    return [png]
