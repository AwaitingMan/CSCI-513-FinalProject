"""Slide-quality figure of the pre-fix separation counterexample (SIMULATION).

Reads the replayed run (trace.csv, events.jsonl, meta.json) and the replay record, and plots against time:
the distance from the failed scout to the closest working scout, the separation threshold (taken from the
separation spec in swarm/formal/specs.py, built from the run's own config), the radio blackout, the failure
instant and the minimum. Nothing is typed by hand.

Checks, each fatal (exit 1):
  * the run directory is the one named in the replay record, and the replay was identical;
  * the plotted minimum equals threshold + logged robustness (to 1e-3 m);
  * the separation spec, evaluated by RTAMT on this trace, gives the logged robustness;
  * the spec's own numpy reference agrees with RTAMT.

Writes docs/slides/figures/replay_separation_prefix.png and a .json sidecar with the computed values, which
build_deck.py reads for the caption.

    .venv/bin/python docs/slides/make_replay_figure.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from swarm.formal import trace_io  # noqa: E402
from swarm.formal.monitor import evaluate_spec  # noqa: E402
from swarm.formal.specs import NOT_AIRBORNE_SEP, MonitorParams, build_specs, derived_signals  # noqa: E402
from swarm.interfaces import SCOUT_IDS, TRACE_DT_S  # noqa: E402

RUN = ROOT / "runs/falsify_real/replay_runs/seed1_57cecf32c0a3"
RECORD = ROOT / ("results/falsification_prefix/falsification_figures/"
                 "replay_separation__sep_vs_failed_drifting_scout.replay.json")
OUT = ROOT / "docs/slides/figures/replay_separation_prefix.png"

INK, ACCENT, MUTED, BLUE = "#1E2433", "#9B1B1B", "#5B6472", "#6C8EBF"
TOL_M = 1e-3


def die(msg: str) -> None:
    print(f"make_replay_figure: FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def pair_col(a: str, b: str, tr) -> np.ndarray:
    for k in (f"sep_{a}{b}", f"sep_{b}{a}"):
        if k in tr:
            return np.asarray(tr[k], float)
    die(f"no separation column for {a},{b}")


def spans(t: np.ndarray, flag: np.ndarray) -> list[tuple[float, float]]:
    on = np.asarray(flag) > 0.5
    out, k, n = [], 0, len(on)
    while k < n:
        if on[k]:
            j = k
            while j + 1 < n and on[j + 1]:
                j += 1
            out.append((float(t[k]), float(t[j]) + TRACE_DT_S))
            k = j + 1
        else:
            k += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--record", type=Path, default=RECORD)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    rec = json.loads(a.record.read_text())
    if rec.get("spec") != "separation":
        die(f"{rel(a.record)} is not a separation replay (spec={rec.get('spec')})")
    if Path(rec.get("run_dir", "")) != Path(rel(a.run)):
        die(f"replay record names run_dir {rec.get('run_dir')}, not {rel(a.run)}")
    if not rec.get("identical"):
        die("replay record says the replay was not identical to the logged run")
    rho_logged = float(rec["logged_robustness"])

    trace_path = a.run / "trace.csv"
    tr = trace_io.read_trace(trace_path)
    meta = trace_io.read_meta(trace_path)
    events = trace_io.read_events(trace_path)
    t = np.asarray(tr["t"], float)

    # threshold from the separation spec, built from this run's config (same path as the monitor)
    params = MonitorParams.from_config(trace_io.config_dict(meta))
    spec = next(s for s in build_specs(params, float(t[-1])) if s.id == "separation")
    d_min = float(params.d_min_m)
    signals = dict(tr)
    signals.update(derived_signals(tr))
    ev = evaluate_spec(spec, signals)
    if abs(ev["robustness"] - rho_logged) > TOL_M:
        die(f"RTAMT separation robustness {ev['robustness']:.4f} != logged {rho_logged:.4f}")
    if not ev.get("numpy_match"):
        die(f"spec numpy reference {ev.get('numpy_reference')} disagrees with RTAMT {ev['robustness']}")

    fails = [e for e in events if e.get("type") == "scout_fail"]
    if len(fails) != 1:
        die(f"expected exactly one scout_fail event, found {len(fails)}")
    failed, t_fail = fails[0]["actor"], float(fails[0]["t"])
    working = [s for s in SCOUT_IDS if s != failed]
    dist = np.min(np.vstack([pair_col(failed, w, tr) for w in working]), axis=0)
    closest = np.array(working)[np.argmin(np.vstack([pair_col(failed, w, tr) for w in working]), axis=0)]
    dist = np.where(dist >= NOT_AIRBORNE_SEP, np.nan, dist)

    k_min = int(np.nanargmin(dist))
    d_obs, t_obs = float(dist[k_min]), float(t[k_min])
    if abs(d_obs - (d_min + rho_logged)) > TOL_M:
        die(f"minimum distance {d_obs:.4f} m != threshold {d_min} + robustness {rho_logged} = "
            f"{d_min + rho_logged:.4f} m")

    end_ev = [e for e in events if e.get("type") == "mission_complete"]
    t_end = float(end_ev[0]["t"]) if end_ev else float(t[-1])
    blk = spans(t, tr["blackout"])

    # ------------------------------------------------------------------ figure
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.linewidth": 1.2})
    fig, ax = plt.subplots(figsize=(5.6, 4.1), dpi=300)
    keep = t <= t_end
    # log distance axis: the minimum (below 1 m) and the threshold must be visible next to 200 m excursions
    ylo = min(d_obs, d_min) / 2.0
    yhi = float(np.nanmax(dist[keep])) * 3.0
    ax.set_yscale("log")
    for b0, b1 in blk:
        ax.axvspan(b0, b1, color=BLUE, alpha=0.25, lw=0)
        ax.text(b1 + 2.0, yhi * 0.85, "radio blackout", ha="left", va="top", fontsize=16, color=BLUE)
    ax.plot(t[keep], dist[keep], color=INK, lw=2.4)
    ax.axhline(d_min, color=ACCENT, ls="--", lw=2.2)
    ax.text(t_end * 0.01, d_min * 1.12, f"limit {d_min:g} m", color=ACCENT, fontsize=17, va="bottom", ha="left")
    ax.axvline(t_fail, color=MUTED, lw=2.0)
    ax.text(t_fail + 3.0, yhi * 0.85, f"{failed} fails", color=MUTED, fontsize=16, ha="left", va="top")
    ax.plot([t_obs], [d_obs], "o", ms=11, color=ACCENT, zorder=5)
    ax.annotate(f"min {d_obs:.2f} m", (t_obs, d_obs), xytext=(t_obs - 0.2 * t_end, d_obs),
                fontsize=19, fontweight="bold", color=ACCENT, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2.0))
    ax.set_xlim(0, t_end)
    ax.set_ylim(ylo, yhi)
    ticks = [v for v in (1, d_min, 10, 100, 1000) if ylo <= v <= yhi]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("time [s]")
    ax.set_ylabel("distance [m] (log)")
    ax.set_title("Failed scout to nearest working scout", fontsize=18, pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    plt.close(fig)

    side = {
        "simulation": True,
        "figure": rel(a.out),
        "run_dir": rel(a.run), "record": rel(a.record),
        "failed_scout": failed, "t_fail_s": t_fail,
        "closest_working_scout_at_min": str(closest[k_min]),
        "min_distance_m": round(d_obs, 4), "t_min_s": round(t_obs, 1),
        "threshold_m": d_min, "threshold_source": "swarm/formal/specs.py separation spec (MonitorParams.from_config)",
        "logged_robustness_m": rho_logged, "rtamt_robustness_m": ev["robustness"],
        "blackouts_s": [[round(b0, 1), round(b1, 1)] for b0, b1 in blk],
        "x_end_s": t_end, "x_end_source": "mission_complete event" if end_ev else "trace end",
    }
    a.out.with_suffix(".json").write_text(json.dumps(side, indent=1) + "\n")
    print(f"wrote {rel(a.out)}: min {d_obs:.4f} m at t={t_obs:.1f} s ({failed} to {closest[k_min]}); "
          f"threshold {d_min:g} m + logged robustness {rho_logged} = {d_min + rho_logged:.4f} m; "
          f"RTAMT {ev['robustness']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
