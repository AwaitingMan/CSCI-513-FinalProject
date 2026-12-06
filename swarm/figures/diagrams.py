"""Static diagrams (no data): system architecture and the map of where formal reasoning is used.

Every statement in these diagrams is taken from the code or config named in the sidecar's `facts_from`;
numbers that come from a results file (the geotag Monte Carlo) are read from that file at generation time.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from swarm.figures.common import C, SLIDE, ROOT, jload, save, static_sidecar, style

GEN = "swarm.figures.diagrams"


def _box(ax, x, y, w, h, title, lines, fc, ec, title_size=18, line_size=14, title_color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=2.2))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=title_size, weight="bold",
            color=title_color)
    if lines:
        ax.text(x + 1.2, y + h - 6.0, "\n".join(f"• {s}" for s in lines), ha="left", va="top",
                fontsize=line_size, linespacing=1.45)


def _arrow(ax, p0, p1, label="", lpos=None, color="#333333", rad=0.0, size=13, ha="center", style_="-|>",
           ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style_, mutation_scale=24, lw=2.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))
    if label:
        x, y = lpos if lpos else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 1.5)
        ax.text(x, y, label, ha=ha, va="bottom", fontsize=size, color=color, linespacing=1.25)


def architecture(out_dir: Path) -> list[Path]:
    """Figure 1: data flow from the simulator through scouts, radio and coordinator to the STL monitors."""
    style()
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.text(50, 54.6, "System architecture: who computes what, and what is checked", ha="center", va="top",
            fontsize=24, weight="bold")

    # main loop (top row)
    _box(ax, 1.0, 25.5, 24.0, 24.0, "Simulator", [
        "Real LINZ aerial photos\n   (post-cyclone, 0.1 m/px)",
        "Nadir cameras\n   1280x960 px, 1 Hz",
        "GNSS / baro / attitude noise",
        "Radio: delay, loss, blackout",
        "Faults: scout killed"], fc="#EEF4FA", ec=C["blue"], title_color=C["blue"])
    _box(ax, 34.0, 25.5, 25.0, 24.0, "3 scout drones (40 m)", [
        "Person detector (YOLO11n,\n   trained on HERIDAL photos)",
        "Geotag: pixel + pose →\n   ground point + 2x2 covariance",
        "Look tracker: one tag\n   per look at a person"], fc="#FFF6E5", ec=C["orange"], title_color="#9A6400")
    _box(ax, 68.0, 25.5, 31.0, 24.0, "Coordinator drone (60 m)", [
        "Tag fusion: Mahalanobis gate,\n   Hungarian association, Kalman update",
        "Coverage map + lane planner",
        "Task allocation (Hungarian)",
        "Heartbeat: 3 s timeout → reassign",
        "CBF separation filter (every drone)"], fc="#E8F6F1", ec=C["green"], title_color="#00694D")

    _arrow(ax, (25.6, 40.0), (33.4, 40.0), "frames +\nest. pose", (29.5, 41.0))
    _arrow(ax, (59.6, 42.5), (67.4, 42.5), "tags +\ntelemetry\n5 Hz", (63.5, 43.2), color=C["purple"])
    _arrow(ax, (67.4, 33.0), (59.6, 33.0), "search /\nconfirm\ntasks", (63.5, 26.6), color=C["purple"])
    ax.text(63.5, 37.6, "lossy\nradio", ha="center", va="center", fontsize=12, color=C["purple"], style="italic")

    # verification loop (bottom row)
    _box(ax, 1.0, 2.5, 24.0, 15.5, "Every run is logged", [
        "trace.csv at 10 Hz:\n   positions, separations,\n   coverage, link state",
        "events.jsonl"], fc="#F4F4F4", ec=C["grey"], line_size=14)
    _box(ax, 34.0, 2.5, 25.0, 15.5, "STL monitors (RTAMT)", [
        "separation, no-fly zone,\n   coverage, reassignment,\n   detection, comms recovery",
        "robustness ρ per spec (units)"], fc="#F3ECF7", ec=C["purple"], title_color="#7A3F6C", line_size=14)
    _box(ax, 68.0, 2.5, 31.0, 15.5, "Falsification", [
        "Search scenario + fault parameters\n   to minimise ρ (TPE vs random)",
        "ρ < 0 → counterexample, replayed"], fc="#FBEAE3", ec=C["red"], title_color="#A33F00",
         line_size=14)
    _arrow(ax, (13.0, 25.0), (13.0, 18.6), "", color=C["grey"])
    _arrow(ax, (25.6, 10.0), (33.4, 10.0), "trace", (29.5, 10.8), color=C["grey"])
    _arrow(ax, (59.6, 10.0), (67.4, 10.0), "ρ", (63.5, 10.8), color=C["purple"])
    # falsification closes the loop: route through the gap between the two rows, into the simulator
    ax.plot([83.5, 83.5, 20.0], [18.6, 21.6, 21.6], color=C["red"], lw=2.4, ls=(0, (5, 3)))
    _arrow(ax, (20.0, 21.6), (20.0, 25.0), "", color=C["red"])
    ax.text(51.0, 22.1, "next scenario + fault parameters to simulate", ha="center", va="bottom", fontsize=13,
            color=C["red"])
    png = save(fig, out_dir / "01_architecture.png")
    static_sidecar(png, GEN, [
        "swarm/sim/imagery.py (LINZ tiles, CC BY 4.0)", "runs/*/meta.json config.camera (1280x960, 1 Hz, 40 m)",
        "swarm/interfaces.py (TRACE_DT_S = 0.1 s)", "swarm/coordination/README.md (modules, 5 Hz telemetry, 3 s timeout)",
        "swarm/coordination/cbf.py", "swarm/coordination/tagstore.py", "swarm/formal/specs.py",
        "swarm/formal/falsify.py, swarm/formal/sim_adapter.py (BOUNDS)", "runs/heridal_y11n_t640 (detector training)"])
    return [png]


KIND_STYLE = {
    "GUARANTEE\n(per trace)": ("#DDF1E8", "#00694D"),
    "GUARANTEE\n(for its cost)": ("#DDF1E8", "#00694D"),
    "CONDITIONAL\nGUARANTEE": ("#E1ECF7", "#0B4F86"),
    "EMPIRICAL\nEVIDENCE": ("#FCEBD9", "#9A4A00"),
}


def _formal_rows(mc: dict | None) -> list[tuple]:
    if mc:
        mc_txt = (f"Monte Carlo ({mc['n_trials']:,} trials, simulation):\n"
                  f"{100 * mc['frac_inside_95_ellipse']:.1f} % of errors inside the 95 % ellipse")
    else:
        mc_txt = "Monte Carlo consistency check pending\n(swarm/perception/results/geotag_mc.json missing)"
    return [
        ("STL robust\nsemantics (RTAMT)", "Offline, on every\nlogged run\n(trace.csv, 10 Hz)",
         "Did this run meet each spec\n(separation, NFZ, coverage,\nreassignment, ...)? By how much?",
         "Signed robustness ρ per spec, in its units.\nρ > 0 ⇒ the logged trace satisfies the spec\n"
         "(says nothing about unseen runs)", "GUARANTEE\n(per trace)"),
        ("Falsification\n(TPE vs random)", "Real simulator; search\nscenario, failure,\nblackout, loss, delay",
         "Is there a scenario within\nthese bounds that violates\na spec?",
         "Replayable counterexamples (ρ < 0).\nNone found within the budget\nis NOT a proof of safety",
         "EMPIRICAL\nEVIDENCE"),
        ("Control barrier\nfunction (CBF)", "Every drone's\nvelocity command,\nevery tick",
         "How do we keep every pair\nof drones at least d_min\napart at runtime?",
         "Separation set stays invariant if: single-\nintegrator motion, exact neighbour state,\n"
         "QP feasible (else brake). Checked by STL", "CONDITIONAL\nGUARANTEE"),
        ("Mahalanobis gate\n+ Kalman fusion", "Coordinator\ntag store",
         "Is a new tag the same person\nas an existing track? Where\nis the person?",
         "χ² 99 % gate (d² < 9.21): a true match is rejected\n1 % of the time if errors are Gaussian\n"
         "with the stated covariance", "CONDITIONAL\nGUARANTEE"),
        ("Geotag covariance\npropagation", "Each scout,\neach detection",
         "How uncertain is each\ngeotag?",
         "First-order (Jacobian) 2x2 covariance from\nGNSS, baro, attitude, timing, pixel noise.\n" + mc_txt,
         "EMPIRICAL\nEVIDENCE"),
        ("Hungarian\nassignment", "Coordinator: scouts\nto regions and tasks;\ntags to tracks",
         "Who does which task?",
         "Minimum total cost for the stated cost\n(exact, polynomial time). Not a claim\nabout mission optimality",
         "GUARANTEE\n(for its cost)"),
    ]


def formal_map(out_dir: Path, geotag_mc: Path = ROOT / "swarm/perception/results/geotag_mc.json") -> list[Path]:
    """Figure 2: each formal technique, the question it answers, what it establishes, guarantee vs evidence."""
    style()
    mc = jload(geotag_mc) if Path(geotag_mc).exists() else None
    rows = _formal_rows(mc)
    fig = plt.figure(figsize=SLIDE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 98.6, "Where formal reasoning is used, and what each part establishes", ha="center", va="top",
            fontsize=24, weight="bold")
    cols = [(0.6, 14.4, "Technique"), (15.0, 15.4, "Where"), (30.4, 22.4, "Question it answers"),
            (52.8, 32.6, "What it establishes"), (85.4, 14.0, "Kind")]
    top, head_h, row_h = 91.5, 5.2, 14.0
    for x, w, name in cols:
        ax.add_patch(FancyBboxPatch((x, top - head_h), w, head_h, boxstyle="square,pad=0", fc="#333333", ec="white"))
        ax.text(x + w / 2, top - head_h / 2, name, ha="center", va="center", fontsize=16, color="white",
                weight="bold")
    for i, (tech, where, q, est, kind) in enumerate(rows):
        y = top - head_h - (i + 1) * row_h
        fc_row = "#FAFAFA" if i % 2 == 0 else "white"
        ax.add_patch(FancyBboxPatch((0.6, y), 98.8, row_h, boxstyle="square,pad=0", fc=fc_row, ec="#DDDDDD",
                                    lw=0.8))
        ax.text(cols[0][0] + 0.6, y + row_h / 2, tech, ha="left", va="center", fontsize=14.5, weight="bold",
                linespacing=1.2)
        for (x, w, _), txt in zip(cols[1:4], (where, q, est)):
            ax.text(x + 0.6, y + row_h / 2, txt, ha="left", va="center", fontsize=12.5, linespacing=1.3)
        fc, ec = KIND_STYLE[kind]
        x, w, _ = cols[4]
        ax.add_patch(FancyBboxPatch((x + 0.9, y + 2.2), w - 1.8, row_h - 4.4,
                                    boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, y + row_h / 2, kind, ha="center", va="center", fontsize=12.5, weight="bold", color=ec,
                linespacing=1.15)
    ax.text(50, 0.8, "GUARANTEE: true by construction, within its scope.   CONDITIONAL: true only if the "
            "model assumptions hold.   EMPIRICAL: evidence from simulation runs, not proof.",
            ha="center", va="bottom", fontsize=11.5, color="#444444")
    png = save(fig, out_dir / "02_formal_reasoning_map.png")
    src = ["swarm/formal/specs.py", "swarm/formal/monitor.py", "swarm/formal/falsify.py",
           "swarm/formal/sim_adapter.py (BOUNDS)", "swarm/coordination/cbf.py", "swarm/coordination/params.py",
           "swarm/coordination/tagstore.py", "swarm/coordination/allocator.py", "swarm/coordination/README.md",
           "swarm/perception/geotag.py"]
    if mc:
        src.append(str(Path(geotag_mc).resolve().relative_to(ROOT)) if str(geotag_mc).startswith(str(ROOT))
                   else str(geotag_mc))
    static_sidecar(png, GEN, src)
    return [png]
