"""Draw the system architecture diagram used in the report (a static diagram, not drawn from results).

    .venv/bin/python docs/report/make_architecture.py      # -> docs/report/figures/architecture.png

The boxes and arrows follow the module layout in swarm/ (sim, perception, coordination, formal, experiments)
and the per-tick contract in swarm/coordination/README.md. The report embeds the PNG with <!--fig:static-->.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"

GROUPS = {   # name: (x, y, w, h, face colour, title)
    "sim": (0.2, 0.3, 4.2, 6.9, "#eef4fb", "Simulator (swarm/sim), 10 Hz trace, 20 Hz physics"),
    "scout": (4.9, 3.4, 4.3, 3.8, "#eefaf0", "Scout s_k (x3), onboard"),
    "coord": (9.7, 3.4, 4.6, 3.8, "#fdf5e8", "Coordinator c (60 m), onboard"),
    "formal": (4.9, 0.3, 9.4, 2.6, "#f6effb", "Offline formal reasoning and evaluation (swarm/formal, swarm/experiments)"),
}
BOXES = {    # name: (x, y, w, h, text)
    "cam": (0.45, 5.75, 3.7, 0.85, "Nadir camera 1280x960: homography render\n+ composited HERIDAL crop-pool people"),
    "dyn": (0.45, 4.75, 3.7, 0.8, "Point-mass dynamics, wind,\nGNSS/baro/AHRS noise (estimated pose)"),
    "radio": (0.45, 3.6, 3.7, 0.95, "Radio channel: loss, delay, range,\nblackout; faults: kill / silent drift"),
    "world": (0.45, 1.9, 3.7, 1.2, "Scenario generator: LINZ orthophoto,\nNFZs, obstacles, victims + distractors\n(truth kept in a side channel)"),
    "trace": (0.45, 0.6, 3.7, 0.9, "Logs: trace.csv (10 Hz signals),\nevents.jsonl, meta.json"),
    "det": (5.1, 5.75, 3.9, 0.85, "YOLO11n person detector\n(ONNX Runtime, CPU)"),
    "geo": (5.1, 4.75, 3.9, 0.8, "Geotag: pixel + estimated pose -> ENU,\nfirst-order covariance"),
    "look": (5.1, 3.6, 3.9, 0.95, "Look tracker (gate, Hungarian, Kalman)\n-> Tag; sweep follower + CBF filter"),
    "fuse": (9.9, 5.75, 4.2, 0.85, "Tag store: Mahalanobis gate, Hungarian,\nKalman fusion, log-odds confidence"),
    "plan": (9.9, 4.75, 4.2, 0.8, "Coverage map, balanced partition,\nboustrophedon plans, confirm tasks"),
    "hb": (9.9, 3.6, 4.2, 0.95, "Heartbeat monitor (3 s timeout)\n-> global replan of orphaned work"),
    "mon": (5.1, 0.55, 2.9, 1.95, "STL monitor (RTAMT):\nrobustness per spec,\nnumpy cross-check"),
    "fal": (8.2, 0.55, 2.9, 1.95, "Falsification (PSY-TaLiRo):\nTPE vs uniform random,\nre-simulates searched\nscenario + fault params"),
    "eval": (11.3, 0.55, 2.8, 1.95, "Evaluation matrix,\nvictim scoring,\nstats check of the\nreport numbers"),
}
# polyline arrows: (points, label, label_xy)
ARROWS = [
    ([(4.15, 6.175), (5.1, 6.175)], "frames (1 Hz)", (4.62, 6.25)),
    ([(7.05, 5.75), (7.05, 5.55)], "", None),
    ([(7.05, 4.75), (7.05, 4.55)], "", None),
    ([(5.1, 4.25), (4.15, 4.25)], "Tags,\ntelemetry", (4.62, 4.33)),
    ([(2.3, 3.6), (2.3, 3.2), (12.0, 3.2), (12.0, 3.6)], "messages to the coordinator (delayed, lost, or blocked)", (8.0, 3.24)),
    ([(9.9, 3.95), (9.0, 3.95)], "tasks\n(radio)", (9.45, 4.03)),
    ([(12.0, 5.75), (12.0, 5.55)], "", None),
    ([(12.0, 4.75), (12.0, 4.55)], "", None),
    ([(4.15, 1.05), (5.1, 1.05)], "trace", (4.62, 1.12)),
    ([(8.0, 1.6), (8.2, 1.6)], "", None),
    ([(6.55, 0.55), (6.55, 0.42), (12.7, 0.42), (12.7, 0.55)], "", None),
]


def main() -> Path:
    fig, ax = plt.subplots(figsize=(14.6, 7.6))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    for x, y, w, h, fc, title in GROUPS.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#8c959f",
                                    lw=1.0))
        ax.text(x + 0.12, y + h - 0.12, title, ha="left", va="top", fontsize=9.5, weight="bold", color="#24292f")
    for x, y, w, h, txt in BOXES.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white",
                                    ec="#57606a", lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2, color="#24292f")
    for pts, label, lxy in ARROWS:
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color="#1f6feb", lw=1.1, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, lw=1.1,
                                     color="#1f6feb", shrinkA=0, shrinkB=0))
        if label:
            ax.text(lxy[0], lxy[1], label, ha="center", va="bottom", fontsize=7.3, color="#0b3d91",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))
    ax.text(14.4, 7.33, "Ground truth is read only by the scorer and the monitor's truly_failed signal, never by "
            "perception or coordination.", ha="right", va="top", fontsize=7.5, style="italic", color="#57606a")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(main())
