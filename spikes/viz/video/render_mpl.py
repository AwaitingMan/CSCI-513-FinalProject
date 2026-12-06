"""Render trace.json to a 1920x1080 30 fps H.264 MP4 with matplotlib + ffmpeg (FFMpegWriter pipe).
usage: python render_mpl.py trace.json out.mp4 t_start t_end seconds
"""
import json, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

src, out, t0, t1, secs = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
T = json.load(open(src))
FPS = 30
COL = {"scout0": "#2f6fde", "scout1": "#1b9e77", "scout2": "#d9822b", "coord": "#7a3fbf"}
times = np.array(T["times"])
first = np.array([[np.nan if v is None else v for v in r] for r in T["coverage_first_visit"]])
m = T["meta"]

plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
ax = fig.add_axes([0.04, 0.07, 0.5, 0.86])
axc = fig.add_axes([0.6, 0.56, 0.37, 0.34])
axr = fig.add_axes([0.6, 0.1, 0.37, 0.34])
ax.set_xlim(0, m["map_w"]); ax.set_ylim(0, m["map_h"]); ax.set_aspect("equal")
ax.set_title("Simulated disaster area: coverage, drones, tags", loc="left")
for z in T["nfz"]:
    ax.add_patch(Rectangle((z["x0"], z["y0"]), z["x1"] - z["x0"], z["y1"] - z["y0"], color="#c8372d", alpha=0.25))
ax.scatter([v["x"] for v in T["victims"]], [v["y"] for v in T["victims"]], marker="x", s=120, c="k", label="victim (truth)")
cov_img = ax.imshow(np.full(first.shape, np.nan), origin="lower", extent=[0, m["map_w"], 0, m["map_h"]],
                    cmap="Blues", vmin=-60, vmax=m["t_end"], alpha=0.8)
trails = {d: ax.plot([], [], c=c, lw=2.5, alpha=0.7)[0] for d, c in COL.items()}
heads = {d: ax.plot([], [], marker="^" if d != "coord" else "D", ms=16, c=c, mec="w", ls="")[0] for d, c in COL.items()}
labels = {d: ax.text(0, 0, d, fontsize=13, ha="center") for d in COL}
tags_sc = ax.scatter([], [], s=380, facecolors="none", edgecolors="#1b9e77", linewidths=3, label="tag")
clock = fig.text(0.42, 0.955, "", fontsize=22, weight="bold")
axc.plot(times, np.array(T["coverage_frac"]) * 100, c="#2f6fde", lw=2.5); axc.set_ylim(0, 100)
axc.set_title("Reachable coverage (%)", loc="left"); axc.axhline(95, ls="--", c="gray")
for name, ys in T["robustness"].items():
    axr.plot(times, ys, lw=2, label=name)
axr.axhline(0, c="#c8372d", lw=1); axr.set_title("STL robustness", loc="left"); axr.legend(fontsize=11, ncol=2, loc="upper right")
for a in (axc, axr):
    for e in T["events"]:
        a.axvline(e["t"], c="#c8372d" if "comms" not in e["type"] else "gray", ls=":", lw=1.5)
cur = [a.axvline(0, c="k", lw=2) for a in (axc, axr)]
banner = fig.text(0.29, 0.5, "", fontsize=30, color="white", ha="center", weight="bold",
                  bbox=dict(boxstyle="round", fc="#c8372d", ec="none", alpha=0.9))
ax.legend(loc="upper right", fontsize=12)

nfr = int(secs * FPS)
writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20"])
st = time.time()
with writer.saving(fig, out, dpi=100):
    for f in range(nfr):
        t = t0 + (t1 - t0) * f / max(1, nfr - 1)
        k = int(np.searchsorted(times, t))
        k = min(k, len(times) - 1)
        cov_img.set_data(np.where(first <= t, first, np.nan))
        for d, D in T["drones"].items():
            lo = max(0, k - 60)
            trails[d].set_data(D["x"][lo:k + 1], D["y"][lo:k + 1])
            heads[d].set_data([D["x"][k]], [D["y"][k]])
            heads[d].set_alpha(1 if D["alive"][k] else 0.35)
            labels[d].set_position((D["x"][k], D["y"][k] + 6)); labels[d].set_text(d if D["alive"][k] else d + " FAILED")
        tg = [g for g in T["tags"] if g["t"] <= t]
        tags_sc.set_offsets(np.array([[g["x"], g["y"]] for g in tg]) if tg else np.empty((0, 2)))
        for c in cur:
            c.set_xdata([t, t])
        clock.set_text(f"t = {t:5.1f} s")
        ev = [e for e in T["events"] if e["t"] <= t < e["t"] + 6 and "comms" not in e["type"]]
        banner.set_text(ev[-1]["msg"].upper() if ev else ""); banner.set_visible(bool(ev))
        writer.grab_frame()
print(f"wrote {out}: {nfr} frames in {time.time() - st:.1f}s")
