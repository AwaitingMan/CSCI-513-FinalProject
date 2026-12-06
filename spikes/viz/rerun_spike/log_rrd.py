"""Convert trace.json -> mission.rrd with a 'sim_time' timeline (Rerun SDK spike)."""
import json, sys
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

src, out = sys.argv[1], sys.argv[2]
T = json.load(open(src))
COL = {"scout0": (47, 111, 222), "scout1": (27, 158, 119), "scout2": (217, 130, 43), "coord": (122, 63, 191)}

rr.init("sar_swarm_replay", spawn=False)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(origin="/map", name="Map"),
        rrb.Vertical(
            rrb.TimeSeriesView(origin="/metrics/coverage", name="Coverage"),
            rrb.TimeSeriesView(origin="/metrics/robustness", name="STL robustness"),
            rrb.TextLogView(origin="/events", name="Events"),
        ),
        column_shares=[3, 2],
    ),
    collapse_panels=True,
)
rr.save(out, default_blueprint=blueprint)

m = T["meta"]
first = np.array([[np.nan if v is None else v for v in row] for row in T["coverage_first_visit"]])
reach = np.array(T["reachable"])
cell = m["cell"]
H = m["map_h"]
fy = lambda y: H - np.asarray(y)  # Rerun 2D image space is y-down; flip so north is up
rr.log("map/coverage", rr.Transform3D(scale=cell), static=True)
# static: NFZ, victims (ground truth)
for i, z in enumerate(T["nfz"]):
    rr.log(f"map/nfz/{i}", rr.Boxes2D(mins=[z["x0"], H - z["y1"]], sizes=[z["x1"] - z["x0"], z["y1"] - z["y0"]],
                                       colors=[(200, 55, 45)], labels=["NFZ"]), static=True)
rr.log("map/victims_truth", rr.Points2D([[v["x"], H - v["y"]] for v in T["victims"]], radii=2.0,
                                         colors=[(20, 20, 20)]), static=True)

times = T["times"]
for k, t in enumerate(times):
    rr.set_time("sim_time", duration=t)
    if k % 5 == 0:  # coverage raster every 5 s
        img = np.full(first.shape + (4,), 0, np.uint8)
        seen = (~np.isnan(first)) & (first <= t)
        img[seen] = (47, 111, 222, 110)
        img[~reach] = (200, 55, 45, 60)
        # image pixel (i,j) maps to map coords via scale; Rerun 2D image space has y down -> flip
        rr.log("map/coverage", rr.Image(img[::-1].copy()))
    for d, D in T["drones"].items():
        lo = max(0, k - 60)
        rr.log(f"map/drones/{d}", rr.Points2D([[D["x"][k], H - D["y"][k]]], radii=3.0, colors=[COL[d]],
                                              labels=[d if D["alive"][k] else d + " (failed)"]))
        rr.log(f"map/trails/{d}", rr.LineStrips2D([np.column_stack([D["x"][lo:k + 1], fy(D["y"][lo:k + 1])])],
                                                  colors=[COL[d]], radii=0.6))
    rr.log("metrics/coverage/frac", rr.Scalars(T["coverage_frac"][k]))
    for s, ys in T["robustness"].items():
        rr.log(f"metrics/robustness/{s}", rr.Scalars(ys[k]))
    for g in T["tags"]:
        if g["t"] == t:
            rr.log(f"map/tags/{int(t)}_{g['drone']}", rr.Points2D([[g["x"], H - g["y"]]], radii=3.5,
                   colors=[(27, 158, 119) if g["victim_id"] is not None else (200, 55, 45)],
                   labels=[f"tag {g['conf']:.2f}"]))
    for e in T["events"]:
        if e["t"] == t:
            rr.log("events", rr.TextLog(f"{e['type']}: {e['msg']}", level=rr.TextLogLevel.WARN))
print("wrote", out, "rerun-sdk", rr.__version__)
