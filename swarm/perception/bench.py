"""Perception evidence scripts (run in .venv). Outputs go to swarm/perception/results/ (small JSON) and
swarm/perception/_dev/ (images, git-ignored).

  .venv/bin/python -m swarm.perception.bench geotag-mc            # 95% ellipse coverage under consumer noise
  .venv/bin/python -m swarm.perception.bench timing  --model swarm/perception/_dev/yolo11n.onnx \
        --dynamic-model swarm/perception/_dev/yolo11n_dynamic.onnx --native-model swarm/perception/_dev/yolo11n_960x1280.onnx
  .venv/bin/python -m swarm.perception.bench annotate --model swarm/perception/_dev/yolo11n.onnx

The dev frame is a SANITY image only: a LINZ aerial crop (data/linz, CC BY 4.0) upsampled to the sim GSD,
with upright side-view people cut from the two Ultralytics sample photos (bus.jpg, zidane.jpg) pasted on
it. It is not nadir SAR imagery and says nothing about detector accuracy; it exercises the 1280x960 tiled
path (one person straddles the vertical tile seam). No HERIDAL image is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from swarm.interfaces import CameraSpec, NoiseProfile
from swarm.perception.geotag import (CHI2_2DOF_95, CHI2_2DOF_99, GeotagNoise, geotag_covariance, mahalanobis2,
                                     pixel_to_ground)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
DEV = HERE / "_dev"
LINZ = REPO / "data" / "linz" / "BJ39_1000_3512.tiff"
# person boxes in the Ultralytics sample images, from our wrapper (identical to Ultralytics' own output)
SAMPLE_PEOPLE = [("bus.jpg", (48, 398, 243, 905)), ("bus.jpg", (223, 405, 345, 860)),
                 ("bus.jpg", (670, 392, 810, 880)), ("zidane.jpg", (748, 41, 1149, 711))]
# (sample index, target height px, x centre, y centre) in the 1280x960 frame; #1 straddles tile seam x=640
PLACEMENT = [(0, 260, 250, 330), (1, 200, 645, 620), (2, 140, 1050, 250), (3, 180, 980, 760)]


def _ultra_assets() -> Path:
    for p in sorted((REPO / ".venv-train" / "lib").glob("python*/site-packages/ultralytics/assets")):
        return p
    raise FileNotFoundError("ultralytics assets not found in .venv-train")


def make_dev_frame(cam: CameraSpec = CameraSpec()):
    """Returns (bgr 960x1280, list of pasted boxes xyxy)."""
    import warnings
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    bg = cv2.imread(str(LINZ), cv2.IMREAD_COLOR)
    if bg is None:
        raise FileNotFoundError(LINZ)
    gsd = cam.survey_alt_m / ((cam.width_px / 2) / math.tan(math.radians(cam.hfov_deg / 2)))  # 0.0378 m/px
    s = 0.10 / gsd                                                       # LINZ 0.10 m/px -> sim GSD
    w0, h0 = int(round(cam.width_px / s)), int(round(cam.height_px / s))
    y0, x0 = 3000, 2000                                                  # fixed window (deterministic)
    frame = cv2.resize(bg[y0:y0 + h0, x0:x0 + w0], (cam.width_px, cam.height_px), interpolation=cv2.INTER_CUBIC)
    A = _ultra_assets()
    boxes = []
    for i, th, cx, cy in PLACEMENT:
        f, (x1, y1, x2, y2) = SAMPLE_PEOPLE[i]
        src = cv2.imread(str(A / f), cv2.IMREAD_COLOR)[y1:y2, x1:x2]
        k = th / src.shape[0]
        src = cv2.resize(src, (max(int(src.shape[1] * k), 1), th), interpolation=cv2.INTER_AREA)
        h, w = src.shape[:2]
        px, py = int(cx - w / 2), int(cy - h / 2)
        a = np.ones((h, w), np.float32)
        r = max(2, min(h, w) // 12)
        a = cv2.GaussianBlur(np.pad(a[r:-r, r:-r], r), (0, 0), r / 2)[..., None]
        roi = frame[py:py + h, px:px + w].astype(np.float32)
        frame[py:py + h, px:px + w] = (a * src + (1 - a) * roi).astype(np.uint8)
        boxes.append((px, py, px + w, py + h))
    return frame, boxes


def cmd_geotag_mc(a):
    rng = np.random.default_rng(a.seed)
    cam = CameraSpec()
    noise = GeotagNoise.from_profile(NoiseProfile())
    N, h = a.n, cam.survey_alt_m
    D = math.radians
    errs, d2s = [], []
    for _ in range(N):
        # truth: drone at (0,0,h) with wobble; a victim seen at a uniformly random pixel
        C = np.array([0.0, 0.0, h])
        roll, pitch, yaw = rng.normal(0, D(3)), rng.normal(0, D(3)), rng.uniform(-math.pi, math.pi)
        uv_true = np.array([rng.uniform(0, cam.width_px), rng.uniform(0, cam.height_px)])
        P_true = pixel_to_ground(uv_true, C, roll, pitch, yaw, cam)[0]
        # what the drone believes: consumer GNSS + baro + AHRS + timing, detector centre error
        v = noise.speed_mps * np.array([math.cos(yaw), math.sin(yaw)])
        dt = rng.normal(0, noise.sigma_t_s)
        Ce = C + np.r_[rng.normal(0, noise.sigma_xy_m, 2) + v * dt, rng.normal(0, noise.sigma_z_m)]
        re, pe = roll + rng.normal(0, noise.sigma_rp_rad), pitch + rng.normal(0, noise.sigma_rp_rad)
        ye = yaw + rng.normal(0, noise.sigma_yaw_rad)
        uv = uv_true + rng.normal(0, noise.sigma_px, 2)
        z = pixel_to_ground(uv, Ce, re, pe, ye, cam)[0]
        S = geotag_covariance(uv, Ce, re, pe, ye, cam, noise, velocity_xy=v)
        e = (z - P_true)[None]
        errs.append(float(np.linalg.norm(e))); d2s.append(float(mahalanobis2(e, S)[0]))
    errs, d2s = np.array(errs), np.array(d2s)
    out = dict(
        what="Monte Carlo consistency of the first-order geotag covariance, single observation, simulation",
        n_trials=N, seed=a.seed, altitude_m=h, noise=noise.__dict__,
        frac_inside_95_ellipse=float(np.mean(d2s <= CHI2_2DOF_95)),
        frac_inside_99_gate=float(np.mean(d2s <= CHI2_2DOF_99)),
        mean_nees=float(d2s.mean()), nees_ideal=2.0,
        median_error_m=float(np.median(errs)), p90_error_m=float(np.percentile(errs, 90)),
        truth_model="true roll/pitch N(0,3 deg) wobble, yaw uniform, pixel uniform over the image; estimated pose = truth + "
                    "consumer profile noise (GNSS 2.12 m/axis, baro 0.5 m, roll/pitch 1 deg, yaw 2 deg), timing "
                    "N(0,20 ms) x 8 m/s along heading, detector centre N(0,3 px)")
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / "geotag_mc.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("noise", "truth_model")}, indent=1)); print("wrote", p)


def _machine():
    import onnxruntime as ort
    chip = ""
    try:
        import subprocess
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return dict(platform=platform.platform(), machine=platform.machine(), cpu=chip or platform.processor(),
                logical_cpus=os.cpu_count(), python=platform.python_version(), onnxruntime=ort.__version__,
                load_avg_1_5_15_at_start=[round(v, 2) for v in os.getloadavg()],
                note="other build agents were running on the same machine; numbers include that contention")


def cmd_timing(a):
    from swarm.perception.detector import DetectorConfig, OnnxDetector
    frame, _ = make_dev_frame()
    runs = []
    variants = [("tiled_640_fixed_batch1", a.model, dict(mode="tiled")),
                ("letterbox_640_fixed", a.model, dict(mode="letterbox"))]
    if a.dynamic_model:
        variants += [("tiled_640_dynamic_batch6", a.dynamic_model, dict(mode="tiled")),
                     ("letterbox_native_1280x960_dynamic", a.dynamic_model, dict(mode="letterbox", input_size=1280))]
    if a.native_model:
        variants += [("native_960x1280_fixed_one_pass", a.native_model, dict(mode="letterbox"))]
    for threads in a.threads:
        for name, model, kw in variants:
            det = OnnxDetector(DetectorConfig(model, num_threads=threads, **kw))
            for _ in range(a.warmup):
                det.detect(frame)
            ts = []
            for _ in range(a.n):
                t0 = time.perf_counter(); dets = det.detect(frame); ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            r = dict(variant=name, model=str(Path(model).name), threads=threads, n_runs=a.n,
                     median_ms=round(statistics.median(ts), 2), p90_ms=round(ts[int(0.9 * (len(ts) - 1))], 2),
                     min_ms=round(ts[0], 2), max_ms=round(ts[-1], 2), n_detections=len(dets))
            runs.append(r); print(r)
    out = dict(what="Per-frame CPU inference time of OnnxDetector.detect on one 1280x960 BGR frame "
                    "(preprocess + ONNX Runtime + decode + NMS), YOLO11n COCO dev export, not the HERIDAL model",
               machine=_machine(), frame="make_dev_frame() 1280x960", runs=runs)
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / "detector_timing.json"
    p.write_text(json.dumps(out, indent=1)); print("wrote", p)


def cmd_annotate(a):
    from swarm.perception.detector import DetectorConfig, OnnxDetector, tile_origins
    frame, gt = make_dev_frame()
    det = OnnxDetector(DetectorConfig(a.model, mode="tiled", score_threshold=a.conf))
    dets = det.detect(frame, 0)
    vis = frame.copy()
    T, H, W = 640, frame.shape[0], frame.shape[1]
    for ty in tile_origins(H, T, 0.2):
        for tx in tile_origins(W, T, 0.2):
            cv2.rectangle(vis, (tx, ty), (tx + T - 1, ty + T - 1), (255, 255, 0), 1)
    for b in gt:
        cv2.rectangle(vis, b[:2], b[2:], (0, 255, 0), 2)
    for d in dets:
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(vis, p1, p2, (0, 0, 255), 2)
        cv2.putText(vis, f"person {d.score:.2f}", (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(vis, "DEV SANITY FRAME: green = pasted person, red = detection, cyan = 640 tiles (YOLO11n COCO)",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    DEV.mkdir(exist_ok=True)
    p = DEV / "dev_frame_annotated.png"
    cv2.imwrite(str(p), vis); cv2.imwrite(str(DEV / "dev_frame.png"), frame)
    rows = [dict(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, score=d.score) for d in dets]
    (RESULTS).mkdir(exist_ok=True)
    (RESULTS / "dev_frame_detections.json").write_text(json.dumps(dict(pasted=gt, detections=rows), indent=1))
    print(len(dets), "detections;", "pasted", len(gt)); print("wrote", p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geotag-mc"); g.add_argument("--n", type=int, default=20000); g.add_argument("--seed", type=int, default=513)
    t = sub.add_parser("timing"); t.add_argument("--model", required=True); t.add_argument("--dynamic-model")
    t.add_argument("--native-model", help="fixed-shape export at imgsz=960,1280 (one native-scale pass)")
    t.add_argument("--n", type=int, default=20); t.add_argument("--warmup", type=int, default=3)
    t.add_argument("--threads", type=int, nargs="+", default=[4])
    n = sub.add_parser("annotate"); n.add_argument("--model", required=True); n.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args(argv)
    {"geotag-mc": cmd_geotag_mc, "timing": cmd_timing, "annotate": cmd_annotate}[a.cmd](a)


if __name__ == "__main__":
    main()
