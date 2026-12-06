"""Time CPU fine-tuning of a YOLO model for a fixed number of images (1 epoch, no val).

Usage: python -I time_finetune.py --weights yolo11n.pt --data data.yaml --imgsz 640 --batch 8 --out DIR
Prints wall-clock seconds and seconds per training image / per iteration.
"""
import argparse, json, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--out", required=True)
ap.add_argument("--name", default="run"); ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()

import torch
torch.set_num_threads(4)
from ultralytics import YOLO

data_dir = Path(a.data).parent
n_train = len([l for l in (data_dir / "train.txt").read_text().splitlines() if l.strip()])
m = YOLO(a.weights)
t0 = time.perf_counter()
m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="cpu", workers=a.workers,
        val=False, plots=False, project=a.out, name=a.name, exist_ok=True, single_cls=True, amp=False,
        verbose=False, seed=0, deterministic=False)
dt = time.perf_counter() - t0
iters = a.epochs * -(-n_train // a.batch)
res = {"weights": a.weights, "imgsz": a.imgsz, "batch": a.batch, "epochs": a.epochs, "train_images": n_train,
       "iterations": iters, "wall_s": round(dt, 1), "s_per_iter": round(dt / iters, 2),
       "s_per_image": round(dt / (n_train * a.epochs), 3)}
print(json.dumps(res))
(Path(a.out) / f"{a.name}_timing.json").write_text(json.dumps(res, indent=2))
