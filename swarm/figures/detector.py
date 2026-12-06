"""Figure 7: person detector on the 101 HERIDAL test photos (real aerial imagery, not simulation).

7a precision-recall: operating point at the threshold chosen on the validation split (from runs/test_eval/metrics.json,
   written by training/eval_person.py), AP50, and the full curve if runs/test_eval/pr_curve.csv exists (columns
   conf, precision, recall). eval_person.py does not write that curve today; until it does, only points are drawn.
7b annotated examples: the PNGs eval_person.py saves in runs/test_eval/vis/ (green = ground truth, red = detections).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from swarm.figures.common import (CSV_DIR, C, ROOT, SLIDE, Skip, data_sidecar, fnum, footer, jload, read_csv, rel, save,
                                  style, write_csv)
from swarm.formal import trace_io

GEN = "swarm.figures.detector"
TEST = ROOT / "runs/test_eval"
VAL = ROOT / "runs/val_eval"


def pr_csv(csv_path: Path, test_dir: Path = TEST, val_dir: Path = VAL) -> tuple[Path, list[Path]]:
    mp = Path(test_dir) / "metrics.json"
    if not mp.exists():
        raise Skip(f"detector PR figure: {mp} missing (coordinator runs training/eval_person.py on the test split, S4)")
    t = jload(mp)
    inputs = [mp]
    rows = [("metric", "test", k, None, None, None, t[k]) for k in
            ("images", "gt_boxes", "detections", "ap50_voc_allpoint", "ap50_pycocotools", "weights", "mode")
            if k in t]
    vp = Path(val_dir) / "metrics.json"
    v = jload(vp) if vp.exists() else None
    pk = next((k for k in t if k.startswith("precision@")), None)
    if pk:
        c = pk.split("@", 1)[1]
        on_val = v is not None and fnum(v.get("best_f1_conf")) is not None and abs(float(v["best_f1_conf"]) - float(c)) < 1e-9
        rows.append(("point", "test", "val_chosen_threshold" if on_val else "threshold", float(c), t[pk],
                     t.get(f"recall@{c}"), None))
    if v is not None:
        inputs.append(vp)
        rows.append(("point", "val", "best_f1", v.get("best_f1_conf"), v.get("best_f1_precision"),
                     v.get("best_f1_recall"), v.get("best_f1")))
    cp = Path(test_dir) / "pr_curve.csv"
    if cp.exists():
        inputs.append(cp)
        rows += [("curve", "test", "", fnum(r.get("conf")), fnum(r["precision"]), fnum(r["recall"]), None)
                 for r in read_csv(cp)]
    return write_csv(csv_path, ["kind", "split", "name", "conf", "precision", "recall", "value"], rows), inputs


def pr_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    M = {r["name"]: r["value"] for r in rows if r["kind"] == "metric"}
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.09, right=0.62, top=0.85, bottom=0.13)
    n_img = M.get("images", "?")
    fig.suptitle(f"Person detector on the {n_img} HERIDAL test photos (real aerial images)", y=0.975)
    r = np.linspace(0.01, 1, 200)
    for f1 in (0.4, 0.6, 0.8):
        p = f1 * r / (2 * r - f1)
        ok = (p > 0) & (p <= 1)
        ax.plot(r[ok], p[ok], color="#BBBBBB", lw=1.0, ls=":")
        ax.text(0.985, f1 / (2 - f1) + 0.012, f"F1 = {f1}", color="#888888", fontsize=12, ha="right")
    curve = [x for x in rows if x["kind"] == "curve"]
    if curve:
        rc = np.array([float(x["recall"]) for x in curve])
        pc = np.array([float(x["precision"]) for x in curve])
        ax.plot(rc, pc, color=C["blue"], lw=3.0, label="test precision-recall curve")
    for x in rows:
        if x["kind"] != "point":
            continue
        if x["split"] == "test":
            ax.plot([float(x["recall"])], [float(x["precision"])], "*", ms=26, color=C["red"], zorder=5,
                    label=f"test, threshold {float(x['conf']):g}"
                          + (" (chosen on val)" if x["name"] == "val_chosen_threshold" else " (NOT the val choice)"))
        else:
            ax.plot([float(x["recall"])], [float(x["precision"])], "o", ms=13, mfc="white", mec=C["grey"], mew=2.5,
                    zorder=4, label=f"val best F1 (threshold {float(x['conf']):g})")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of people found)")
    ax.set_ylabel("precision (share of detections that are people)")
    ax.legend(loc="lower left", framealpha=0.95)
    lines = [f"AP50 (VOC all-point): {float(M['ap50_voc_allpoint']):.3f}" if "ap50_voc_allpoint" in M else "",
             f"AP50 (pycocotools): {float(M['ap50_pycocotools']):.3f}" if "ap50_pycocotools" in M else "",
             f"ground-truth people: {M.get('gt_boxes', '?')}"]
    pt = next((x for x in rows if x["kind"] == "point" and x["split"] == "test"), None)
    if pt:
        lines += [f"at threshold {float(pt['conf']):g}:", f"   precision {float(pt['precision']):.3f}",
                  f"   recall {float(pt['recall']):.3f}"]
    if not curve:
        lines += ["", "Full PR curve not logged:", "eval_person.py writes only", "operating points (metrics.json)."]
    fig.text(0.65, 0.80, "\n".join(s for s in lines if s is not None), va="top", fontsize=16, linespacing=1.5)
    footer(fig, f"Real HERIDAL test split, evaluated once. Model: {M.get('weights', '?')} ({M.get('mode', '?')}). "
                "Source: runs/test_eval/metrics.json.")
    return save(fig, png)


def detector_pr(out_dir: Path, test_dir: Path = TEST, val_dir: Path = VAL) -> list[Path]:
    csv_path, inputs = pr_csv(out_dir / CSV_DIR / "07a_detector_pr.csv", Path(test_dir), Path(val_dir))
    png = pr_plot(csv_path, out_dir / "07a_detector_pr.png")
    data_sidecar(png, csv_path, GEN, inputs)
    return [png]


def examples_csv(csv_path: Path, test_dir: Path = TEST, n: int = 4) -> Path:
    vis = sorted((Path(test_dir) / "vis").glob("*.png"))[:n]
    mp = Path(test_dir) / "metrics.json"
    if not vis or not mp.exists():
        raise Skip(f"detector examples figure: {Path(test_dir) / 'vis'} or metrics.json missing")
    conf = next((k.split("@", 1)[1] for k in jload(mp) if k.startswith("precision@")), "?")
    rows = [("meta", "", "", conf)] + [("image", rel(p), trace_io.sha256_file(p), "") for p in vis]
    return write_csv(csv_path, ["kind", "path", "sha256", "conf_threshold"], rows)


def examples_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    conf = next(r["conf_threshold"] for r in rows if r["kind"] == "meta")
    imgs = [r for r in rows if r["kind"] == "image"]
    n = len(imgs)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=SLIDE, squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.06, wspace=0.02, hspace=0.12)
    fig.suptitle(f"HERIDAL test photos: ground truth (green) and detections (red, confidence ≥ {conf})", y=0.975)
    for ax, r in zip(axes.ravel(), imgs):
        p = Path(r["path"]) if Path(r["path"]).is_absolute() else ROOT / r["path"]
        ax.imshow(plt.imread(p))
        ax.set_title(Path(r["path"]).stem, fontsize=13, loc="left")
        ax.axis("off")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    footer(fig, "Real aerial images (HERIDAL test split). Rendered by training/eval_person.py; shown unedited.")
    return save(fig, png)


def detector_examples(out_dir: Path, test_dir: Path = TEST) -> list[Path]:
    csv_path = examples_csv(out_dir / CSV_DIR / "07b_detector_examples.csv", Path(test_dir))
    png = examples_plot(csv_path, out_dir / "07b_detector_examples.png")
    data_sidecar(png, csv_path, GEN, [Path(test_dir) / "metrics.json"])
    return [png]
