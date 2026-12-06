"""Write results/detector_test.csv from the val and test eval metrics (eval_person.py outputs). Nothing typed by hand.

The threshold is the val best-F1 confidence (runs/val_eval/threshold_choice.json, written before the test eval).
Both rows report precision/recall/F1 at that one threshold; the test row is the reported detector number.

    .venv/bin/python training/detector_csv.py [--val runs/val_eval] [--test runs/test_eval] [--out results/detector_test.csv]

Read in report tags as e.g. <!--num:mean(ap50_voc | split=test)@detector-->0.000
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pr_at(curve: Path, thr: float):
    """precision, recall of the last ranked detection with score >= thr (same rule as eval_person.pr_at)."""
    p = r = 0.0
    with open(curve) as f:
        for row in csv.DictReader(f):
            if float(row["conf"]) >= thr:
                p, r = float(row["precision"]), float(row["recall"])
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="runs/val_eval"); ap.add_argument("--test", default="runs/test_eval")
    ap.add_argument("--out", default="results/detector_test.csv")
    a = ap.parse_args()
    choice = json.loads((ROOT / a.val / "threshold_choice.json").read_text())
    thr = float(choice["score_threshold"])
    vm = json.loads((ROOT / a.val / "metrics.json").read_text())
    if abs(float(vm["best_f1_conf"]) - thr) > 1e-9:
        raise SystemExit(f"threshold_choice {thr} != val best_f1_conf {vm['best_f1_conf']}")
    rows = []
    for split, d in (("val", a.val), ("test", a.test)):
        m = json.loads((ROOT / d / "metrics.json").read_text())
        p, r = pr_at(ROOT / d / "pr_curve.csv", thr)
        if split == "test":
            key = f"precision@{thr}"
            if key not in m or abs(m[key] - round(p, 4)) > 1e-4:
                raise SystemExit(f"test metrics.json has no matching {key} (eval must use --conf-report {thr})")
        w = ROOT / m["weights"]
        rows.append({
            "split": split, "images": m["images"], "gt_boxes": m["gt_boxes"], "detections": m["detections"],
            "mode": m["mode"], "slice": m["slice"], "overlap": m["overlap"], "score_threshold": thr,
            "ap50_voc": m["ap50_voc_allpoint"], "ap50_coco": m["ap50_pycocotools"],
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r > 0 else 0.0,
            "max_recall": m["max_recall"], "sec_per_image_mean": m["sec_per_image_mean"],
            "weights": m["weights"], "weights_sha256": sha256(w) if w.exists() else "",
        })
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
