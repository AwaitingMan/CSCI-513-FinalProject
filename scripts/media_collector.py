"""Collect presentation media (screenshots, plots, stills, videos) into docs/media/ with captions.

Every item gets a record in docs/media/index.jsonl: id, time, stream, file, source path, source sha256,
caption, context (numbers read from the source, e.g. epoch and mAP50) and kind. docs/media/index.md is a
browsable gallery grouped by stream. Binaries are git-ignored; the two index files are committed.

    python scripts/media_collector.py collect            # one pass
    python scripts/media_collector.py watch --every 600  # keep collecting in the background
    python scripts/media_collector.py add FILE --caption "..." --stream demo [--source PATH]
    python scripts/media_collector.py timelapse          # training-progress frames -> mp4
    python scripts/media_collector.py index              # rebuild index.md only

Items are deduplicated by content hash. A file that changes is collected again under a new timestamp,
so its history stays available for timelapses. Captions are rule-based and say only what the source
path and its numbers show; nothing is invented.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "media"
INDEX = OUT / "index.jsonl"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TRAIN_DIR = REPO / "runs" / "heridal_y11n_t640"

# (glob relative to repo, stream, caption template). {name} {run} {parent} are filled from the path.
SOURCES = [
    ("runs/heridal_y11n_t640/*.jpg", "training", "Detector training (YOLO11n on HERIDAL tiles): Ultralytics {name}"),
    ("runs/heridal_y11n_t640/*.png", "training", "Detector training (YOLO11n on HERIDAL tiles): Ultralytics {name}"),
    ("runs/val_eval/**/*.png", "detector-eval", "Detector evaluation on the HERIDAL val split: {name}"),
    ("runs/val_eval/**/*.jpg", "detector-eval", "Detector evaluation on the HERIDAL val split: {name}"),
    ("runs/test_eval/**/*.png", "detector-eval", "Detector evaluation on the HERIDAL test split (101 photos): {name}"),
    ("runs/test_eval/**/*.jpg", "detector-eval", "Detector evaluation on the HERIDAL test split (101 photos): {name}"),
    ("data/crops/qa_*.png", "perception", "Real HERIDAL crops pasted into the sim (QA sheet): {name}"),
    ("swarm/perception/results/**/*.png", "perception", "Perception output: {name}"),
    ("runs/*/truth/overview.png", "simulator", "Simulator ground-truth overview, run {run} (simulation)"),
    ("runs/*/truth/annotated/*.png", "simulator", "Simulated camera frame with ground truth, run {run} (simulation)"),
    ("runs/integration/**/*.png", "integration", "Detector running inside a sim mission, run {sub}: {parent} frame (simulation)"),
    ("runs/verify/**/*.png", "integration", "Integration check run {run}: {name} (simulation)"),
    ("swarm/coordination/harness_out/*.png", "coordination", "Coordination harness: {name} (simulation)"),
    ("runs/verify_coord_*/**/*.png", "coordination", "Coordination under faults, {run}: {name} (simulation)"),
    ("runs/falsify*/**/*.png", "formal", "Falsification ({run}): {name}"),
    ("results/falsification*.png", "formal", "Falsification result: {name}"),
    ("results/figures/*.png", "figures", "Report figure: {name}"),
    ("results/plots/*.png", "results", "Evaluation-matrix plot: {name} (simulation, held-out seeds)"),
    ("runs/demo/stills/*.png", "demo", "Demo mission still: {name} (simulation)"),
    ("runs/demo/*.mp4", "demo", "Demo mission video: {name} (simulation)"),
    ("docs/slides/preview/*.png", "slides", "Slide preview: {name}"),
    ("runs/check/selftest/*.png", "dashboard", "Run dashboard (self-test, synthetic data): {name}"),
]
# HTML pages to screenshot with headless Chrome: (glob, stream, caption)
HTML_PAGES = [
    ("runs/check/selftest/dashboard.html", "dashboard", "Run dashboard screenshot (self-test on synthetic data, not a reportable result)"),
    ("results/*.html", "dashboard", "Results page screenshot: {name}"),
    ("runs/demo/*.html", "demo", "Demo page screenshot: {name}"),
    ("docs/walkthrough/index.html", "dashboard", "Walkthrough page screenshot"),
]
SKIP_PARTS = {"frames", "_dev", "__pycache__", "media"}
MAX_PER_GLOB = 40  # keep the gallery useful, not a dump of every frame


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index() -> list[dict]:
    if not INDEX.exists():
        return []
    return [json.loads(l) for l in INDEX.read_text().splitlines() if l.strip()]


def append(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(INDEX, "a") as f:
        f.write(json.dumps(rec) + "\n")


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def fill(tpl: str, src: Path) -> str:
    rel = src.relative_to(REPO)
    parts = rel.parts
    run = parts[1] if len(parts) > 2 and parts[0] == "runs" else src.parent.name
    sub = parts[2] if len(parts) > 3 and parts[0] == "runs" else src.parent.name
    return tpl.format(name=src.stem.replace("_", " "), run=run, parent=src.parent.name, sub=sub)


def context_for(src: Path) -> dict:
    """Numbers that sit next to the source: a figure sidecar, or a run's score.json."""
    ctx: dict = {}
    side = src.with_suffix(src.suffix + ".json")
    if side.exists():
        try:
            d = json.loads(side.read_text())
            ctx.update({k: d[k] for k in ("source_csv", "csv_sha256", "static", "caption") if k in d})
        except Exception:
            pass
    for up in (src.parent, src.parent.parent):
        sj = up / "score.json"
        if sj.exists():
            try:
                d = json.loads(sj.read_text())
                ctx["score"] = {k: d[k] for k in d if isinstance(d[k], (int, float, str))}
            except Exception:
                pass
            break
    if TRAIN_DIR in src.parents:
        ctx.update(training_status())
    return ctx


def training_status() -> dict:
    rows = training_rows()
    if not rows:
        return {}
    last = rows[-1]
    return {"epoch": int(float(last["epoch"])), "val_mAP50": round(float(last["metrics/mAP50(B)"]), 4),
            "val_precision": round(float(last["metrics/precision(B)"]), 4),
            "val_recall": round(float(last["metrics/recall(B)"]), 4), "split": "val (HERIDAL tiles)"}


def training_rows() -> list[dict]:
    p = TRAIN_DIR / "results.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def collect_file(src: Path, stream: str, caption: str, seen: set[str], kind: str | None = None,
                 extra: dict | None = None) -> dict | None:
    digest = sha256(src)
    if digest in seen:
        return None
    dest_dir = OUT / stream
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{stamp()}_{src.name}"
    shutil.copy2(src, dest)
    rec = {"id": f"{stream}-{digest[:10]}", "time": now(), "stream": stream,
           "file": str(dest.relative_to(OUT)), "source": str(src.relative_to(REPO)) if REPO in src.parents else str(src),
           "source_sha256": digest, "caption": caption,
           "kind": kind or ("video" if src.suffix == ".mp4" else "image"),
           "context": {**context_for(src), **(extra or {})}}
    append(rec)
    seen.add(digest)
    return rec


def render_training_plot(seen_epochs: set[int]) -> dict | None:
    rows = training_rows()
    if not rows:
        return None
    ep = int(float(rows[-1]["epoch"]))
    if ep in seen_epochs:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e = [int(float(r["epoch"])) for r in rows]
    f = lambda k: [float(r[k]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    ax[0].plot(e, f("metrics/mAP50(B)"), label="mAP50", lw=2)
    ax[0].plot(e, f("metrics/precision(B)"), label="precision", lw=1.2)
    ax[0].plot(e, f("metrics/recall(B)"), label="recall", lw=1.2)
    ax[0].set(xlabel="epoch", ylabel="score (val split, 640 px tiles)", ylim=(0, 1),
              title="Person detector: validation metrics")
    ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)
    for k, lab in (("train/box_loss", "train box"), ("val/box_loss", "val box"),
                   ("train/cls_loss", "train cls"), ("val/cls_loss", "val cls")):
        ax[1].plot(e, f(k), label=lab)
    ax[1].set(xlabel="epoch", ylabel="loss", title="Losses"); ax[1].legend(); ax[1].grid(alpha=.3)
    m = f("metrics/mAP50(B)")[-1]
    fig.suptitle(f"YOLO11n on HERIDAL, epoch {ep}: val mAP50 {m:.3f} (tiles, not the test split)")
    fig.tight_layout()
    tmp = Path(tempfile.mkdtemp()) / f"train_progress_e{ep:03d}.png"
    fig.savefig(tmp); plt.close(fig)
    rec = collect_file(tmp, "training-progress", f"Training progress after epoch {ep}: val mAP50 {m:.3f} "
                       "on 640 px HERIDAL tiles (validation, not the test split)", set(),
                       kind="plot", extra={"epoch": ep, **training_status()})
    shutil.rmtree(tmp.parent, ignore_errors=True)
    return rec


def screenshot_html(page: Path, stream: str, caption: str, seen_src: dict[str, str]) -> dict | None:
    if not Path(CHROME).exists():
        return None
    digest = sha256(page)
    key = f"html:{page}"
    if seen_src.get(key) == digest:
        return None
    tmpd = Path(tempfile.mkdtemp())
    shot = tmpd / f"{page.stem}.png"
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--window-size=1600,1000", "--virtual-time-budget=4000",
                        f"--screenshot={shot}", page.as_uri()],
                       capture_output=True, timeout=60)
    except Exception:
        return None
    if not shot.exists():
        return None
    rec = collect_file(shot, stream, caption, set(), kind="screenshot",
                       extra={"page": str(page.relative_to(REPO)), "page_sha256": digest})
    shutil.rmtree(tmpd, ignore_errors=True)
    return rec


def collect() -> list[dict]:
    idx = load_index()
    seen = {r["source_sha256"] for r in idx}
    seen_epochs = {r["context"].get("epoch") for r in idx if r["stream"] == "training-progress"}
    seen_html = {f"html:{REPO / r['context']['page']}": r["context"]["page_sha256"]
                 for r in idx if r.get("kind") == "screenshot" and "page" in r.get("context", {})}
    new = []
    for pattern, stream, tpl in SOURCES:
        files = sorted(Path(p) for p in glob.glob(str(REPO / pattern), recursive=True))
        files = [p for p in files if p.is_file() and not (SKIP_PARTS & set(p.relative_to(REPO).parts[:-1]))]
        for src in files[:MAX_PER_GLOB]:
            try:
                r = collect_file(src, stream, fill(tpl, src), seen)
            except (OSError, ValueError):
                r = None
            if r:
                new.append(r)
    r = render_training_plot(seen_epochs)
    if r:
        new.append(r)
    for pattern, stream, tpl in HTML_PAGES:
        for page in sorted(Path(p) for p in glob.glob(str(REPO / pattern))):
            r = screenshot_html(page, stream, fill(tpl, page), seen_html)
            if r:
                new.append(r)
    write_md()
    return new


def write_md() -> None:
    idx = load_index()
    by: dict[str, list[dict]] = {}
    for r in idx:
        by.setdefault(r["stream"], []).append(r)
    order = ["training-progress", "training", "detector-eval", "perception", "simulator", "integration",
             "coordination", "formal", "results", "figures", "demo", "dashboard", "slides"]
    streams = [s for s in order if s in by] + sorted(s for s in by if s not in order)
    lines = ["# Presentation media", "",
             f"Collected automatically by `scripts/media_collector.py` ({len(idx)} items, last update {now()}).",
             "Each item lists its source file and the numbers read from it. Simulation results are labelled.",
             "Binaries are git-ignored: regenerate with `python scripts/media_collector.py collect`.", ""]
    lines += ["| Stream | Items |", "|---|---|"] + [f"| [{s}](#{s}) | {len(by[s])} |" for s in streams] + [""]
    for s in streams:
        lines += [f"## {s}", ""]
        for r in sorted(by[s], key=lambda r: r["time"], reverse=True):
            ctx = r.get("context", {})
            nums = ", ".join(f"{k}={v}" for k, v in ctx.items()
                             if k in ("epoch", "val_mAP50", "val_precision", "val_recall"))
            if "score" in ctx:
                nums += (", " if nums else "") + ", ".join(
                    f"{k}={v}" for k, v in ctx["score"].items() if k in ("recall", "precision", "false_victim_rate"))
            view = f"[open video]({r['file']})" if r["kind"] == "video" else f'<img src="{r["file"]}" width="420">'
            lines += [f"**{r['caption']}**  ", f"{r['time']} · source `{r['source']}`" + (f" · {nums}" if nums else ""),
                      "", view, ""]
    (OUT / "index.md").write_text("\n".join(lines) + "\n")


def timelapse(fps: int = 4) -> Path | None:
    frames = sorted((OUT / "training-progress").glob("*train_progress_e*.png"),
                    key=lambda p: int(re.search(r"_e(\d+)", p.name).group(1)))
    if len(frames) < 2:
        print("need at least 2 training-progress frames; have", len(frames))
        return None
    tmpd = Path(tempfile.mkdtemp())
    for i, f in enumerate(frames):
        os.symlink(f, tmpd / f"f{i:04d}.png")
    out = OUT / "training-progress" / "training_timelapse.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmpd / "f%04d.png"),
                    "-vf", "scale=1560:-2,pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(out)], check=True)
    shutil.rmtree(tmpd, ignore_errors=True)
    idx = [r for r in load_index() if r.get("file") != str(out.relative_to(OUT))]
    INDEX.write_text("".join(json.dumps(r) + "\n" for r in idx))
    append({"id": "training-timelapse", "time": now(), "stream": "training-progress",
            "file": str(out.relative_to(OUT)), "source": "docs/media/training-progress/*train_progress_e*.png",
            "source_sha256": sha256(out), "caption": f"Training timelapse over {len(frames)} snapshots "
            "(val mAP50 and losses per epoch)", "kind": "video", "context": training_status()})
    write_md()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    w = sub.add_parser("watch"); w.add_argument("--every", type=int, default=600)
    a = sub.add_parser("add"); a.add_argument("file"); a.add_argument("--caption", required=True)
    a.add_argument("--stream", default="misc"); a.add_argument("--source", default=None)
    sub.add_parser("timelapse"); sub.add_parser("index")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        new = collect()
        print(f"collected {len(new)} new item(s) -> {OUT.relative_to(REPO)}/index.md")
        for r in new:
            print(f"  [{r['stream']}] {r['caption']}")
    elif args.cmd == "watch":
        while True:
            try:
                new = collect()
                print(f"{now()} collected {len(new)} new item(s)", flush=True)
                if any(r["stream"] == "training-progress" for r in new):
                    timelapse()
            except Exception as e:  # keep watching; report and continue
                print(f"{now()} collect failed: {e!r}", flush=True)
            time.sleep(args.every)
    elif args.cmd == "add":
        src = Path(args.file).resolve()
        extra = {"declared_source": args.source} if args.source else None
        r = collect_file(src, args.stream, args.caption, {x["source_sha256"] for x in load_index()}, extra=extra)
        write_md()
        print("added" if r else "already collected", src)
    elif args.cmd == "timelapse":
        out = timelapse()
        print(out or "no timelapse")
    elif args.cmd == "index":
        write_md(); print(OUT / "index.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
