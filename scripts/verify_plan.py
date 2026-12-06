"""Done-checks for every work stream in docs/FINAL_PLAN.md.

Read-only: it inspects files and runs read-only commands (ffprobe, onnxruntime load, pytest, stats check).
A stream is DONE only when every check in it passes. These are completion checks (artifact exists, is
complete, reproduces), not quality bars: docs/TARGETS.md v2 has no pass/fail thresholds.

    .venv/bin/python scripts/verify_plan.py            # all streams, skips the slow pytest/make check
    .venv/bin/python scripts/verify_plan.py --full     # also runs the full test suite and make check
    .venv/bin/python scripts/verify_plan.py S4 S6      # selected streams
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
FULL = "--full" in sys.argv


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jload(p: Path):
    return json.loads(p.read_text())


def rows(p: Path) -> list[dict]:
    with p.open() as f:
        return list(csv.DictReader(f))


def run(cmd: list[str], timeout=900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


class Check:
    def __init__(self):
        self.items: list[tuple[bool, str]] = []

    def ok(self, cond: bool, msg: str):
        self.items.append((bool(cond), msg))
        return bool(cond)

    def need(self, p: Path, msg: str | None = None) -> bool:
        return self.ok(p.exists(), msg or f"exists: {p.relative_to(ROOT)}")


# ---------------------------------------------------------------- streams

def s1_integration(c: Check):
    """Detector connected to sim missions; scored; deterministic."""
    a, b = ROOT / "runs/verify/integ_a", ROOT / "runs/verify/integ_b"
    keys = {"recall", "precision", "false_victim_rate", "matched", "n_true", "n_reported", "geotag_err_median_m"}
    for d in (a, b):
        if not c.need(d / "score.json"):
            return
    s = jload(a / "score.json")
    c.ok(keys <= set(s), f"score.json has keys {sorted(keys)}")
    c.ok(s.get("n_true", 0) > 0, "score.json n_true > 0 (truth victims present)")
    if c.need(a / "detections.jsonl"):
        scouts = {json.loads(l)["scout_id"] for l in (a / "detections.jsonl").open()}
        c.ok({"s0", "s1", "s2"} <= scouts, f"detections.jsonl has frames from s0, s1, s2 (got {sorted(scouts)})")
    c.need(a / "tags.jsonl")
    c.ok(sha(a / "trace.csv") == sha(b / "trace.csv"), "trace.csv identical across two runs")
    c.ok(sha(a / "score.json") == sha(b / "score.json"), "score.json identical across two runs")


def s2_demo(c: Check):
    """make demo writes a 1080p H.264 clip of 60-120 s plus stills."""
    v = ROOT / "runs/demo/demo.mp4"
    if not c.need(v):
        return
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height:format=duration", "-of", "json", str(v)])
    info = json.loads(r.stdout or "{}")
    st = (info.get("streams") or [{}])[0]
    dur = float(info.get("format", {}).get("duration", 0))
    c.ok(st.get("codec_name") == "h264", f"codec h264 (got {st.get('codec_name')})")
    c.ok((st.get("width"), st.get("height")) == (1920, 1080), f"1920x1080 (got {st.get('width')}x{st.get('height')})")
    c.ok(60 <= dur <= 120, f"duration 60-120 s (got {dur:.1f})")
    stills = list((ROOT / "runs/demo/stills").glob("*.png"))
    c.ok(len(stills) >= 3, f">= 3 stills in runs/demo/stills (got {len(stills)})")
    if (ROOT / "runs/demo/detections.jsonl").exists():
        c.ok(True, "demo run used the detector (detections.jsonl present)")
    else:
        c.ok(False, "demo run used the detector (detections.jsonl present)")


def s3_falsification(c: Check):
    """Real-sim falsification: TPE and random, 200 sims x 3 campaigns per spec, summary with diagnoses."""
    p = ROOT / "results/falsification.csv"
    if not c.need(p):
        return
    rs = rows(p)
    specs = sorted({r["spec"] for r in rs})
    c.ok(len(specs) >= 1, f"specs in CSV: {specs}")
    for sp in specs:
        ms = {r["method"] for r in rs if r["spec"] == sp}
        c.ok({"tpe", "random"} <= {m.lower().replace("uniformrandom", "random") for m in ms},
             f"{sp}: both TPE and random present")
    c.ok(all(int(r["budget"]) == 200 for r in rs), "budget 200 in every row")
    c.ok(all(int(r["n_campaigns"]) == 3 for r in rs), "3 campaigns in every row")
    c.ok("sim_adapter" in p.with_name("falsification_summary.md").read_text() if
         p.with_name("falsification_summary.md").exists() else False,
         "falsification_summary.md exists and names the real-sim adapter (not the toy model)")
    falsified = sorted({r["spec"] for r in rs if int(r["n_falsified"]) > 0})
    summ = p.with_name("falsification_summary.md")
    if summ.exists():
        t = summ.read_text()
        c.ok(all(s in t for s in falsified), f"summary has a diagnosis for each falsified spec {falsified}")


def s4_detector(c: Check):
    """Training finished; threshold from val; scored once on the 101 test photos; ONNX export loads."""
    run_dir = ROOT / "runs/heridal_y11n_t640"
    c.need(run_dir / "weights/best.pt")
    log = ROOT / "runs/heridal_y11n_t640.log"
    c.ok(log.exists() and "Results saved" in log.read_text(errors="ignore"), "training log ends with 'Results saved'")
    val, test = ROOT / "runs/val_eval/metrics.json", ROOT / "runs/test_eval/metrics.json"
    if c.need(val) and c.need(test):
        v, t = jload(val), jload(test)
        c.ok(t.get("images") == 101, f"test eval on 101 images (got {t.get('images')})")
        conf = v.get("best_f1_conf")
        c.ok(any(k == f"precision@{conf}" for k in t), f"test threshold = val best-F1 conf {conf}")
        c.ok("ap50_voc_allpoint" in t, "test AP50 recorded")
    onnx = ROOT / "data/weights/heridal_y11n_640.onnx"
    if c.need(onnx):
        # fixed (1,3,640,640) or dynamic export: either way it must run on one 640x640 tile and give (1, 4+nc, N)
        r = run([PY, "-c", "import numpy as np,onnxruntime as o,sys;s=o.InferenceSession(sys.argv[1]);"
                 "i=s.get_inputs()[0];y=s.run(None,{i.name:np.zeros((1,3,640,640),np.float32)})[0];"
                 "print(i.shape,y.shape)", str(onnx)])
        c.ok(r.returncode == 0 and "(1, 5," in r.stdout,
             f"ONNX runs in onnxruntime on a 640x640 tile: {r.stdout.strip() or r.stderr.strip()[-200:]}")


def s5_freeze(c: Check):
    """Sim perception settings chosen on tuning seeds, calibration fitted, config frozen."""
    cfg = tomllib.loads((ROOT / "swarm/experiments/config.toml").read_text())
    c.ok(cfg.get("frozen") is True and cfg.get("frozen_on"), "config.toml frozen = true with frozen_on date")
    per = cfg.get("perception", {})
    for k in ("det_mode", "sprite_mode", "model", "model_sha256", "score_thr", "camera_hz"):
        c.ok(k in per, f"[perception].{k} recorded")
    if "model" in per and (ROOT / per["model"]).exists():
        c.ok(sha(ROOT / per["model"]) == per.get("model_sha256"), "model_sha256 matches the model file")
    tun = set(cfg["seeds"]["tuning"])
    for name in ("confidence_model.json", "sensor_model.json"):
        p = ROOT / "swarm/experiments/fitted" / name
        if c.need(p):
            d = jload(p)
            c.ok(set(d.get("seeds", [])) <= tun and d.get("seeds"), f"{name}: fitted on tuning seeds only")
            c.ok("PLACEHOLDER" not in json.dumps(d), f"{name}: not placeholder defaults")


def s6_eval(c: Check):
    """T_max from tuning seeds; one results row per held-out run; plots."""
    cfg = tomllib.loads((ROOT / "swarm/experiments/config.toml").read_text())
    tm = ROOT / cfg["calibration"]["t_max_file"]
    if c.need(tm):
        tmx = jload(tm).get("t_max", {})
        c.ok(all((tmx.get(m) or {}).get("t_max_s") for m in cfg["matrix"]["map_sizes"]),
             f"t_max.json has a calibrated t_max_s for every map size {sorted(tmx)}")
    p = ROOT / "results/matrix.csv"
    if not c.need(p):
        return
    rs = rows(p)
    want = len(cfg["matrix"]["map_sizes"]) * len(cfg["matrix"]["failure_levels"]) * len(cfg["seeds"]["held_out"])
    c.ok(len(rs) == want, f"matrix.csv has {want} rows (got {len(rs)})")
    held = {str(s) for s in cfg["seeds"]["held_out"]}
    c.ok(all(r.get("seed") in held for r in rs), "every row is a held-out seed")
    for col in ("victim_recall", "victim_precision"):  # names written by swarm/experiments/metrics.py
        c.ok(all(r.get(col, "").lower() not in ("", "nan") for r in rs), f"column {col} filled in every row")
    c.ok(len(list((ROOT / "results/plots").glob("*.png"))) >= 1, "results/plots has plots")


def s7_figures(c: Check):
    """Every figure is generated from a current CSV (sidecar hash matches)."""
    figs = sorted((ROOT / "results/figures").glob("*.png"))
    c.ok(len(figs) >= 6, f">= 6 figures in results/figures (got {len(figs)})")
    for f in figs:
        side = f.with_suffix(f.suffix + ".json")
        if not side.exists():
            c.ok(False, f"{f.name}: sidecar .json")
            continue
        d = jload(side)
        if d.get("static"):
            c.ok(True, f"{f.name}: static diagram (declared)")
            continue
        # same sidecar format as swarm.experiments.plots / stats_check: source_csv + csv_sha256
        src = d.get("source_csv")
        c.ok(bool(src) and (ROOT / src).exists() and sha(ROOT / src) == d.get("csv_sha256"),
             f"{f.name}: source CSV hash matches ({src})")


def s8_slides(c: Check):
    """Deck and talk outline follow the rubric's five sections and explain formal reasoning."""
    out = ROOT / "docs/slides/outline.md"
    deck = ROOT / "docs/slides/deck.pptx"
    c.need(deck)
    if c.need(out):
        t = out.read_text().lower()
        for s in ("motivation", "problem definition", "solution approach", "results", "challenges",
                  "formal reasoning", "novelty"):
            c.ok(s in t, f"outline covers '{s}'")


def s9_report(c: Check):
    """Report on the course template, every number checked against the CSVs."""
    p = ROOT / "docs/report/report.md"
    if not c.need(p):
        return
    t = p.read_text()
    for h in ("Abstract", "1. Introduction", "2. Background", "3. Solution Overview", "4. Methods",
              "5. Implementation", "6. Experimental Results", "7. Conclusion", "References"):
        c.ok(h.lower() in t.lower(), f"section '{h}'")
    c.ok("ai" in t.lower() and "declaration" in t.lower(), "AI-use declaration present")
    c.ok("<!--num:" in t, "numbers are tagged for the stats check")
    r = run(["make", "-o", "test", "report-check"])
    c.ok(r.returncode == 0, "make report-check passes (numbers match CSVs)")


def s10_whole(c: Check):
    """Everything runs from the Makefile on this Mac."""
    if not FULL:
        c.ok(False, "skipped: rerun with --full to run the test suite and make check")
        return
    r = run([PY, "-m", "pytest", "-q", "-p", "no:warnings", "swarm/tests"], timeout=1800)
    c.ok(r.returncode == 0, f"full test suite: {r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]}")
    r = run(["make", "check"], timeout=1800)
    c.ok(r.returncode == 0, "make check exits 0")


STREAMS = {
    "S1": ("Integration: detector in sim missions", s1_integration),
    "S2": ("Demo video", s2_demo),
    "S3": ("Real-sim falsification", s3_falsification),
    "S4": ("Detector trained and scored", s4_detector),
    "S5": ("Perception settings frozen", s5_freeze),
    "S6": ("Evaluation matrix", s6_eval),
    "S7": ("Figures", s7_figures),
    "S8": ("Slides and talk outline", s8_slides),
    "S9": ("Report", s9_report),
    "S10": ("Whole system (tests, make check)", s10_whole),
}


def main():
    pick = [a for a in sys.argv[1:] if a in STREAMS] or list(STREAMS)
    summary = []
    for sid in pick:
        name, fn = STREAMS[sid]
        c = Check()
        try:
            fn(c)
        except Exception as e:  # a crash in a check is a failed check, never a pass
            c.ok(False, f"check crashed: {type(e).__name__}: {e}")
        done = bool(c.items) and all(ok for ok, _ in c.items)
        summary.append((sid, name, done))
        print(f"\n{sid} {name}: {'DONE' if done else 'NOT DONE'}")
        for ok, msg in c.items:
            print(f"   [{'x' if ok else ' '}] {msg}")
    print("\nSummary: " + "  ".join(f"{s}={'DONE' if d else '--'}" for s, _, d in summary))
    sys.exit(0 if all(d for *_, d in summary) else 1)


if __name__ == "__main__":
    main()
