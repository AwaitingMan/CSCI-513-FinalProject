"""Geotag figures (5a, 5b). SIMULATION.

5a: Monte Carlo consistency of the first-order geotag covariance. The per-trial samples are regenerated with the
    exact loop of `swarm.perception.bench geotag-mc` (same seed, same functions); the summary must equal
    swarm/perception/results/geotag_mc.json, and the CSV records whether it does.
5b: measured single-sighting geotag error in full simulator runs (tags.jsonl vs truth), attributed with the rule of
    swarm.experiments.score (nearest true object must be a victim within the gate), with the Monte Carlo as reference.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from swarm.figures.common import (CSV_DIR, C, ROOT, SLIDE, Skip, data_sidecar, footer, jload, read_csv, rel, save,
                                  style, write_csv)

GEN = "swarm.figures.geotag"
MC_JSON = ROOT / "swarm/perception/results/geotag_mc.json"
CHI2_95, CHI2_99 = 5.991464547107979, 9.210340371976184
QUANTILES = np.round(np.linspace(0.0025, 0.9975, 400), 6)
GATE_FACTOR = 2.0          # swarm.experiments.score.GEOTAG_GATE_FACTOR (gate = 2 x match radius)


@lru_cache(maxsize=4)
def mc_trials(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(errors_m, d2) per trial; the loop of swarm.perception.bench.cmd_geotag_mc, unchanged."""
    from swarm.interfaces import CameraSpec, NoiseProfile
    from swarm.perception.geotag import GeotagNoise, geotag_covariance, mahalanobis2, pixel_to_ground
    rng = np.random.default_rng(seed)
    cam = CameraSpec()
    noise = GeotagNoise.from_profile(NoiseProfile())
    h = cam.survey_alt_m
    D = math.radians
    errs, d2s = [], []
    for _ in range(n):
        Cp = np.array([0.0, 0.0, h])
        roll, pitch, yaw = rng.normal(0, D(3)), rng.normal(0, D(3)), rng.uniform(-math.pi, math.pi)
        uv_true = np.array([rng.uniform(0, cam.width_px), rng.uniform(0, cam.height_px)])
        P_true = pixel_to_ground(uv_true, Cp, roll, pitch, yaw, cam)[0]
        v = noise.speed_mps * np.array([math.cos(yaw), math.sin(yaw)])
        dt = rng.normal(0, noise.sigma_t_s)
        Ce = Cp + np.r_[rng.normal(0, noise.sigma_xy_m, 2) + v * dt, rng.normal(0, noise.sigma_z_m)]
        re, pe = roll + rng.normal(0, noise.sigma_rp_rad), pitch + rng.normal(0, noise.sigma_rp_rad)
        ye = yaw + rng.normal(0, noise.sigma_yaw_rad)
        uv = uv_true + rng.normal(0, noise.sigma_px, 2)
        z = pixel_to_ground(uv, Ce, re, pe, ye, cam)[0]
        S = geotag_covariance(uv, Ce, re, pe, ye, cam, noise, velocity_xy=v)
        e = (z - P_true)[None]
        errs.append(float(np.linalg.norm(e)))
        d2s.append(float(mahalanobis2(e, S)[0]))
    return np.array(errs), np.array(d2s)


def _mc_rows(mc_json: Path) -> list[tuple]:
    if not Path(mc_json).exists():
        raise Skip(f"geotag Monte Carlo figure: {mc_json} missing (run `python -m swarm.perception.bench geotag-mc`)")
    ref = jload(mc_json)
    errs, d2 = mc_trials(int(ref["n_trials"]), int(ref["seed"]))
    summ = {"n_trials": len(errs), "seed": int(ref["seed"]),
            "frac_inside_95_ellipse": float(np.mean(d2 <= CHI2_95)),
            "frac_inside_99_gate": float(np.mean(d2 <= CHI2_99)), "mean_nees": float(d2.mean()),
            "median_error_m": float(np.median(errs)), "p90_error_m": float(np.percentile(errs, 90))}
    same = all(abs(summ[k] - float(ref[k])) <= 1e-12 * max(1.0, abs(float(ref[k]))) for k in summ)
    rows = [("mc_summary", None, None, None, k, v) for k, v in summ.items()]
    rows.append(("mc_summary", None, None, None, "reproduces_geotag_mc_json", int(same)))
    qe, qd = np.quantile(errs, QUANTILES), np.quantile(d2, QUANTILES)
    rows += [("mc_quantile", float(p), float(e), float(d), "", None) for p, e, d in zip(QUANTILES, qe, qd)]
    return rows


HEADER = ["kind", "p", "err_m", "d2", "name", "value"]


def mc_csv(csv_path: Path, mc_json: Path = MC_JSON) -> Path:
    return write_csv(csv_path, HEADER, _mc_rows(mc_json))


def _chi2_cdf(x):
    return 1.0 - np.exp(-np.asarray(x) / 2.0)


def mc_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    S = {r["name"]: float(r["value"]) for r in rows if r["kind"] == "mc_summary"}
    q = [r for r in rows if r["kind"] == "mc_quantile"]
    p = np.array([float(r["p"]) for r in q])
    e = np.array([float(r["err_m"]) for r in q])
    d = np.array([float(r["d2"]) for r in q])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=SLIDE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.17, wspace=0.25)
    verdict = "match" if abs(S["frac_inside_95_ellipse"] - 0.95) <= 0.01 else "do NOT match"
    fig.suptitle(f"Geotag uncertainty model: predicted ellipses {verdict} the errors (Monte Carlo)", y=0.975)
    fig.text(0.5, 0.885, f"SIMULATION: {int(S['n_trials']):,} random single looks at 40 m with consumer-grade sensor "
             "noise; predicted covariance from first-order propagation", ha="center", fontsize=15, color="#333333")
    x = np.linspace(0, 14, 300)
    a1.plot(x, 100 * _chi2_cdf(x), color=C["black"], lw=2.2, ls="--", label="ideal: χ² with 2 dof")
    a1.plot(d, 100 * p, color=C["blue"], lw=3.0, label="Monte Carlo")
    for thr, frac, ideal, lab in ((CHI2_95, S["frac_inside_95_ellipse"], 95, "95 % ellipse"),
                                  (CHI2_99, S["frac_inside_99_gate"], 99, "99 % gate")):
        a1.axvline(thr, color=C["grey"], lw=1.2, ls=":")
        a1.plot([thr], [100 * frac], "o", ms=10, color=C["red"], zorder=4)
        a1.text(thr + 0.25, 100 * frac - (8 if ideal == 99 else 22), f"{lab}: {100 * frac:.1f} %\n(ideal {ideal} %)",
                va="top", ha="left", fontsize=15)
    a1.set_xlim(0, 14)
    a1.set_ylim(0, 102)
    a1.set_xlabel("squared Mahalanobis error d² = eᵀ Σ⁻¹ e")
    a1.set_ylabel("share of looks with smaller d² [%]")
    a1.set_title(f"Consistency (mean d² = {S['mean_nees']:.2f}, ideal 2)", loc="left", fontsize=18)
    a1.legend(loc="lower right")
    a2.plot(e, 100 * p, color=C["blue"], lw=3.0)
    for val, lab in ((S["median_error_m"], "median"), (S["p90_error_m"], "90th pct")):
        a2.axvline(val, color=C["grey"], lw=1.2, ls=":")
        a2.text(val + 0.12, 8 if lab == "median" else 30, f"{lab}\n{val:.2f} m", fontsize=15)
    a2.set_xlim(0, float(np.quantile(e, 0.99)) * 1.05 if len(e) else 10)
    a2.set_ylim(0, 102)
    a2.set_xlabel("horizontal geotag error [m]")
    a2.set_ylabel("share of looks with smaller error [%]")
    a2.set_title("Error size, one look (before fusion)", loc="left", fontsize=18)
    ok = "reproduces" if S.get("reproduces_geotag_mc_json") == 1 else "DOES NOT reproduce"
    footer(fig, f"SIMULATION. Samples regenerated with the loop of swarm.perception.bench geotag-mc "
                f"(seed {int(S['seed'])}); {ok} swarm/perception/results/geotag_mc.json.")
    return save(fig, png)


def geotag_mc(out_dir: Path, mc_json: Path = MC_JSON) -> list[Path]:
    csv_path = mc_csv(out_dir / CSV_DIR / "05a_geotag_mc.csv", mc_json)
    png = mc_plot(csv_path, out_dir / "05a_geotag_mc.png")
    data_sidecar(png, csv_path, GEN, [Path(mc_json)])
    return [png]


# ---------------------------------------------------------------- 5b: measured in full simulator runs

def _real_detector(d: Path) -> bool:
    p = jload(d / "score.json").get("perception") or {}
    return p.get("perception") == "onnx" and bool(p.get("frames_mode"))


def find_sim_runs(matrix_csv: Path = ROOT / "results/matrix.csv", runs_root: Path = ROOT / "runs") -> tuple[list[Path], str]:
    """Which runs feed 5b, in this fixed order (the first that yields runs wins):
    1. the evaluation matrix (results/matrix.csv rows), once it exists;
    2. the S1 integration verification run runs/verify/integ_a (integ_b is its determinism copy);
    3. runs/integration/* that used the real detector on rendered frames.
    Runs made with the stand-in sensor detector (perception = "sensor") never count: no image, no geotag from pixels.
    """
    def ok(d: Path) -> bool:
        return all((d / f).exists() for f in ("tags.jsonl", "truth/ground_truth.json", "meta.json", "score.json"))
    if Path(matrix_csv).exists():
        dirs = []
        for r in read_csv(Path(matrix_csv)):
            d = Path(r.get("robustness_json", "")).parent
            d = d if d.is_absolute() else ROOT / d
            if not ok(d):
                d = runs_root / "matrix" / r["run_id"]
            if ok(d) and _real_detector(d):
                dirs.append(d)
        if dirs:
            return dirs, "evaluation-matrix runs"
    v = runs_root / "verify" / "integ_a"
    if ok(v) and _real_detector(v):
        return [v], "S1 integration run (development, not held-out)"
    dirs, seen = [], set()
    for d in sorted(p for p in (runs_root / "integration").glob("*") if p.is_dir()):
        if not (ok(d) and _real_detector(d)):
            continue
        h = hashlib.sha256((d / "tags.jsonl").read_bytes()).hexdigest()
        if h not in seen:                                               # determinism re-runs: count once
            seen.add(h)
            dirs.append(d)
    return dirs, "integration runs (development, not held-out)"


def tag_errors(run: Path) -> tuple[list[tuple[float, float]], dict]:
    """(error_m, d2) per sent tag whose nearest true object is a victim within the gate (score.py rule)."""
    truth = jload(run / "truth" / "ground_truth.json")
    V = np.array([[v["x"], v["y"]] for v in truth["victims"]], float).reshape(-1, 2)
    D = np.array([[v["x"], v["y"]] for v in truth.get("distractors", [])], float).reshape(-1, 2)
    meta = jload(run / "meta.json")
    radius = float(meta["config"].get("victim_match_radius_m", 5.0))
    gate = GATE_FACTOR * radius
    out = []
    for line in (run / "tags.jsonl").open():
        r = json.loads(line)
        if r.get("kind") != "tag" or r.get("n_sends", 0) <= 0:
            continue
        g = r["tag"]
        z = np.array([g["est_x"], g["est_y"]])
        dv = np.hypot(*(V - z).T) if len(V) else np.array([math.inf])
        dd = float(np.min(np.hypot(*(D - z).T))) if len(D) else math.inf
        k = int(np.argmin(dv))
        if dv[k] <= gate and dv[k] <= dd:
            e = z - V[k]
            S = np.array([[g["cov_xx"], g["cov_xy"]], [g["cov_xy"], g["cov_yy"]]])
            out.append((float(dv[k]), float(e @ np.linalg.solve(S, e))))
    cfg = meta["config"]
    sc = jload(run / "score.json")
    info = {"seed": cfg.get("seed"), "map_size": cfg.get("map_size"), "fault_level": cfg.get("faults", {}).get("level"),
            "score_median_m": sc.get("geotag_err_median_m"), "model": (sc.get("perception") or {}).get("model")}
    return out, info


def measured_csv(csv_path: Path, runs: list[Path], label: str, mc_json: Path = MC_JSON) -> Path:
    if not runs:
        raise Skip("measured geotag figure: no simulator run with tags.jsonl + truth + score.json under runs/ yet")
    rows = [("meta", None, None, None, "source", label)]
    n_total = 0
    for run in runs:
        errs, info = tag_errors(run)
        n_total += len(errs)
        mine = float(np.median([e for e, _ in errs])) if errs else None
        sm = info["score_median_m"]
        agree = int(mine is not None and sm is not None and abs(round(mine, 4) - float(sm)) <= 1e-4)
        rows.append(("run", None, None, None, rel(run),
                     f"seed={info['seed']};map={info['map_size']};fault={info['fault_level']};n={len(errs)};"
                     f"median_m={mine if mine is None else round(mine, 4)};score_json_median_m={sm};agrees={agree};"
                     f"model={info['model']}"))
        rows += [("sample", None, e, d, rel(run), None) for e, d in errs]
    if n_total == 0:
        raise Skip("measured geotag figure: runs found, but none has a victim-attributed tag")
    rows += [r for r in _mc_rows(mc_json) if r[0] == "mc_quantile"]
    return write_csv(csv_path, HEADER, rows)


def measured_plot(csv_path: Path, png: Path) -> Path:
    style()
    rows = read_csv(csv_path)
    source = next(r["value"] for r in rows if r["kind"] == "meta")
    runs = [r for r in rows if r["kind"] == "run"]
    smp = [r for r in rows if r["kind"] == "sample"]
    e = np.sort([float(r["err_m"]) for r in smp])
    d = np.sort([float(r["d2"]) for r in smp])
    pe = (np.arange(1, len(e) + 1)) / len(e)
    q = [r for r in rows if r["kind"] == "mc_quantile"]
    qp = np.array([float(r["p"]) for r in q])
    qe = np.array([float(r["err_m"]) for r in q])
    qd = np.array([float(r["d2"]) for r in q])
    in95 = float(np.mean(d <= CHI2_95))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=SLIDE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.19, wspace=0.25)
    fig.suptitle("Geotag error of single looks in full simulated missions", y=0.975)
    fig.text(0.5, 0.885, f"SIMULATION: {len(e)} tags attributed to a true victim, {len(runs)} run(s), {source}; "
             "detector boxes + estimated pose", ha="center", fontsize=15, color="#333333")
    a1.step(e, 100 * pe, where="post", color=C["red"], lw=3.0, label=f"measured in missions (n = {len(e)})")
    if len(qe):
        a1.plot(qe, 100 * qp, color=C["blue"], lw=2.2, ls="--", label="Monte Carlo prediction")
    me = float(np.median(e))
    a1.axvline(me, color=C["red"], lw=1.2, ls=":")
    a1.text(me + 0.15, 52, f"median\n{me:.2f} m", color=C["red"], fontsize=15, va="top")
    a1.set_xlim(0, max(float(e.max()), float(qe.max()) if len(qe) else 0) * 1.03)
    a1.set_ylim(0, 102)
    a1.set_xlabel("horizontal geotag error [m]")
    a1.set_ylabel("share of tags with smaller error [%]")
    a1.set_title("Error size", loc="left", fontsize=18)
    a1.legend(loc="lower right")
    x = np.linspace(0, max(14.0, float(np.quantile(d, 0.9)) * 1.1), 300)
    a2.plot(x, 100 * _chi2_cdf(x), color=C["black"], lw=2.2, ls="--", label="ideal: χ² with 2 dof")
    if len(qd):
        a2.plot(qd, 100 * qp, color=C["blue"], lw=2.2, ls="--", alpha=0.6, label="Monte Carlo")
    a2.step(d, 100 * pe, where="post", color=C["red"], lw=3.0, label="measured in missions")
    a2.axvline(CHI2_95, color=C["grey"], lw=1.2, ls=":")
    a2.plot([CHI2_95], [100 * in95], "o", ms=10, color=C["red"], zorder=4)
    a2.text(CHI2_95 + 0.3, 100 * in95 - 4, f"inside predicted 95 % ellipse:\n{100 * in95:.1f} % (ideal 95 %)",
            va="top", fontsize=15)
    a2.set_xlim(0, x[-1])
    a2.set_ylim(0, 102)
    a2.set_xlabel("squared Mahalanobis error d²")
    a2.set_ylabel("share of tags with smaller d² [%]")
    a2.set_title("Is the reported covariance honest?", loc="left", fontsize=18)
    a2.legend(loc="lower right")
    agree = all("agrees=1" in r["value"] for r in runs)
    models = sorted({kv.split("=", 1)[1] for r in runs for kv in r["value"].split(";") if kv.startswith("model=")})
    footer(fig, "SIMULATION. Tags as sent (tags.jsonl); a tag counts if its nearest true object is a victim within "
                "2 x match radius (swarm.experiments.score rule)\n"
                f"Runs: {', '.join(r['name'] for r in runs)}. Median per run "
                f"{'matches' if agree else 'DOES NOT match'} score.json. Detector: {', '.join(models)}.")
    return save(fig, png)


def geotag_measured(out_dir: Path, runs: list[Path] | None = None, label: str | None = None,
                    mc_json: Path = MC_JSON) -> list[Path]:
    if runs is None:
        runs, label = find_sim_runs()
    csv_path = measured_csv(out_dir / CSV_DIR / "05b_geotag_measured.csv", runs, label or "", mc_json)
    png = measured_plot(csv_path, out_dir / "05b_geotag_measured.png")
    inputs = [Path(mc_json)] + [p for r in runs for p in (r / "tags.jsonl", r / "truth/ground_truth.json",
                                                         r / "score.json")]
    data_sidecar(png, csv_path, GEN, inputs)
    return [png]
