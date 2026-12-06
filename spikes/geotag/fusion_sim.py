"""3-scout survey -> per-scout look tracklets -> coordinator association + fusion + log-odds confidence
+ confirmation revisits. Compares against naive merging baselines. Tuning seeds fit calibration;
reported numbers come from held-out seeds only."""
import json, sys, os
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logit, expit
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geotag_core import Intrinsics, pixel_to_ground, ground_to_pixel, geotag_covariance
from noise_profiles import PROFILES

I = Intrinsics()
D = np.radians
GATE = 9.21            # chi2(2 dof) 99 %
AREA = 240.0
N_VICTIMS, N_DECOYS = 10, 5
SURVEY_H, CONFIRM_H, SPEED, FPS = 40.0, 25.0, 5.0, 1.0
TAU_GPS = 60.0         # s, GPS error correlation time (assumption, see report)
TAU_LO, TAU_HI, REPORT = 0.15, 0.85, 0.5
COV_INFLATE = float(os.environ.get("COV_INFLATE", "1.0"))   # coordinator-side tag covariance inflation
EVAL = tuple(int(v) for v in os.environ.get("EVAL_SEEDS", "100-139").split("-"))
TAG = os.environ.get("TAG", "")
CONF_WEIGHT = os.environ.get("CONF_WEIGHT", "0") == "1"   # position update uses R / p_look (down-weights likely-false looks)
MATCH_R = 5.0          # m, scoring gate (proposal; must be fixed by the team before evaluation)

# ---- detector model: ASSUMED placeholders, to be replaced by the perception agent's measured values
def p_detect(h):
    return float(np.clip(0.95 - 0.004 * (h - 20.0), 0.5, 0.95))       # victims
P_DECOY, CLUTTER_RATE = 0.35, 0.05
SCORE_TP, SCORE_DECOY, SCORE_CLUTTER = (6, 2), (3, 3), (2, 5)          # Beta(a,b)


def make_world(rng):
    pts = []
    while len(pts) < N_VICTIMS:
        p = rng.uniform(5, AREA - 5, 2)
        if all(np.linalg.norm(p - q) > 3.0 for q in pts):
            pts.append(p)
    dec = []
    while len(dec) < N_DECOYS:
        p = rng.uniform(5, AREA - 5, 2)
        if all(np.linalg.norm(p - q) > 10.0 for q in pts + dec):
            dec.append(p)
    return np.array(pts), np.array(dec)


def path_samples(waypoints, speed, fps):
    out = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        L = np.linalg.norm(b - a); n = max(1, int(L / (speed / fps)))
        yaw = np.arctan2(b[1] - a[1], b[0] - a[0])
        for k in range(n):
            out.append((*(a + (b - a) * k / n), yaw))
    return out


def lawnmower(x0, x1, h):
    lanes = np.linspace(x0 + 22, x1 - 22, 3)
    wps = []
    for i, x in enumerate(lanes):
        ys = (5.0, AREA - 5.0) if i % 2 == 0 else (AREA - 5.0, 5.0)
        wps += [np.array([x, ys[0]]), np.array([x, ys[1]])]
    return wps


class Scout:
    def __init__(self, sid, prof, rng):
        self.sid, self.prof, self.rng = sid, prof, rng
        self.gps_b = rng.normal(0, prof["sigma_xy"], 2)
        self.yaw_bias = rng.normal(0, prof["sigma_yaw"] / np.sqrt(2))
        self.tracklets, self.tags = [], []
        self.raw = []           # frame-level detections (for baselines and frame-level error)

    def step_gps(self, dt):
        a = np.exp(-dt / TAU_GPS)
        self.gps_b = a * self.gps_b + np.sqrt(1 - a * a) * self.prof["sigma_xy"] * self.rng.normal(size=2)

    def frame(self, t, x, y, yaw, h, victims, decoys, look_id):
        P, rng = self.prof, self.rng
        roll, pitch = D(rng.normal(0, 3)), D(rng.normal(0, 3))           # true wobble
        C = np.array([x, y, h])
        # estimated pose
        Ce = C + np.r_[self.gps_b + rng.normal(0, 0.1, 2), rng.normal(0, P["sigma_z"])]
        re, pe = roll + rng.normal(0, P["sigma_rp"]), pitch + rng.normal(0, P["sigma_rp"])
        ye = yaw + self.yaw_bias + rng.normal(0, P["sigma_yaw"] / np.sqrt(2))
        dets = []
        for kind, pts, pd, sc in (("victim", victims, p_detect(h), SCORE_TP), ("decoy", decoys, P_DECOY, SCORE_DECOY)):
            uv, ok = ground_to_pixel(np.c_[pts, np.zeros(len(pts))], C, roll, pitch, yaw, I)
            ok &= (uv[:, 0] > 20) & (uv[:, 0] < I.width - 20) & (uv[:, 1] > 20) & (uv[:, 1] < I.height - 20)
            for i in np.where(ok)[0]:
                if rng.random() < pd:
                    dets.append((kind, i, uv[i] + rng.normal(0, P["sigma_px"], 2), rng.beta(*sc)))
        for _ in range(rng.poisson(CLUTTER_RATE)):
            dets.append(("clutter", -1, np.r_[rng.uniform(0, I.width), rng.uniform(0, I.height)], rng.beta(*SCORE_CLUTTER)))
        # geotag every detection (pixel + ESTIMATED pose + camera model; never truth)
        sig_rest = dict(P, sigma_xy=0.0)
        obs = []
        for kind, idx, uv, s in dets:
            g = pixel_to_ground(uv, Ce, re, pe, ye, I)[0]
            if np.any(np.isnan(g)):
                continue
            Rr = geotag_covariance(uv, Ce, re, pe, ye, I, sig_rest)       # non-GPS part
            obs.append(dict(z=g, Rr=Rr, s=s, kind=kind, idx=idx))
            self.raw.append(dict(t=t, z=g, s=s, kind=kind, idx=idx, sid=self.sid))
        self._update_tracklets(t, obs, Ce, re, pe, ye, look_id)

    def _update_tracklets(self, t, obs, Ce, re, pe, ye, look_id):
        act = [k for k in self.tracklets if not k["closed"]]
        # count "in view" for active tracklets (for hit ratio)
        if act:
            uv, ok = ground_to_pixel(np.c_[[k["x"] for k in act], np.zeros(len(act))], Ce, re, pe, ye, I)
            for k, o in zip(act, ok):
                k["n_view"] += int(o)
        if act and obs:
            cost = np.full((len(act), len(obs)), 1e6)
            for i, k in enumerate(act):
                for j, o in enumerate(obs):
                    d = o["z"] - k["x"]
                    d2 = d @ np.linalg.solve(k["P"] + o["Rr"], d)
                    if d2 < GATE:
                        cost[i, j] = d2
            ri, ci = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(ri, ci):
                if cost[i, j] < 1e6:
                    k, o = act[i], obs[j]
                    S = k["P"] + o["Rr"]; K = k["P"] @ np.linalg.inv(S)
                    k["x"] = k["x"] + K @ (o["z"] - k["x"]); k["P"] = (np.eye(2) - K) @ k["P"]
                    k["scores"].append(o["s"]); k["members"].append((o["kind"], o["idx"])); k["t_last"] = t
                    used.add(j)
            obs = [o for j, o in enumerate(obs) if j not in used]
        for o in obs:
            self.tracklets.append(dict(x=o["z"].copy(), P=o["Rr"].copy(), scores=[o["s"]], members=[(o["kind"], o["idx"])],
                                       t_first=t, t_last=t, n_view=1, closed=False, look=look_id))
        for k in self.tracklets:
            if not k["closed"] and t - k["t_last"] > 3.0:
                self.close(k)

    def close(self, k):
        k["closed"] = True
        kinds = [m for m in k["members"]]
        maj = Counter(kinds).most_common(1)[0][0]
        self.tags.append(dict(
            scout_id=self.sid, t=k["t_last"], est=k["x"], cov=k["P"] + self.prof["sigma_xy"] ** 2 * np.eye(2),
            n_hits=len(k["scores"]), n_view=max(k["n_view"], len(k["scores"])), mean_score=float(np.mean(k["scores"])),
            max_score=float(np.max(k["scores"])), look=k["look"], truth=maj))

    def flush(self):
        for k in self.tracklets:
            if not k["closed"]:
                self.close(k)


def features(tag):
    s = np.clip(tag["mean_score"], 1e-3, 1 - 1e-3)
    return [logit(s), tag["n_hits"] / tag["n_view"], np.log(tag["n_hits"])]


def fly(scout, wps, h, victims, decoys, t0, look_prefix, hover=0):
    t = t0
    samples = path_samples(wps, SPEED, FPS) if hover == 0 else [(wps[0][0], wps[0][1], 0.0)] * hover
    sweep_pts = []
    for i, (x, y, yaw) in enumerate(samples):
        if hover:
            x, y = x + scout.rng.normal(0, 0.5), y + scout.rng.normal(0, 0.5)
        scout.step_gps(1.0 / FPS)
        lane = f"{look_prefix}"
        scout.frame(t, x, y, yaw, h, victims, decoys, lane)
        sweep_pts.append((x, y, yaw))
        t += 1.0 / FPS
    return t, sweep_pts


def covered(pt, sweep_pts, h, margin=5.0):
    w, l = I.footprint(h)
    for x, y, yaw in sweep_pts:
        d = pt - np.r_[x, y]
        along = d @ np.r_[np.cos(yaw), np.sin(yaw)]; across = d @ np.r_[-np.sin(yaw), np.cos(yaw)]
        if abs(along) < l / 2 - margin and abs(across) < w / 2 - margin:
            return True
    return False


class Coordinator:
    def __init__(self, calib):
        self.calib, self.tracks = calib, []

    def p_look(self, tag):
        return float(self.calib["model"].predict_proba([features(tag)])[0, 1])

    def ingest(self, tags):
        """Batch of tags (same time step): gated GNN via Hungarian, KF update, log-odds update."""
        if not tags:
            return
        tags = [dict(g, cov=g["cov"] * COV_INFLATE) for g in tags]
        cost = np.full((len(tags), max(1, len(self.tracks))), 1e6)
        for i, g in enumerate(tags):
            for j, tr in enumerate(self.tracks):
                d = g["est"] - tr["x"]
                d2 = d @ np.linalg.solve(tr["P"] + g["cov"], d)
                if d2 < GATE:
                    cost[i, j] = d2
        assigned = {}
        if self.tracks:
            ri, ci = linear_sum_assignment(cost)
            assigned = {i: j for i, j in zip(ri, ci) if cost[i, j] < 1e6}
        lp = logit(self.calib["pi"])
        for i, g in enumerate(tags):
            pl = np.clip(self.p_look(g), 1e-3, 1 - 1e-3)
            if i not in assigned:      # duplicates inside the same batch: sequential gated nearest neighbour
                best, bd = None, GATE
                for j, tr in enumerate(self.tracks):
                    d = g["est"] - tr["x"]; d2 = d @ np.linalg.solve(tr["P"] + g["cov"], d)
                    if d2 < bd:
                        best, bd = j, d2
                if best is not None:
                    assigned[i] = best
            Rg = g["cov"] / max(pl, 0.05) if CONF_WEIGHT else g["cov"]
            if i in assigned:
                tr = self.tracks[assigned[i]]
                S = tr["P"] + Rg; K = tr["P"] @ np.linalg.inv(S)
                tr["x"] = tr["x"] + K @ (g["est"] - tr["x"]); tr["P"] = (np.eye(2) - K) @ tr["P"]
                tr["l"] = float(np.clip(tr["l"] + logit(pl) - lp, -6, 6))
                tr["scouts"].add(g["scout_id"]); tr["looks"].add((g["scout_id"], g["look"])); tr["truths"].append(g["truth"])
            else:
                self.tracks.append(dict(x=g["est"].copy(), P=Rg.copy(), l=float(logit(pl)), scouts={g["scout_id"]},
                                        looks={(g["scout_id"], g["look"])}, truths=[g["truth"]], confirm_tasks=0))

    def negative(self, sid, look, sweep_pts, h):
        """Track inside a swept footprint but no tag from this look -> missed-detection evidence."""
        for tr in self.tracks:
            if (sid, look) not in tr["looks"] and covered(tr["x"], sweep_pts, h):
                tr["l"] = float(np.clip(tr["l"] + self.calib["neg_llr"], -6, 6))
                tr["looks"].add((sid, look))

    def conf(self, tr):
        return float(expit(tr["l"]))


def run_seed(seed, prof, calib=None, collect=None, confirm=True):
    rng = np.random.default_rng(seed)
    victims, decoys = make_world(rng)
    scouts = [Scout(s, prof, np.random.default_rng(seed * 10 + s + 1)) for s in range(3)]
    coord = Coordinator(calib) if calib else None
    sector = AREA / 3
    t_end = {}
    # --- survey: each scout sweeps its sector (with 5 m overlap) lane by lane
    lanes = {}
    for s in scouts:
        wps = lawnmower(max(0, s.sid * sector - 5), min(AREA, (s.sid + 1) * sector + 5), SURVEY_H)
        for li in range(0, len(wps), 2):
            lanes.setdefault(li // 2, []).append((s, wps[li:li + 2]))
    t = 0.0
    for li in sorted(lanes):
        for s, wp in lanes[li]:
            n0 = len(s.tags)
            _, pts = fly(s, wp, SURVEY_H, victims, decoys, t, f"survey{li}")
            s.flush()
            new = s.tags[n0:]
            if coord:
                coord.ingest(new); coord.negative(s.sid, f"survey{li}", pts, SURVEY_H)
            if collect is not None:
                collect["tags"] += new
                collect["sweeps"].append((s.sid, f"survey{li}", pts, new))
        t += AREA / SPEED + 10
    # --- confirmation rounds
    n_conf = 0
    if coord and confirm:
        for rnd in range(2):
            todo = [tr for tr in coord.tracks
                    if TAU_LO < coord.conf(tr) < TAU_HI or (coord.conf(tr) >= TAU_HI and np.sqrt(np.linalg.eigvalsh(tr["P"]).max()) > 1.5)]
            for k, tr in enumerate(todo):
                cand = [s for s in scouts if s.sid not in tr["scouts"]] or scouts
                s = cand[k % len(cand)]
                n0 = len(s.tags)
                look = f"confirm{rnd}_{k}"
                _, pts = fly(s, [tr["x"].copy()], CONFIRM_H, victims, decoys, t + 30 * k, look, hover=5)
                s.flush()
                coord.ingest(s.tags[n0:]); coord.negative(s.sid, look, pts, CONFIRM_H)
                tr["confirm_tasks"] += 1; n_conf += 1
            t += 300
    return victims, decoys, scouts, coord, n_conf


def score(reported, victims):
    if len(reported) == 0:
        return 0.0, 0.0, []
    R = np.array(reported)
    Dm = np.linalg.norm(R[:, None, :] - victims[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(np.where(Dm < MATCH_R, Dm, 1e6))
    m = [(i, j) for i, j in zip(ri, ci) if Dm[i, j] < MATCH_R]
    recall = len(m) / len(victims)
    fvr = 1 - len(m) / len(R)
    return recall, fvr, [Dm[i, j] for i, j in m]


def baselines(scouts, victims):
    raw = [r for s in scouts for r in s.raw]
    Z = np.array([r["z"] for r in raw]); S = np.array([r["s"] for r in raw])
    out = {}
    keep = S >= 0.5
    out["A_no_merge"] = score(list(Z[keep]), victims)
    # B: greedy 2 m radius clustering (running weighted centre)
    cl = []
    for z, s in zip(Z[keep], S[keep]):
        for c in cl:
            if np.linalg.norm(z - c["c"]) < 2.0:
                c["sum"] += s * z; c["w"] += s; c["c"] = c["sum"] / c["w"]; break
        else:
            cl.append(dict(c=z.copy(), sum=s * z, w=s))
    out["B_radius2m"] = score([c["c"] for c in cl], victims)
    keep3 = S >= 0.3
    lab = DBSCAN(eps=3.0, min_samples=2).fit_predict(Z[keep3])
    cents = [Z[keep3][lab == k].mean(axis=0) for k in set(lab) if k >= 0]
    out["C_dbscan3m"] = score(cents, victims)
    # C2: DBSCAN + cluster mean-score threshold (fairer baseline that also uses detector confidence)
    cents2 = [Z[keep3][lab == k].mean(axis=0) for k in set(lab) if k >= 0 and S[keep3][lab == k].mean() >= 0.6]
    out["C2_dbscan3m_score0.6"] = score(cents2, victims)
    return out


def calibrate(prof, seeds):
    X, y, neg_hit = [], [], {"victim": [0, 0], "false": [0, 0]}
    for sd in seeds:
        col = {"tags": [], "sweeps": []}
        victims, decoys, scouts, _, _ = run_seed(sd, prof, None, col)
        for g in col["tags"]:
            X.append(features(g)); y.append(int(g["truth"][0] == "victim"))
        # per-look detection probability for victims vs false sources (for missed-detection LLR)
        for sid, look, pts, new in col["sweeps"]:
            for kind, pts_set in (("victim", victims), ("false", decoys)):
                for idx, p in enumerate(pts_set):
                    if covered(p, pts, SURVEY_H):
                        hit = any(g["truth"] == (("victim" if kind == "victim" else "decoy"), idx) for g in new)
                        neg_hit[kind][0] += 1; neg_hit[kind][1] += int(hit)
    model = LogisticRegression().fit(np.array(X), np.array(y))
    pd_look = (neg_hit["victim"][1] + 1) / (neg_hit["victim"][0] + 2)      # Laplace smoothing (never exactly 1)
    q_look = (neg_hit["false"][1] + 1) / (neg_hit["false"][0] + 2)
    # false tracks are a mix of persistent decoys and one-off clutter (which never re-fires); use the
    # decoy rate as the conservative (weakest) negative evidence.
    neg_llr = float(np.log(1 - pd_look) - np.log(1 - q_look))
    return dict(model=model, pi=float(np.mean(y)), pd_look=pd_look, q_look=q_look, neg_llr=neg_llr,
                n_tags=len(y), coef=model.coef_.tolist(), intercept=model.intercept_.tolist())


def main(profile_name):
    prof = PROFILES[profile_name]
    calib = calibrate(prof, range(0, 20))
    print(f"[{profile_name}] calibration on tuning seeds 0-19: {calib['n_tags']} tags, pi={calib['pi']:.3f}, "
          f"Pd_look={calib['pd_look']:.3f}, q_look(decoy)={calib['q_look']:.3f}, neg_llr={calib['neg_llr']:.2f}")
    res = {k: [] for k in ("A_no_merge", "B_radius2m", "C_dbscan3m", "C2_dbscan3m_score0.6", "D_proposed_no_confirm", "E_proposed_with_confirm")}
    err_frame, err_tag, err_track, err_by_nscouts, nees, n_conf, brier = [], [], [], {}, [], [], []
    n_reported = {k: [] for k in res}
    for sd in range(EVAL[0], EVAL[1] + 1):        # held-out seeds 100-139 by default
        victims, decoys, scouts, coord, _ = run_seed(sd, prof, calib, confirm=False)
        for k, v in baselines(scouts, victims).items():
            res[k].append(v[:2]); n_reported[k].append(None)
        rep = [tr["x"] for tr in coord.tracks if coord.conf(tr) >= REPORT]
        res["D_proposed_no_confirm"].append(score(rep, victims)[:2])
        victims, decoys, scouts, coord, nc = run_seed(sd, prof, calib, confirm=True)
        n_conf.append(nc)
        rep_tr = [tr for tr in coord.tracks if coord.conf(tr) >= REPORT]
        r = score([tr["x"] for tr in rep_tr], victims)
        res["E_proposed_with_confirm"].append(r[:2]); n_reported["E_proposed_with_confirm"].append(len(rep_tr))
        # errors: frame-level (true-victim detections), tag-level (look), fused track level
        for s in scouts:
            for d in s.raw:
                if d["kind"] == "victim":
                    err_frame.append(np.linalg.norm(d["z"] - victims[d["idx"]]))
            for g in s.tags:
                if g["truth"][0] == "victim":
                    err_tag.append(np.linalg.norm(g["est"] - victims[g["truth"][1]]))
        for tr in coord.tracks:
            kinds = [t for t in tr["truths"]]
            maj = Counter(kinds).most_common(1)[0][0]
            if maj[0] == "victim":
                e = np.linalg.norm(tr["x"] - victims[maj[1]])
                err_track.append(e)
                err_by_nscouts.setdefault(len(tr["scouts"]), []).append(e)
                dv = tr["x"] - victims[maj[1]]
                nees.append(dv @ np.linalg.solve(tr["P"], dv))
            brier.append((coord.conf(tr) - float(maj[0] == "victim")) ** 2)
    summ = {}
    for k, v in res.items():
        v = np.array(v)
        summ[k] = dict(recall_mean=round(float(v[:, 0].mean()), 3), recall_min=round(float(v[:, 0].min()), 3),
                       fvr_mean=round(float(v[:, 1].mean()), 3), fvr_max=round(float(v[:, 1].max()), 3),
                       frac_runs_pass=round(float(np.mean((v[:, 0] >= 0.9) & (v[:, 1] <= 0.1))), 3))
    out = dict(profile=profile_name, eval_seeds=f"{EVAL[0]}-{EVAL[1]}", cov_inflate=COV_INFLATE, conf_weight=CONF_WEIGHT, summary=summ,
               calib={k: calib[k] for k in ("pi", "pd_look", "q_look", "neg_llr", "n_tags", "coef", "intercept")},
               median_err_frame=round(float(np.median(err_frame)), 3), median_err_tag=round(float(np.median(err_tag)), 3),
               median_err_track=round(float(np.median(err_track)), 3),
               p90_err_frame=round(float(np.percentile(err_frame, 90)), 3), p90_err_tag=round(float(np.percentile(err_tag, 90)), 3),
               p90_err_track=round(float(np.percentile(err_track, 90)), 3),
               median_err_by_nscouts={k: [round(float(np.median(v)), 3), len(v)] for k, v in sorted(err_by_nscouts.items())},
               track_mean_NEES=round(float(np.mean(nees)), 3), track_frac_NEES_in_gate=round(float(np.mean(np.array(nees) < GATE)), 3),
               mean_confirm_tasks=round(float(np.mean(n_conf)), 2), brier_track_conf=round(float(np.mean(brier)), 4),
               mean_reported_E=round(float(np.mean(n_reported["E_proposed_with_confirm"])), 2))
    json.dump(out, open(f"fusion_results_{profile_name}{TAG}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    # plots
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for arr, lab in ((err_frame, "single frame detection"), (err_tag, "scout look tag (tracklet)"), (err_track, "coordinator fused victim")):
        xs = np.sort(arr); axs[0].plot(xs, np.arange(1, len(xs) + 1) / len(xs), label=f"{lab} (median {np.median(arr):.2f} m)")
    axs[0].axvline(3, color="k", ls=":"); axs[0].set_xlim(0, 8); axs[0].set_xlabel("geotag error (m)"); axs[0].set_ylabel("CDF")
    axs[0].set_title(f"[{profile_name}] error CDF, seeds {EVAL[0]}-{EVAL[1]}"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    names = list(summ); x = np.arange(len(names))
    axs[1].bar(x - 0.2, [summ[n]["recall_mean"] for n in names], 0.4, label="victim recall (mean)")
    axs[1].bar(x + 0.2, [summ[n]["fvr_mean"] for n in names], 0.4, label="false-victim rate (mean)")
    axs[1].axhline(0.9, color="C0", ls=":"); axs[1].axhline(0.1, color="C1", ls=":")
    axs[1].set_xticks(x); axs[1].set_xticklabels(names, fontsize=7, rotation=25, ha="right")
    axs[1].set_title("merge method comparison (T-COORD-1 lines dotted)"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(f"fusion_{profile_name}{TAG}.png", dpi=130)
    return out


def example_plot(prof_name="nominal", seed=100):
    prof = PROFILES[prof_name]
    calib = calibrate(prof, range(0, 20))
    victims, decoys, scouts, coord, _ = run_seed(seed, prof, calib, confirm=True)
    fig, ax = plt.subplots(figsize=(7, 7))
    cols = ["C0", "C1", "C2"]
    for s in scouts:
        Z = np.array([d["z"] for d in s.raw]); ax.scatter(Z[:, 0], Z[:, 1], s=4, c=cols[s.sid], alpha=.35, label=f"scout {s.sid} frame detections")
    ax.scatter(victims[:, 0], victims[:, 1], marker="*", s=180, c="k", label="true victims")
    ax.scatter(decoys[:, 0], decoys[:, 1], marker="X", s=90, c="grey", label="decoys (persistent FP)")
    for tr in coord.tracks:
        c = coord.conf(tr)
        ax.scatter(*tr["x"], s=90, facecolors="none", edgecolors="r" if c >= REPORT else "m", lw=1.5)
        ax.annotate(f"{c:.2f}", tr["x"], fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.scatter([], [], s=90, facecolors="none", edgecolors="r", label=f"fused track, conf>={REPORT} (reported)")
    ax.scatter([], [], s=90, facecolors="none", edgecolors="m", label="fused track, rejected")
    r = score([tr["x"] for tr in coord.tracks if coord.conf(tr) >= REPORT], victims)
    ax.set_title(f"seed {seed} [{prof_name}]: {sum(s_.__len__() for s_ in [s.raw for s in scouts])} frame dets -> "
                 f"{sum(len(s.tags) for s in scouts)} tags -> {sum(coord.conf(t) >= REPORT for t in coord.tracks)} victims\n"
                 f"recall {r[0]:.2f}, false-victim rate {r[1]:.2f}", fontsize=9)
    ax.set_aspect("equal"); ax.legend(fontsize=7, loc="upper right"); ax.set_xlabel("E (m)"); ax.set_ylabel("N (m)")
    fig.tight_layout(); fig.savefig(f"fusion_example_seed{seed}_{prof_name}.png", dpi=130)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "nominal"
    main(which)
    if which == "nominal":
        example_plot()
