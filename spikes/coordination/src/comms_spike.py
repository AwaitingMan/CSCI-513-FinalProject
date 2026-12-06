"""Heartbeat failure-detector spike: false-alarm rate and detection latency vs timeout,
for i.i.d. (Bernoulli) loss and bursty (Gilbert-Elliott) loss, plus delivery of reassignment Tasks
with resend-until-ACK. Pure numpy Monte Carlo + closed-form check.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "out"
HB = 1.0                     # heartbeat period, s
DELAY_MAX = 0.3              # uniform one-way delay U(0, DELAY_MAX) s
MISSION_S = 1800.0           # 30 min mission
N_SCOUTS = 3
TIMEOUTS = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]


def loss_bernoulli(rng, n, p):
    return rng.random(n) < p


BURST_S = 4.0               # mean bad-state duration in seconds (independent of HB rate)


def loss_gilbert_elliott(rng, n, p_mean, p_bad=0.9, p_good=0.02):
    """Two-state Markov loss. Mean bad-state duration BURST_S seconds; stationary loss = p_mean."""
    q = 1.0 / max(1.0, BURST_S / HB)                      # P(bad->good)
    pi_bad = (p_mean - p_good) / (p_bad - p_good)
    pgb = q * pi_bad / (1 - pi_bad)          # P(good->bad)
    lost = np.empty(n, bool)
    bad = rng.random() < pi_bad
    u = rng.random(n); v = rng.random(n)
    for i in range(n):
        lost[i] = u[i] < (p_bad if bad else p_good)
        bad = (v[i] >= q) if bad else (v[i] < pgb)
    return lost


def false_alarms(arrivals, timeout, t_end):
    """Count timeout expiries for an ALIVE node given sorted arrival times."""
    a = np.concatenate([[0.0], arrivals, [t_end]])
    gaps = np.diff(a)
    return int((gaps > timeout).sum())


def run(model, p, rng, trials=200):
    n = int(MISSION_S / HB)
    res = {}
    for to in TIMEOUTS:
        fa = 0
        lat = []
        for _ in range(trials):
            for s in range(N_SCOUTS):
                lost = loss_bernoulli(rng, n, p) if model == "bernoulli" else loss_gilbert_elliott(rng, n, p)
                send = np.arange(1, n + 1) * HB
                arr = np.sort(send[~lost] + rng.uniform(0, DELAY_MAX, (~lost).sum()))
                fa += false_alarms(arr, to, MISSION_S)
                # crash at random time: latency = time from crash until (last arrival before crash + timeout)
                tc = rng.uniform(60, MISSION_S - 60)
                before = arr[arr <= tc]
                last = before[-1] if len(before) else 0.0
                lat.append(max(0.0, last + to - tc))
        res[to] = {"false_alarms_per_scout_hour": round(fa / (trials * N_SCOUTS) * 3600 / MISSION_S, 4),
                   "P(any false alarm in 30-min, 3 scouts)": None,
                   "detect_latency_mean_s": round(float(np.mean(lat)), 2),
                   "detect_latency_p99_s": round(float(np.percentile(lat, 99)), 2)}
        # Poisson approx of P(>=1 false alarm) per mission
        lam = fa / trials
        res[to]["P(any false alarm in 30-min, 3 scouts)"] = round(float(1 - np.exp(-lam)), 4)
    return res


def closed_form(p, timeout):
    """iid loss, conservative bound with jitter: a gap after j consecutive losses is (j+1)*HB + jitter,
    jitter < DELAY_MAX, so a false alarm needs j >= m = ceil((timeout - DELAY_MAX)/HB) - 1 losses in a row.
    Expected count per mission (all scouts) <= n * (1-p) * p^m * N_SCOUTS."""
    m = max(0, int(np.ceil((timeout - DELAY_MAX) / HB - 1e-9)) - 1)
    n = MISSION_S / HB
    return n * (1 - p) * p ** m * N_SCOUTS


def task_delivery(p, resend_s=1.0, window_s=10.0, trials=200000, rng=None):
    """Reassignment Task resent every `resend_s` until ACK; each attempt needs Task and ACK to survive."""
    k = int(window_s / resend_s)
    ok_attempt = (rng.random((trials, k)) >= p) & (rng.random((trials, k)) >= p)
    delivered = ok_attempt.any(axis=1)
    return float(1 - delivered.mean()), float((1 - (1 - p) ** 2) ** k)


def main():
    global HB
    full = {}
    for hb in (1.0, 0.2):
        HB = hb
        full[f"HB_{hb}s"] = one()
    (OUT / "comms_summary.json").write_text(json.dumps(full, indent=1))


def one():
    rng = np.random.default_rng(0)
    out = {"HB_s": HB, "burst_s": BURST_S, "delay": f"U(0,{DELAY_MAX}) s", "mission_s": MISSION_S, "n_scouts": N_SCOUTS}
    for model in ("bernoulli", "gilbert_elliott"):
        for p in (0.1, 0.3):
            out[f"{model}_p{p}"] = run(model, p, rng, trials=100)
    out["closed_form_expected_FA_per_mission_bernoulli"] = {
        f"p{p}": {to: float(f"{closed_form(p, to):.3g}") for to in TIMEOUTS} for p in (0.1, 0.3)}
    out["task_delivery_fail_prob_10s_resend1s"] = {f"p{p}": dict(zip(("mc", "closed_form"), task_delivery(p, rng=rng)))
                                                   for p in (0.1, 0.3, 0.5)}
    print(json.dumps({k: v for k, v in out.items() if "bernoulli" in k or "gilbert" in k}, indent=0)[:6000])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, ls in (("bernoulli_p0.1", "-"), ("bernoulli_p0.3", "-"), ("gilbert_elliott_p0.1", "--"), ("gilbert_elliott_p0.3", "--")):
        y = [max(out[key][t]["false_alarms_per_scout_hour"], 1e-3) for t in TIMEOUTS]
        ax[0].semilogy(TIMEOUTS, y, ls, marker="o", label=key)
        ax[1].plot(TIMEOUTS, [out[key][t]["detect_latency_p99_s"] for t in TIMEOUTS], ls, marker="o", label=key)
    ax[0].set_xlabel(f"heartbeat timeout (s), HB period {HB} s"); ax[0].set_ylabel("false alarms / scout-hour (floor 1e-3 = none seen)")
    ax[1].set_xlabel("heartbeat timeout (s)"); ax[1].set_ylabel("p99 crash-to-detection latency (s)")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    fig.suptitle(f"heartbeat period {HB} s, delay U(0,{DELAY_MAX}) s, Gilbert-Elliott mean burst {BURST_S} s")
    fig.tight_layout(); fig.savefig(OUT / f"heartbeat_timeout_tradeoff_hb{HB}s.png", dpi=120)
    return out


if __name__ == "__main__":
    main()
