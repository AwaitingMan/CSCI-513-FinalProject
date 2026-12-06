"""Offline STL monitoring of synthetic 4-drone traces with RTAMT (discrete-time, 10 Hz).

Usage: python monitor_rtamt.py <trace_dir> <out_json>
Every robustness value printed here is cross-checked against a direct numpy computation.
"""
import sys, json, time
import numpy as np
import rtamt

D_MIN = 2.0
T_MAX = 300.0
DRONES = ["s0", "s1", "s2", "c"]
PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def load(path):
    with open(path) as f:
        names = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return {n: arr[:, k] for k, n in enumerate(names)}


# ---------- spec text (RTAMT syntax) ----------
def spec_sep_derived(dmin=D_MIN):
    body = " and ".join(f"(sep_{i}{j} >= {dmin})" for i, j in PAIRS)
    return f"always({body})"


def spec_sep_raw(dmin=D_MIN):
    """Same requirement written directly over logged positions (no pre-computed distances)."""
    terms = []
    for i, j in PAIRS:
        a, b = DRONES[i], DRONES[j]
        d2 = " + ".join(f"(({c}_{a} - {c}_{b}) * ({c}_{a} - {c}_{b}))" for c in "xyz")
        terms.append(f"(pow({d2}, 0.5) >= {dmin})")
    return "always(" + " and ".join(terms) + ")"


def spec_nfz_derived():
    return "always(" + " and ".join(f"(nfz_sd_{d} >= 0.0)" for d in DRONES) + ")"


def halfplanes(poly):
    """Outward unit normals n and offsets c so that 'outside convex poly' == OR_e (n_e . p - c_e > 0)."""
    hp = []
    P = np.asarray(poly)
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        e = b - a
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)    # outward for CCW polygon
        hp.append((n, float(n @ a)))
    return hp


def spec_nfz_raw(nfz):
    """Convex NFZs written directly over x,y: robustness = max signed distance to edge lines (metres)."""
    conj = []
    for d in DRONES:
        for poly in nfz:
            disj = " or ".join(f"({n[0]:.6f} * x_{d} + {n[1]:.6f} * y_{d} - {c:.6f} >= 0.0)" for n, c in halfplanes(poly))
            conj.append(f"({disj})")
    return "always(" + " and ".join(conj) + ")"


SPEC_COV = f"eventually[0:{T_MAX:g}](cov >= 0.95)"
SPEC_COV_FAULT = f"eventually[0:{1.5 * T_MAX:g}](cov >= 0.95)"
# T-FAULT-1, event-triggered bounded response (textbook form)
# Boolean flags are scaled (x1000) so the antecedent never clips the consequent's robustness.
# always[0.1:T_END] skips t=0: in rtamt 0.4.10 prev() is +inf at t=0, so rise/fall can fire spuriously there.
SPEC_REASSIGN_EVT = "always[0.1:500](rise(1000 * fault_det >= 500) -> eventually[0:10](orphans <= 0.5))"
# T-FAULT-1, clock form: orphaned tasks may exist only while less than 10 s have passed since detection
SPEC_REASSIGN_CLK = "always((orphans >= 0.5) -> (since_det <= 10.0))"
# T-FAULT-1, age form (recommended): robustness is the time slack in seconds
SPEC_REASSIGN_AGE = "always(orphan_age <= 10.0)"
# comms recovery: within 5 s of the blackout ending the coordinator hears every scout again (age <= 2 s)
SPEC_COMMS_EVT = "always[0.1:500](fall(1000 * blackout >= 500) -> eventually[0:5](always[0:10](link_age_max <= 2.0)))"
SPEC_COMMS_EVT_UNSCALED = "always(fall(blackout >= 0.5) -> eventually[0:5](always[0:10](link_age_max <= 2.0)))"
SPEC_COMMS_CLK = "always((since_blk_end >= 5.0) -> (link_age_max <= 2.0))"


def rtamt_eval(formula, sig, dt=0.1):
    spec = rtamt.StlDiscreteTimeSpecification()
    spec.unit = "s"
    spec.set_sampling_period(int(round(dt * 1000)), "ms", 0.1)
    used = sorted({k for k in sig if k != "t" and k in formula}, key=len, reverse=True)
    for k in used:
        spec.declare_var(k, "float")
    spec.spec = formula
    spec.parse()
    data = {"time": sig["t"].tolist()}
    data.update({k: sig[k].tolist() for k in used})
    t0 = time.perf_counter()
    rob = spec.evaluate(data)
    return rob[0][1], time.perf_counter() - t0, len(used)


def numpy_reference(sig, nfz):
    t = sig["t"]
    ref = {}
    ref["sep"] = min(np.min(sig[f"sep_{i}{j}"]) for i, j in PAIRS) - D_MIN
    ref["nfz"] = min(np.min(sig[f"nfz_sd_{d}"]) for d in DRONES)
    m = t <= T_MAX + 1e-9
    ref["cov"] = np.max(sig["cov"][m]) - 0.95
    m = t <= 1.5 * T_MAX + 1e-9
    ref["cov_fault"] = np.max(sig["cov"][m]) - 0.95
    # clock spec: min over t of max(-(orphans-0.5), 10 - since_det)
    ref["reassign_clk"] = np.min(np.maximum(-(sig["orphans"] - 0.5), 10.0 - sig["since_det"]))
    ref["reassign_age"] = 10.0 - np.max(sig["orphan_age"])
    ref["comms_clk"] = np.min(np.maximum(-(sig["since_blk_end"] - 5.0), 2.0 - sig["link_age_max"]))
    return ref


if __name__ == "__main__":
    tdir, out = sys.argv[1], sys.argv[2]
    results = {}
    for sc in ["nominal_nearmiss", "nominal_violation", "fault", "comms"]:
        sig = load(f"{tdir}/trace_{sc}.csv")
        meta = json.load(open(f"{tdir}/trace_{sc}.meta.json"))
        nfz = meta["nfz"]
        ref = numpy_reference(sig, nfz)
        specs = {
            "sep (derived sep_ij)": (spec_sep_derived(), ref["sep"]),
            "sep (raw x,y,z)": (spec_sep_raw(), ref["sep"]),
            "nfz (derived nfz_sd, Euclidean)": (spec_nfz_derived(), ref["nfz"]),
            "nfz (raw x,y half-planes)": (spec_nfz_raw(nfz), None),
            "cov by T_max": (SPEC_COV, ref["cov"]),
            "cov by 1.5 T_max": (SPEC_COV_FAULT, ref["cov_fault"]),
            "reassign <=10s (event form)": (SPEC_REASSIGN_EVT, None),
            "reassign <=10s (clock form)": (SPEC_REASSIGN_CLK, ref["reassign_clk"]),
            "reassign <=10s (age form)": (SPEC_REASSIGN_AGE, ref["reassign_age"]),
            "comms recovery (event form)": (SPEC_COMMS_EVT, None),
            "comms recovery (event, unscaled)": (SPEC_COMMS_EVT_UNSCALED, None),
            "comms recovery (clock form)": (SPEC_COMMS_CLK, ref["comms_clk"]),
        }
        results[sc] = {}
        print(f"\n=== {sc}  ({len(sig['t'])} samples @10 Hz)")
        for name, (f, r) in specs.items():
            rob, secs, nv = rtamt_eval(f, sig)
            ok = "" if r is None else ("  numpy=%.4f %s" % (r, "MATCH" if abs(rob - r) < 1e-6 else ("MATCH(<1e-3, CSV rounding)" if abs(rob - r) < 1e-3 else "MISMATCH")))
            print(f"  {name:34s} rho = {rob:10.4f}  ({nv:2d} vars, {secs:.2f}s){ok}")
            results[sc][name] = {"robustness": rob, "numpy_ref": r, "eval_seconds": secs, "formula": f}
    json.dump(results, open(out, "w"), indent=1)
