"""STL specifications in RTAMT discrete-time syntax (research 05 section 4), one robustness per spec.

Rules kept from research 05:
  * Each spec has its own robustness in its own units. Specs with different units are never conjoined.
  * Timing requirements use logged "age" clocks, so robustness is slack in seconds. The textbook
    event-triggered form is kept as a cross-check (`reassign_event`).
  * Boolean flags inside implications are scaled by 1000 so the antecedent never clips the consequent.
  * `always[0.1:T_END]` instead of `always` around rise/fall: in RTAMT 0.4.10 prev() is +inf at t=0,
    so rise/fall can fire spuriously at the first sample (VERIFIED in research 05, section 4d).

Locked numbers come from docs/TARGETS.md and are module constants, not parameters, so no caller can
loosen them: 10 s reassignment (T-FAULT-1), 0.95 coverage (T-COORD-2), 1.5 x T_max (T-FAULT-2/3).
d_min comes from ScenarioConfig.d_min_m (2.0 m, pending team decision D4).

Every spec except the two event-form specs also has an independent numpy reference used as a cross-check.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

import numpy as np

from swarm.interfaces import DRONE_IDS, SCOUT_IDS, SEP_PAIRS, TRACE_DT_S, CommsConfig, ScenarioConfig

# ----------------------------------------------------------------- locked constants (docs/TARGETS.md)
REASSIGN_BOUND_S = 10.0        # T-FAULT-1: reassigned within 10 s of the heartbeat timeout
COVERAGE_GOAL = 0.95           # T-COORD-2 / T-FAULT-2: 95 % of reachable cells
FAULT_DEADLINE_FACTOR = 1.5    # T-FAULT-2 / T-FAULT-3: within 1.5 x T_max
# research 05 section 4(e) (comms recovery; not a number in TARGETS)
COMMS_REACQUIRE_S = 5.0        # every live scout heard again within 5 s after the blackout ends
COMMS_FRESH_S = 2.0            # ... with link age <= 2 s
COMMS_HOLD_S = 10.0            # ... held for 10 s
NOT_AIRBORNE_SEP = 1000.0      # simulator convention for sep_* when a drone is not airborne

ROLE_PRIMARY = "primary"            # required by a TARGETS item
ROLE_CROSSCHECK = "cross-check"     # second formulation of a primary spec
ROLE_SUPPLEMENTARY = "supplementary"  # proposed in research 05 or by this agent; not a TARGETS item


@dataclass(frozen=True)
class MonitorParams:
    """Scenario-dependent parameters. Defaults equal ScenarioConfig() / CommsConfig() defaults."""
    d_min_m: float = ScenarioConfig.__dataclass_fields__["d_min_m"].default
    t_max_s: Optional[float] = None
    fault_level: str = "none"
    hb_timeout_s: float = CommsConfig.heartbeat_timeout_s
    telemetry_hz: float = CommsConfig.telemetry_hz
    delay_mean_s: float = CommsConfig.delay_mean_s
    delay_jitter_s: float = CommsConfig.delay_jitter_s
    sources: dict = field(default_factory=dict, compare=False)

    @property
    def detect_bound_s(self) -> float:
        """Latest time after a true failure by which the heartbeat timeout must have fired.

        The timeout runs from the last *received* message. That message was sent at or before the failure
        and can arrive up to delay_mean + 3 x jitter later; one telemetry period is added as allowance for
        the coordinator's discrete check tick. Derived from CommsConfig; proposed by the formal agent, not a
        TARGETS number (UNCERTAIN until the coordination agent confirms how the timeout is checked).
        """
        return self.hb_timeout_s + 1.0 / self.telemetry_hz + self.delay_mean_s + 3.0 * self.delay_jitter_s

    @classmethod
    def from_config(cls, cfg: Mapping | ScenarioConfig | None, **overrides) -> "MonitorParams":
        """Build from a ScenarioConfig or its dict form (meta.json 'config'); explicit overrides win."""
        if isinstance(cfg, ScenarioConfig):
            from swarm.formal.trace_io import scenario_dict
            cfg = scenario_dict(cfg)
        cfg = dict(cfg or {})
        comms = cfg.get("comms") or {}
        faults = cfg.get("faults") or {}
        vals, src = {}, {}

        def take(name, value, where):
            if value is not None:
                vals[name] = value
                src[name] = where

        take("d_min_m", cfg.get("d_min_m"), "config.d_min_m")
        take("t_max_s", cfg.get("t_max_s"), "config.t_max_s")
        take("fault_level", faults.get("level"), "config.faults.level")
        take("hb_timeout_s", comms.get("heartbeat_timeout_s"), "config.comms.heartbeat_timeout_s")
        take("telemetry_hz", comms.get("telemetry_hz"), "config.comms.telemetry_hz")
        take("delay_mean_s", comms.get("delay_mean_s"), "config.comms.delay_mean_s")
        take("delay_jitter_s", comms.get("delay_jitter_s"), "config.comms.delay_jitter_s")
        for k, v in overrides.items():
            take(k, v, "override")
        for k in ("d_min_m", "t_max_s", "fault_level", "hb_timeout_s", "telemetry_hz", "delay_mean_s",
                  "delay_jitter_s"):
            src.setdefault(k, "default")
        return cls(**vals, sources=src)


# ----------------------------------------------------------------- derived signals

def detect_age(truly_failed: np.ndarray, declared_failed: np.ndarray, dt: float = TRACE_DT_S) -> np.ndarray:
    """Seconds since the scout truly failed while it is not yet declared failed; 0 otherwise."""
    n = len(truly_failed)
    age = np.zeros(n)
    t_fail = None
    for k in range(n):
        if truly_failed[k] >= 0.5 and declared_failed[k] < 0.5:
            if t_fail is None:
                t_fail = k
            age[k] = (k - t_fail) * dt
        else:
            if truly_failed[k] < 0.5:
                t_fail = None
            age[k] = 0.0
    return age


def derived_signals(trace: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Signals computed deterministically from logged columns (documented in the spec notes)."""
    out = {}
    for s in SCOUT_IDS:
        out[f"detect_age_{s}"] = detect_age(np.asarray(trace[f"truly_failed_{s}"]),
                                            np.asarray(trace[f"declared_failed_{s}"]))
    return out


# ----------------------------------------------------------------- spec container

@dataclass(frozen=True)
class Spec:
    id: str
    title: str
    targets: tuple
    role: str
    units: str
    formula: Optional[str]                     # None when not applicable/evaluable (see skip_reason)
    applicable: bool = True
    skip_reason: Optional[str] = None
    notes: str = ""
    vacuous: Callable[[Mapping[str, np.ndarray]], bool] = field(default=lambda tr: False, repr=False)
    reference: Optional[Callable[[Mapping[str, np.ndarray]], float]] = field(default=None, repr=False)


def _f(x: float) -> str:
    """Float literal for RTAMT (always with a decimal point; integer literals are avoided)."""
    s = repr(float(x))
    return s if ("." in s or "e" in s) else s + ".0"


def _rise_times(x: np.ndarray) -> np.ndarray:
    b = np.asarray(x) >= 0.5
    return np.nonzero(b[1:] & ~b[:-1])[0] + 1


def _fall_times(x: np.ndarray) -> np.ndarray:
    b = np.asarray(x) >= 0.5
    return np.nonzero(~b[1:] & b[:-1])[0] + 1


def _window(n_samples_s: float) -> int:
    return int(round(n_samples_s / TRACE_DT_S))


# ----------------------------------------------------------------- numpy references (independent)

def ref_separation(tr, d_min):
    return float(min(np.min(tr[f"sep_{p}"]) for p in SEP_PAIRS) - d_min)


def ref_nfz(tr):
    return float(min(np.min(tr[f"nfz_sd_{d}"]) for d in DRONE_IDS))


def ref_coverage(tr, deadline):
    m = np.asarray(tr["t"]) <= deadline + 1e-9
    return float(np.max(np.asarray(tr["cov"])[m]) - COVERAGE_GOAL)


def ref_reassign_age(tr):
    return float(REASSIGN_BOUND_S - np.max(tr["orphan_age"]))


def ref_detection(tr, bound):
    d = derived_signals(tr)
    return float(bound - max(np.max(d[f"detect_age_{s}"]) for s in SCOUT_IDS))


def ref_no_false_failure(tr):
    # (1000 d >= 500) -> (truly >= 0.5)  ==  max(500 - 1000 d, truly - 0.5)
    vals = [np.min(np.maximum(500.0 - 1000.0 * np.asarray(tr[f"declared_failed_{s}"]),
                              np.asarray(tr[f"truly_failed_{s}"]) - 0.5)) for s in SCOUT_IDS]
    return float(min(vals))


def ref_reassign_event(tr):
    """min over rise instants k>=1 of max_{j in [k, k+10 s]} (0.5 - orphans[j]); 500 if no rise."""
    orph = np.asarray(tr["orphans"])
    n = len(orph)
    w = _window(REASSIGN_BOUND_S)
    vals = [np.max(0.5 - orph[k:min(n, k + w + 1)]) for k in _rise_times(tr["fault_det"])]
    return float(min([500.0] + [max(-500.0, v) for v in vals]))


def ref_comms(tr):
    """min over fall instants k of max_{j in [k,k+5s]} min_{m in [j,j+10s]} (2 - link_age_max[m]); 500 if none."""
    la = np.asarray(tr["link_age_max"])
    n = len(la)
    w1, w2 = _window(COMMS_REACQUIRE_S), _window(COMMS_HOLD_S)
    vals = []
    for k in _fall_times(tr["blackout"]):
        inner = [np.min(COMMS_FRESH_S - la[j:min(n, j + w2 + 1)]) for j in range(k, min(n, k + w1 + 1))]
        vals.append(max(inner))
    return float(min([500.0] + [max(-500.0, v) for v in vals]))


# ----------------------------------------------------------------- the specs

def build_specs(params: MonitorParams, t_end: float) -> list[Spec]:
    """All specs for one trace. t_end is the trace's last time stamp (bounds the event-form windows)."""
    T_END = _f(round(t_end, 1))
    d = params.d_min_m
    specs: list[Spec] = []

    # (a) pairwise minimum separation, 4 drones, 6 pairs (sep_* is closest approach over each step)
    specs.append(Spec(
        id="separation", title="Pairwise minimum separation >= d_min",
        targets=("T-FORM-1", "T-FORM-2"), role=ROLE_PRIMARY, units="m",
        formula="always(" + " and ".join(f"(sep_{p} >= {_f(d)})" for p in SEP_PAIRS) + ")",
        notes=f"d_min = {d} m ({params.sources.get('d_min_m', 'default')}; pending decision D4). "
              f"sep_* = closest approach over each 0.1 s step; {NOT_AIRBORNE_SEP:g} when a drone is not airborne.",
        reference=lambda tr: ref_separation(tr, d)))

    # (b) no-fly-zone compliance: Euclidean signed distance to nearest NFZ, > 0 outside
    specs.append(Spec(
        id="nfz", title="No-fly-zone compliance (signed distance >= 0)",
        targets=("T-FORM-1", "T-FORM-2"), role=ROLE_PRIMARY, units="m",
        formula="always(" + " and ".join(f"(nfz_sd_{dr} >= 0.0)" for dr in DRONE_IDS) + ")",
        notes="T-FORM-2 requires robustness > 0 (strict).",
        reference=ref_nfz))

    # (c) coverage by T_max (no-fault runs) and (d2) by 1.5 T_max (fault runs)
    tmax = params.t_max_s
    for sid, factor, tg, applies in (
            ("coverage_tmax", 1.0, ("T-FORM-1", "T-COORD-2"), params.fault_level == "none"),
            ("coverage_fault", FAULT_DEADLINE_FACTOR, ("T-FORM-1", "T-FAULT-2", "T-FAULT-3"),
             params.fault_level in ("low", "high"))):
        if tmax is None:
            specs.append(Spec(id=sid, title=f"Coverage >= {COVERAGE_GOAL} by {factor:g} x T_max", targets=tg,
                              role=ROLE_PRIMARY, units="coverage fraction", formula=None, applicable=applies,
                              skip_reason="t_max_s not set (calibrate T_max on tuning seeds first)"))
            continue
        deadline = round(factor * float(tmax), 1)
        note = (f"T_max = {tmax:g} s ({params.sources.get('t_max_s', 'default')}); deadline {deadline:g} s. "
                f"Applies to failure level {'none' if factor == 1.0 else 'low/high'}; this run is "
                f"'{params.fault_level}'.")
        if t_end + 1e-9 < deadline:
            note += f" Trace ends at {t_end:g} s, before the deadline: evaluated over the logged part only."
        specs.append(Spec(
            id=sid, title=f"Coverage >= {COVERAGE_GOAL} by {factor:g} x T_max", targets=tg, role=ROLE_PRIMARY,
            units="coverage fraction", formula=f"eventually[0:{_f(deadline)}](cov >= {_f(COVERAGE_GOAL)})",
            applicable=applies, notes=note, reference=lambda tr, dl=deadline: ref_coverage(tr, dl)))

    # (d1) reassignment within 10 s, age form (recommended) + event form (cross-check)
    no_fault = lambda tr: float(np.max(tr["fault_det"])) < 0.5
    specs.append(Spec(
        id="reassign", title=f"Orphaned work reassigned within {REASSIGN_BOUND_S:g} s of heartbeat timeout",
        targets=("T-FORM-1", "T-FAULT-1"), role=ROLE_PRIMARY, units="s",
        formula=f"always(orphan_age <= {_f(REASSIGN_BOUND_S)})",
        notes="Vacuous (robustness 10.0) when no heartbeat timeout happened; reported separately.",
        vacuous=no_fault, reference=ref_reassign_age))
    specs.append(Spec(
        id="reassign_event", title="Reassignment, textbook bounded-response form",
        targets=("T-FAULT-1",), role=ROLE_CROSSCHECK, units="orphan-count margin",
        formula=(f"always[0.1:{T_END}](rise(1000.0 * fault_det >= 500.0) -> "
                 f"eventually[0:{_f(REASSIGN_BOUND_S)}](orphans <= 0.5))"),
        notes="Sign must agree with 'reassign'. +500 when vacuous.",
        vacuous=lambda tr: len(_rise_times(tr["fault_det"])) == 0, reference=ref_reassign_event))

    # fault detection within its bound (derived age signal)
    b = params.detect_bound_s
    specs.append(Spec(
        id="detection", title="True scout failure declared within heartbeat-timeout bound",
        targets=("T-FAULT-1",), role=ROLE_SUPPLEMENTARY, units="s",
        formula="always(" + " and ".join(f"(detect_age_{s} <= {_f(round(b, 3))})" for s in SCOUT_IDS) + ")",
        notes=(f"Bound {b:.2f} s = heartbeat timeout {params.hb_timeout_s:g} s + one telemetry period "
               f"{1 / params.telemetry_hz:g} s + mean delay {params.delay_mean_s:g} s + 3 x jitter "
               f"{params.delay_jitter_s:g} s. detect_age_<s> is derived from truly_failed_<s> and "
               "declared_failed_<s>. TARGETS gives no detection time; this bound is a proposal (UNCERTAIN)."),
        vacuous=lambda tr: max(float(np.max(tr[f"truly_failed_{s}"])) for s in SCOUT_IDS) < 0.5,
        reference=lambda tr: ref_detection(tr, b)))

    # (e) comms-loss recovery
    specs.append(Spec(
        id="comms_recovery", title="Coordinator hears every live scout again after a blackout",
        targets=("T-FAULT-3",), role=ROLE_SUPPLEMENTARY, units="s",
        formula=(f"always[0.1:{T_END}](fall(1000.0 * blackout >= 500.0) -> eventually[0:{_f(COMMS_REACQUIRE_S)}]"
                 f"(always[0:{_f(COMMS_HOLD_S)}](link_age_max <= {_f(COMMS_FRESH_S)})))"),
        notes="Research 05 section 4(e). +500 when vacuous (no blackout ended in the trace).",
        vacuous=lambda tr: len(_fall_times(tr["blackout"])) == 0, reference=ref_comms))

    # no false failure declaration (research 05 suggestion)
    specs.append(Spec(
        id="no_false_failure", title="A scout is declared failed only if it truly failed",
        targets=(), role=ROLE_SUPPLEMENTARY, units="boolean margin (+-0.5)",
        formula="always(" + " and ".join(
            f"((1000.0 * declared_failed_{s} >= 500.0) -> (truly_failed_{s} >= 0.5))" for s in SCOUT_IDS) + ")",
        notes="Suggested in research 05 section 4(e); not a TARGETS item.",
        vacuous=lambda tr: max(float(np.max(tr[f"declared_failed_{s}"])) for s in SCOUT_IDS) < 0.5,
        reference=ref_no_false_failure))
    return specs


SPEC_IDS = ("separation", "nfz", "coverage_tmax", "coverage_fault", "reassign", "reassign_event", "detection",
            "comms_recovery", "no_false_failure")


def formula_variables(formula: str, available) -> list[str]:
    """Signal names used in a formula (whole-word match)."""
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))
    return sorted(v for v in available if v in toks)


def isclose(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)
