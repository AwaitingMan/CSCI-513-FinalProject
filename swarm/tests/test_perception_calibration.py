import numpy as np
import pytest

from swarm.perception.calibration import (HeldOutSeedError, IsotonicConfidence, LookEvidence, PlattConfidence,
                                          UncalibratedConfidence, brier, fit_confidence_model, load_model,
                                          save_model)


def _synthetic(n, seed):
    """Looks whose true-person probability depends on mean score and hit ratio (a known generator)."""
    rng = np.random.default_rng(seed)
    ev, y = [], []
    for _ in range(n):
        real = rng.random() < 0.4
        nv = int(rng.integers(2, 7))
        nh = int(rng.binomial(nv, 0.85 if real else 0.35)) or 1
        s = float(np.clip(rng.beta(6, 2) if real else rng.beta(2.5, 3), 0.01, 0.99))
        ev.append(LookEvidence(nh, nv, s, min(s + 0.05, 1.0))); y.append(int(real))
    return ev, y


def test_uncalibrated_placeholder_in_range():
    m = UncalibratedConfidence()
    for e in _synthetic(200, 0)[0]:
        assert 0.0 <= m(e) <= 1.0


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_fit_improves_brier_on_fresh_data_and_is_calibrated(method):
    ev, y = _synthetic(3000, 1)
    m = fit_confidence_model(ev, y, seeds=[i % 20 for i in range(len(y))], heldout_seeds=range(100, 145), method=method)
    ev2, y2 = _synthetic(3000, 2)
    assert brier(m, ev2, y2) < brier(UncalibratedConfidence(), ev2, y2)
    p = np.array([m(e) for e in ev2]); y2 = np.array(y2)
    assert np.all((p > 0) & (p < 1))
    for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, 1.0)):      # reliability within 0.05 per bin
        sel = (p >= lo) & (p < hi)
        if sel.sum() > 100:
            assert abs(p[sel].mean() - y2[sel].mean()) < 0.05
    assert m.fit_seeds == list(range(20)) and m.heldout_seeds_declared[0] == 100


def test_heldout_seeds_refused():
    ev, y = _synthetic(100, 3)
    with pytest.raises(HeldOutSeedError):
        fit_confidence_model(ev, y, seeds=[5] * 99 + [101], heldout_seeds=[100, 101, 102])
    with pytest.raises(HeldOutSeedError):
        fit_confidence_model(ev, y, seeds=[5] * 100, heldout_seeds=[])


def test_isotonic_monotone_and_save_load(tmp_path):
    ev, y = _synthetic(1000, 4)
    for method in ("platt", "isotonic"):
        m = fit_confidence_model(ev, y, seeds=[0] * len(y), heldout_seeds=[100], method=method)
        p = tmp_path / f"{method}.json"
        save_model(m, p)
        m2 = load_model(p)
        assert type(m2) is type(m) and all(abs(m(e) - m2(e)) < 1e-12 for e in ev[:50])
    iso = fit_confidence_model(ev, y, seeds=[0] * len(y), heldout_seeds=[100], method="isotonic")
    assert np.all(np.diff(iso.y) >= -1e-12)
