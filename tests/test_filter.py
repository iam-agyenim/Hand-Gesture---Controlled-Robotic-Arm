import math

import numpy as np
import pytest

from gesturearm.filters import LandmarkSmoother, OneEuroFilter, smoothing_factor
from gesturearm.landmarks import Observation
from gesturearm.synthetic import make_hand


def test_smoothing_factor_matches_paper_formula():
    # alpha = 1 / (1 + tau / Te), tau = 1 / (2 pi fc)   (Casiez et al. 2012)
    te, fc = 1 / 30, 1.5
    tau = 1 / (2 * math.pi * fc)
    assert smoothing_factor(te, fc) == pytest.approx(1 / (1 + tau / te))


def test_first_sample_passes_through_and_constant_stays_constant():
    f = OneEuroFilter(1.0, 0.5, 1.0)
    assert f(3.0, 0.0) == pytest.approx(3.0)
    for i in range(1, 50):
        assert f(3.0, i / 30) == pytest.approx(3.0)


def test_reduces_jitter_on_a_still_noisy_signal():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 1 / 30)
    x = 0.5 + rng.normal(0, 0.003, len(t))
    f = OneEuroFilter(1.0, 20.0, 1.0)
    y = np.array([f(v, ti) for v, ti in zip(x, t)])
    assert np.std(y[10:]) < 0.5 * np.std(x[10:])


def test_higher_beta_means_less_lag_on_a_ramp():
    t = np.arange(0, 2, 1 / 30)
    x = 0.3 * t  # steady motion

    def final_error(beta):
        f = OneEuroFilter(1.0, beta, 1.0)
        y = [f(v, ti) for v, ti in zip(x, t)]
        return abs(x[-1] - y[-1])

    assert final_error(20.0) < final_error(0.0)


def test_works_elementwise_on_arrays_and_ignores_repeated_timestamps():
    f = OneEuroFilter(1.0, 0.0, 1.0)
    a = f(np.zeros((21, 3)), 0.0)
    b = f(np.ones((21, 3)), 0.1)
    assert b.shape == (21, 3) and np.all(b > 0) and np.all(b < 1)
    c = f(np.full((21, 3), 9.0), 0.1)  # same timestamp -> unchanged
    assert np.allclose(c, b)
    assert np.allclose(a, 0)


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        OneEuroFilter(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        OneEuroFilter(1.0, -1.0, 1.0)


def test_landmark_smoother_resets_when_hand_disappears():
    sm = LandmarkSmoother(1.0, 0.0, 1.0)
    sm(Observation(0.0, [make_hand((0.2, 0.5))]))
    sm(Observation(0.033, []))  # hand gone -> filter dropped
    out = sm(Observation(0.066, [make_hand((0.8, 0.5))]))
    # A fresh filter passes the first sample straight through (no smear from x=0.2).
    assert out.hands[0].palm_center()[0] == pytest.approx(0.8, abs=1e-9)
