"""Unit tests for the drift and kernels against closed-form answers."""

import numpy as np

from sbts.drift import log_weights_tilde, sb_drift
from sbts.kernels import log_kernel


def test_single_data_path_gives_brownian_bridge_drift():
    # M = 1: the only candidate target is X_{i+1}, so the drift must be the
    # Brownian bridge pull (X_{i+1} - y) / (t_{i+1} - t), whatever y is.
    rng = np.random.default_rng(1)
    for d in (1, 3):
        x_next = rng.normal(size=(1, d))
        y = rng.normal(size=(5, d))
        x_start = rng.normal(size=(5, d))
        lwt = log_weights_tilde(np.zeros((5, 1)), x_start, x_next, delta=0.3)
        for rem in (0.3, 0.1, 1e-3):
            np.testing.assert_allclose(sb_drift(lwt, y, x_next, rem), (x_next - y) / rem, rtol=1e-12)


def test_drift_matches_direct_formula():
    # eq 4.1 written out naively, no log-space tricks
    rng = np.random.default_rng(2)
    P, M, d, delta, rem = 4, 50, 2, 0.5, 0.2
    x_next = rng.normal(size=(M, d))
    y = rng.normal(size=(P, d))
    x0 = rng.normal(size=(P, d))
    log_past = rng.normal(size=(P, M))
    got = sb_drift(log_weights_tilde(log_past, x0, x_next, delta), y, x_next, rem)
    for p in range(P):
        F = np.exp(-np.sum((x_next - y[p]) ** 2, 1) / (2 * rem) + np.sum((x_next - x0[p]) ** 2, 1) / (2 * delta))
        w = np.exp(log_past[p]) * F
        want = (w[:, None] * (x_next - y[p])).sum(0) / w.sum() / rem
        np.testing.assert_allclose(got[p], want, rtol=1e-10)


def test_no_neighbours_gives_zero_drift_not_nan():
    lwt = np.full((3, 10), -np.inf)
    a = sb_drift(lwt, np.zeros((3, 2)), np.ones((10, 2)), 0.1)
    assert np.all(a == 0)


def test_log_space_survives_what_linear_space_overflows():
    # |diff|^2 / (2 Delta) = 50 / 0.02 = 2500 -> exp overflows in float64
    x_next = np.array([[10.0], [-10.0]])
    y = np.zeros((1, 1))
    lwt = log_weights_tilde(np.zeros((1, 2)), y, x_next, delta=0.01)
    with np.errstate(over="raise"):
        a = sb_drift(lwt, y, x_next, rem=0.01)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(a, 0.0, atol=1e-9)  # symmetric targets cancel


def test_quartic_support_and_modes_agree_in_1d():
    diff = np.array([[0.0], [0.04], [0.05], [0.2]])
    r = log_kernel(diff, 0.05, mode="radial")
    p = log_kernel(diff, 0.05, mode="product")
    np.testing.assert_array_equal(r, p)
    assert np.isfinite(r[0]) and np.isfinite(r[1])
    assert r[2] == -np.inf and r[3] == -np.inf  # boundary excluded, as in reference
