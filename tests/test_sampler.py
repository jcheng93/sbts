"""Sampler tests: parity with the reference repo, shapes, edge cases."""

import numpy as np
import pytest
from helpers import multi_ar, toy_ar
from upstream_reference import (
    simulate_kernel_vectorized,
    simulate_kernel_vectorized_mark,
)

import sbts


def _shared_noise(P, N, n_pi, d, seed):
    return np.random.default_rng(seed).standard_normal((P, N, n_pi, d))


@pytest.mark.parametrize("d,h,delta", [(1, 0.05, 7 / 252), (1, 0.2, 1.0), (2, 0.5, 1.0)])
def test_matches_reference_full_past(d, h, delta):
    M, N, n_pi, P = 300, 5, 20, 6
    X = toy_ar(M)[:, :, None] if d == 1 else multi_ar(M, N, d, 0.8, 0.5)
    N = X.shape[1] - 1
    noise = _shared_noise(P, N, n_pi, d, 3)
    ours = sbts.simulate(X, P, h, delta, n_pi=n_pi, noise=noise)
    for p in range(P):
        ref = simulate_kernel_vectorized(N, M, d, X, n_pi, h, delta, noise[p].reshape(N * n_pi, d))
        np.testing.assert_allclose(ours[p], ref[1:], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("K", [1, 2, 3])
def test_matches_reference_markov(K):
    M, N, d, n_pi, P, h = 400, 6, 2, 20, 6, 0.8
    X = multi_ar(M, N, d, 0.5, 0.5, seed=4)
    noise = _shared_noise(P, N, n_pi, d, 5)
    ours = sbts.simulate(X, P, h, 1.0, n_pi=n_pi, markov_order=K, noise=noise)
    for p in range(P):
        ref = simulate_kernel_vectorized_mark(N, M, d, K, X, n_pi, h, 1.0, noise[p].reshape(N * n_pi, d))
        np.testing.assert_allclose(ours[p], ref[1:], rtol=1e-7, atol=1e-9)


def test_markov_order_N_equals_full_past():
    X = multi_ar(200, 5, 2, 0.5, 0.5)
    noise = _shared_noise(5, 5, 10, 2, 6)
    full = sbts.simulate(X, 5, 0.8, 1.0, n_pi=10, noise=noise)
    mark = sbts.simulate(X, 5, 0.8, 1.0, n_pi=10, markov_order=5, noise=noise)
    np.testing.assert_allclose(full, mark, rtol=1e-12)


def test_shapes():
    X1 = toy_ar(100)
    assert sbts.simulate(X1, 7, 0.1, 0.1, n_pi=5, seed=0).shape == (7, 3)
    X2 = multi_ar(100, 4, 2, 0.5, 0.5)
    assert sbts.simulate(X2, 7, 0.5, 1.0, n_pi=5, seed=0).shape == (7, 4, 2)
    assert sbts.simulate(X2, 7, 0.5, 1.0, n_pi=5, markov_order=1, seed=0).shape == (7, 4, 2)
    with pytest.raises(ValueError):
        sbts.simulate(X2, 7, 0.5, [1.0, 1.0], n_pi=5)  # wrong number of intervals


def test_tiny_bandwidth_no_nan():
    # h so small that past kernels are almost always zero -> drift falls back to 0
    out = sbts.simulate(toy_ar(200), 50, 1e-6, 7 / 252, n_pi=10, seed=0)
    assert np.all(np.isfinite(out))


def test_results_do_not_depend_on_core_count():
    X = toy_ar(300)
    a = sbts.simulate(X, 300, 0.05, 7 / 252, n_pi=10, seed=3, n_jobs=1)
    b = sbts.simulate(X, 300, 0.05, 7 / 252, n_pi=10, seed=3, n_jobs=4)
    np.testing.assert_array_equal(a, b)
    past = X[:20, 1:3]
    c = sbts.simulate_next(X, past, 30, 0.05, 7 / 252, n_pi=10, seed=3, n_jobs=1)
    e = sbts.simulate_next(X, past, 30, 0.05, 7 / 252, n_pi=10, seed=3, n_jobs=4)
    np.testing.assert_array_equal(c, e)


def test_seed_reproducible_and_batch_independent_shape():
    X = toy_ar(200)
    a = sbts.simulate(X, 20, 0.05, 7 / 252, n_pi=10, seed=42)
    b = sbts.simulate(X, 20, 0.05, 7 / 252, n_pi=10, seed=42)
    np.testing.assert_array_equal(a, b)
    c = sbts.simulate(X, 20, 0.05, 7 / 252, n_pi=10, seed=42, batch_size=7)
    assert c.shape == a.shape


def test_per_interval_delta_and_calibration():
    X = toy_ar(500)
    deltas = sbts.calibrate_deltati(X)
    assert deltas.shape == (3,) and np.all(deltas > 0)
    out = sbts.simulate(X, 10, 0.05, deltas, n_pi=10, seed=0)
    assert out.shape == (10, 3) and np.all(np.isfinite(out))
    Z, _scale = sbts.standardize(multi_ar(100, 4, 2, 0.5, 0.5))
    np.testing.assert_allclose(Z[:, 1:].reshape(-1, 2).std(0, ddof=1), 1.0)
