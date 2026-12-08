"""Tests for sbts.generate_paths and the conditional samplers."""

import numpy as np
import pandas as pd
import pytest

import sbts
from sbts import generate_paths as g

# --- data generators -------------------------------------------------------

def test_toy_ar_follows_its_equations():
    X = g.toy_ar_data(20000, seed=3)
    assert X.shape == (20000, 4) and np.all(X[:, 0] == 0)
    np.testing.assert_allclose(X[:, 1].mean(), 0.7, atol=0.003)
    np.testing.assert_allclose(np.std(X[:, 2] + X[:, 1]), 0.05, rtol=0.03)
    np.testing.assert_allclose(np.std(X[:, 3] + X[:, 2] - np.sqrt(np.abs(X[:, 1]))), 0.05, rtol=0.03)


def test_fbm_covariance_matches_theory():
    H, N = 0.1, 10
    X = g.fbm_data(40000, N, H, seed=1)[:, 1:]
    t = np.arange(1, N + 1) / N
    cov = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    np.testing.assert_allclose(np.cov(X.T), cov, atol=0.03)


def test_fbm_quadratic_variation_matches_paper_figure():
    # paper Fig 8 centres near 26 for N = 60, H = 0.1; theory N^(1-2H) = 26.4
    X = g.fbm_data(2000, 60, 0.1, seed=2)
    qv = np.sum(np.diff(X, axis=1) ** 2, axis=1)
    np.testing.assert_allclose(qv.mean(), 60**0.8, rtol=0.03)


def test_garch_scale_matches_paper_figure():
    # sigma ~ sqrt(5), times eps std 0.1 -> X std ~ 0.224; Fig 3 paths within +-0.8
    X = g.garch_data(5000, 60, seed=1)
    assert X.shape == (5000, 61) and np.all(X[:, 0] == 0)
    np.testing.assert_allclose(X[:, 1:].std(), np.sqrt(5 / (1 - 0.5 * 0.01)) * 0.1, rtol=0.02)


def test_multi_ar_stationary_variance():
    phi, sigma = 0.5, 0.8
    X = g.multi_ar_data(20000, 30, 2, phi, sigma, seed=1)
    np.testing.assert_allclose(X[:, -1].var(axis=0), 1 / (1 - phi**2), rtol=0.05)
    np.testing.assert_allclose(np.corrcoef(X[:, -1].T)[0, 1], sigma, atol=0.02)


def test_log_return_windows_and_prices_round_trip():
    s = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 100))) * 50)
    X = g.log_return_windows(s, N=10)
    assert X.shape == (90, 11)  # 100 prices -> 99 returns -> 90 windows and np.all(X[:, 0] == 0)
    P = g.returns_to_prices(X[:, 1:])
    np.testing.assert_allclose(P[0], s.values[:11] / s.values[0], rtol=1e-12)
    np.testing.assert_allclose(P[5], s.values[5:16] / s.values[5], rtol=1e-12)


# --- conditional sampling ----------------------------------------------------

def test_simulate_next_single_data_path_lands_on_it():
    X = np.array([[0.0, 0.3, -0.2, 0.5]])
    draws = sbts.simulate_next(X, np.array([[0.3, -0.2]]), 2000, 0.1, 0.05, n_pi=200, seed=0)
    assert draws.shape == (1, 2000)
    np.testing.assert_allclose(draws.mean(), 0.5, atol=2e-3)
    assert draws.std() < 0.03  # only last-step Euler noise, sqrt(0.05/200) = 0.016


def test_simulate_next_matches_kernel_weighted_mean():
    # In continuous time the bridge lands on a data value X^m_3 with probability
    # proportional to its past kernel weight, so the draws' mean is the
    # Nadaraya-Watson mean of X_3 given (X1, X2).
    X = g.toy_ar_data(1000)
    past = X[:5, 1:3]
    draws = sbts.simulate_next(X, past, 4000, 0.05, 7 / 252, seed=0)
    from sbts.kernels import log_kernel
    lk = sum(log_kernel(X[None, :, j, None] - past[:, None, j - 1, None], 0.05) for j in (1, 2))
    w = np.exp(lk - lk.max(axis=1, keepdims=True))
    nw = (w @ X[:, 3]) / w.sum(axis=1)
    se = draws.std(axis=1) / np.sqrt(4000)
    assert np.all(np.abs(draws.mean(axis=1) - nw) < 4 * se + 2e-3)


def test_simulate_next_empty_past_is_first_date():
    X = g.toy_ar_data(500)
    draws = sbts.simulate_next(X, np.zeros((3, 0)), 1000, 0.05, 7 / 252, seed=0)
    np.testing.assert_allclose(draws.mean(), X[:, 1].mean(), atol=0.01)


# --- generate_* wrappers (small, fast settings) ------------------------------

@pytest.mark.parametrize(
    "fn,kw,shape",
    [
        (g.generate_toy_ar, {"M": 200, "n_paths": 20, "n_pi": 10}, (20, 3)),
        (g.generate_multi_ar, {"M": 200, "n_paths": 20, "N": 6, "n_pi": 10}, (20, 6, 2)),
        (g.generate_garch, {"M": 200, "n_paths": 20, "N": 8, "n_pi": 10}, (20, 8)),
        (g.generate_fbm, {"M": 200, "n_paths": 20, "N": 8, "n_pi": 10}, (20, 8)),
    ],
)
def test_generate_wrappers(fn, kw, shape):
    res = fn(**kw)
    assert res.generated.shape == shape
    assert res.data.shape[1:] == shape[1:]
    assert np.all(np.isfinite(res.generated)) and res.seconds >= 0
    assert res.params["n_paths"] == shape[0]


def test_predict_multi_ar_shapes():
    res = g.predict_multi_ar(M=200, N=5, n_test=4, n_samples=10, n_pi=10)
    assert res.data.shape == (4, 5, 2)
    assert res.generated.shape == res.extra["target"].shape == (4, 4, 2)


# --- fBm regression: new default works, paper's setting degenerates ----------

def _inc_lag1(Z):
    inc = np.diff(np.concatenate([np.zeros((len(Z), 1)), Z], axis=1), axis=1)
    return np.mean([np.corrcoef(inc[:, j], inc[:, j + 1])[0, 1] for j in range(Z.shape[1] - 1)])


def test_fbm_markov3_keeps_variance_and_roughness():
    res = g.generate_fbm(M=600, N=20, n_paths=300, n_pi=40, h=0.5, markov_order=3)
    var_last = res.generated[:, -1].var()
    assert 0.6 < var_last < 1.6, var_last          # data: about 1
    assert _inc_lag1(res.generated) < -0.3          # theory -0.43; a random walk gives 0


def test_fbm_paper_setting_degenerates_to_random_walk():
    # Documents the failure: no neighbours after a few dates -> drift 0 -> variance grows like N * Delta
    res = g.generate_fbm(M=600, N=20, n_paths=300, n_pi=40)  # paper defaults
    assert res.generated[:, -1].var() > 3
    assert abs(_inc_lag1(res.generated)) < 0.15
