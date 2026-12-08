"""Tests for sbts.metrics against hand-checkable answers."""

import matplotlib

matplotlib.use("Agg")
import numpy as np

from sbts import metrics as mt
from sbts.generate_paths import fbm_data, toy_ar_data

RNG = np.random.default_rng(0)


def test_ks_and_marginal_table():
    a = RNG.normal(size=(2000, 3))
    b = RNG.normal(size=(2000, 3))
    c = b + np.array([0.0, 0.0, 0.5])  # shift only the last date
    p = mt.ks_pvalues(a, c)
    assert p[0] > 0.01 and p[1] > 0.01 and p[2] < 1e-6
    tab = mt.marginal_table(a, b)
    assert list(tab.index) == ["X_t1", "X_t2", "X_t3"]
    assert {"p-value", "q5", "q5 SBTS", "q95", "q95 SBTS"} <= set(tab.columns)
    np.testing.assert_allclose(tab["q5"], np.quantile(a, 0.05, axis=0))


def test_correlation_difference():
    a = RNG.normal(size=(500, 4))
    np.testing.assert_allclose(mt.correlation_difference(a, a), 0, atol=1e-12)
    mu, sd = mt.correlation_difference_by_date(a, a[::-1])
    assert mu.shape == sd.shape == (4,)


def test_quadratic_variation_by_hand():
    np.testing.assert_allclose(mt.quadratic_variation([[1.0, 3.0]]), [1 + 4])
    np.testing.assert_allclose(mt.quadratic_variation([[2.0, 1.0, 3.0]], x0=None), [1 + 4])


def test_hurst_recovers_H_on_true_fbm():
    for H in (0.1, 0.3):
        X = fbm_data(3000, 60, H, seed=1)[:, 1:]
        np.testing.assert_allclose(mt.hurst_estimate(X).mean(), H, atol=0.01)


def test_predictive_score_and_returns():
    assert mt.predictive_score([1.0, 2.0], [1.5, 1.0]) == 0.75
    S = np.array([[1.0, 1.1, 0.99]])
    np.testing.assert_allclose(mt.daily_returns(S), [0.1, -0.1])
    assert abs(mt.excess_kurtosis(RNG.normal(size=200000))) < 0.05
    x, p = mt.tail_distribution([0.3, -0.1, 0.2])
    np.testing.assert_allclose(x, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(p, [1.0, 2 / 3, 1 / 3])


def test_bandwidth_mse_prefers_sensible_h():
    X = toy_ar_data(800, seed=0)
    test = toy_ar_data(60, seed=5)[:, 1:]
    mse = mt.bandwidth_mse(X, test, [0.005, 0.05], 7 / 252, n_samples=20, n_pi=30)
    assert list(mse.index) == [0.005, 0.05]
    assert mse[0.05] < mse[0.005]  # tiny h has no neighbours -> drift 0 -> bad predictions


def test_deep_hedging_runs_and_hedges():
    # GBM-like paths: a fitted hedge must beat holding no hedge at all
    def gbm(n, seed):
        r = np.random.default_rng(seed).normal(0.0, 0.015, (n, 20))
        S = np.ones((n, 21))
        S[:, 1:] = np.exp(np.cumsum(r, axis=1))
        return S

    tr, va, te, sb = gbm(400, 1), gbm(100, 2), gbm(100, 3), gbm(400, 4)
    table, pnl = mt.deep_hedging(tr, va, te, sb, epochs=200)
    assert list(table.index) == ["Data", "SBTS"]
    assert table.shape == (2, 7)
    payoff = np.maximum(te[:, -1] - 1, 0)
    unhedged_std = np.std(payoff.mean() - payoff)
    assert np.std(pnl["Data"]["test"]) < 0.6 * unhedged_std


def test_plots_return_figures():
    a, b = RNG.normal(size=(200, 3)), RNG.normal(size=(200, 3))
    S = np.exp(np.cumsum(RNG.normal(0, 0.01, (50, 11)), axis=1))
    figs = [
        mt.plot_pairwise(a, b),
        mt.plot_sample_paths(a, b),
        mt.plot_first_last(a, b),
        mt.plot_marginals_and_correlation(a, b),
        mt.plot_covariance(a, b),
        mt.plot_quadratic_variation(mt.quadratic_variation(a), mt.quadratic_variation(b)),
        mt.plot_tail(S, S),
        mt.plot_pnl({"Data": {"val": a[:, 0], "test": a[:, 1]}, "SBTS": {"val": b[:, 0], "test": b[:, 1]}}),
    ]
    assert all(hasattr(f, "savefig") for f in figs)
