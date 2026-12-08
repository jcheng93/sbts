"""Path generation for every experiment in the paper (Section 5).

Each experiment has two kinds of function:

* ``*_data()`` builds the real or simulated input data, shape (M, N+1[, d])
  with column 0 = the shared start value (0), the convention the sampler uses.
* ``generate_*()`` runs SBTS on that data and returns a PathSet holding the
  data, the generated paths, the settings used and the runtime.

Other files (metrics, notebooks, hedging) import from here, for example::

    from sbts.generate_paths import generate_garch
    res = generate_garch()
    res.data.shape, res.generated.shape   # (1000, 60), (1000, 60)

Defaults are the paper's settings. Where the paper is silent, the choice and
its source are written next to the parameter.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sbts.sampler import calibrate_deltati, simulate, simulate_next, standardize

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class PathSet:
    """Real and generated paths for one experiment.

    data : real paths with the start column dropped, (M, N) or (M, N, d).
    generated : SBTS paths, (n_paths, N) or (n_paths, N, d).
    params : every setting used, so results can be reproduced.
    seconds : wall time of the SBTS generation step only.
    extra : experiment-specific outputs (prices, splits, predictions).
    """

    name: str
    data: np.ndarray
    generated: np.ndarray
    params: dict
    seconds: float
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def toy_ar_data(M=1000, seed=0):
    """Section 5.2. X1 = 0.7 + e1, X2 = -X1 + e2, X3 = -X2 + sqrt|X1| + e3.

    Noise std 0.1, 0.05, 0.05. Returns (M, 4), column 0 = 0.
    """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((M, 3)) * np.array([0.1, 0.05, 0.05])
    X = np.zeros((M, 4))
    X[:, 1] = 0.7 + e[:, 0]
    X[:, 2] = -X[:, 1] + e[:, 1]
    X[:, 3] = -X[:, 2] + np.sqrt(np.abs(X[:, 1])) + e[:, 2]
    return X


def multi_ar_data(M=1000, N=24, d=2, phi=0.8, sigma=0.8, seed=0):
    """Section 5.3. X_{t+1} = phi X_t + e, e ~ N(0, sigma 1_d + (1 - sigma) I_d).

    N = 24 is the TimeGAN sequence length (Yoon et al. 2019); the paper does
    not state N. Returns (M, N+1, d), column 0 = 0.
    """
    rng = np.random.default_rng(seed)
    cov = sigma * np.ones((d, d)) + (1 - sigma) * np.eye(d)
    eps = rng.multivariate_normal(np.zeros(d), cov, size=(M, N))
    X = np.zeros((M, N + 1, d))
    for t in range(1, N + 1):
        X[:, t] = phi * X[:, t - 1] + eps[:, t - 1]
    return X


def garch_data(M=1000, N=60, alpha=(5.0, 0.4, 0.1), eps_std=0.1, burn_in=50, seed=0):
    """Section 5.4. X_{t+1} = sigma_{t+1} e, sigma^2_{t+1} = a0 + a1 X_t^2 + a2 X_{t-1}^2.

    The paper writes e ~ N(0, 0.1). The reference repo (utils/data_generation.py)
    uses 0.1 as the STANDARD DEVIATION, and that reproduces the paper's Figure 3
    scale (paths within about +-0.6), so we do the same. Returns (M, N+1).
    """
    rng = np.random.default_rng(seed)
    a0, a1, a2 = alpha
    x, x_prev = np.zeros(M), np.zeros(M)
    out = np.zeros((M, N + 1))
    for t in range(burn_in + N):
        sig = np.sqrt(a0 + a1 * x**2 + a2 * x_prev**2)
        x_prev, x = x, sig * eps_std * rng.standard_normal(M)
        if t >= burn_in:
            out[:, t - burn_in + 1] = x
    return out


def fbm_data(M=1000, N=60, H=0.1, T=1.0, seed=0):
    """Section 5.5. Fractional Brownian motion on t_i = i T / N, exact (Cholesky).

    T = 1 matches the paper's Figure 8: E[quadratic variation] = N^(1-2H),
    about 26 for N = 60, H = 0.1. Returns (M, N+1), column 0 = 0.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, N + 1) * (T / N)
    cov = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    L = np.linalg.cholesky(cov)
    X = np.zeros((M, N + 1))
    X[:, 1:] = rng.standard_normal((M, N)) @ L.T
    return X


def apple_prices(start="2007-01-01", end="2020-01-30", cache=True):
    """AAPL daily adjusted close from yfinance, cached as CSV in data/ (git-ignored).

    Returns a pandas Series indexed by date. ``end`` is inclusive.
    """
    import pandas as pd

    path = DATA_DIR / f"aapl_{start}_{end}.csv"
    if cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download("AAPL", start=start, end=end_excl, auto_adjust=True, progress=False)
    s = df["Close"].squeeze("columns").dropna().rename("AAPL")
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        s.to_csv(path)
    return s


def log_return_windows(prices, N=60):
    """Sliding windows of N daily log-returns, shape (W, N+1), column 0 = 0.

    Same convention as the reference repo's demo: SBTS models the vector of
    daily log-returns, and prices are rebuilt with S_t = S_0 exp(cumsum).
    """
    r = np.diff(np.log(np.asarray(prices, dtype=float)))
    W = len(r) - N + 1
    if W < 1:
        raise ValueError("not enough prices for one window")
    X = np.zeros((W, N + 1))
    X[:, 1:] = np.lib.stride_tricks.sliding_window_view(r, N)
    return X


def returns_to_prices(R, s0=1.0):
    """Log-return paths (n, N) -> price paths (n, N+1) starting at s0."""
    R = np.asarray(R, dtype=float)
    S = np.empty((R.shape[0], R.shape[1] + 1))
    S[:, 0] = s0
    S[:, 1:] = s0 * np.exp(np.cumsum(R, axis=1))
    return S


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_toy_ar(M=1000, n_paths=1000, h=0.05, n_pi=100, deltati=7 / 252, data_seed=0, seed=1):
    """Section 5.2 toy AR. Delta = 7/252 follows the authors' code; it reproduces Table 1."""
    X = toy_ar_data(M, data_seed)
    return _run("toy_ar", X, n_paths, h, deltati, n_pi, seed, data_seed=data_seed)


def generate_multi_ar(
    phi=0.8, sigma=0.8, d=2, N=24, M=1000, n_paths=1000, h=0.5, n_pi=100, markov_order=1, data_seed=0, seed=1
):
    """Section 5.3 multivariate AR, unconditional paths.

    Data are standardised per component and Delta = 1 (Pham's slides, slide 12).
    Generated paths are mapped back to the original scale. markov_order = 1
    because the model is Markov (paper Remark 3.4). h = 0.5 follows the
    reference repo's demo; the paper does not give h for this experiment.
    """
    X = multi_ar_data(M, N, d, phi, sigma, data_seed)
    Z, scale = standardize(X)
    t = time.perf_counter()
    G = simulate(Z, n_paths, h, 1.0, n_pi=n_pi, markov_order=markov_order, seed=seed) * scale
    return PathSet(
        "multi_ar", X[:, 1:], G,
        {"phi": phi, "sigma": sigma, "d": d, "N": N, "M": M, "n_paths": n_paths, "h": h, "n_pi": n_pi, "deltati": 1.0,
             "markov_order": markov_order, "standardized": True, "data_seed": data_seed, "seed": seed},
        time.perf_counter() - t, {"scale": scale},
    )


def predict_multi_ar(
    phi=0.8, sigma=0.8, d=2, N=24, M=1000, n_test=100, n_samples=50, h=0.5, n_pi=100,
    markov_order=1, data_seed=0, test_seed=99, seed=1,
):
    """Section 5.3 predictive setup: SBTS conditional means on held-out paths.

    For each test path and each date t = 1..N-1, generate n_samples draws of
    X_{t+1} given the true past and average them. The paper compares this
    with the true conditional mean phi X_t (Table 3, MAE).

    Returns a PathSet with
      data      : test paths, (n_test, N, d)
      generated : simulated conditional means, (n_test, N-1, d)
      extra     : target = phi X_t, the true conditional mean, (n_test, N-1, d)
    """
    X = multi_ar_data(M, N, d, phi, sigma, data_seed)
    Z, scale = standardize(X)
    test = multi_ar_data(n_test, N, d, phi, sigma, test_seed)[:, 1:] / scale
    sim = np.empty((n_test, N - 1, d))
    t0 = time.perf_counter()
    for i in range(1, N):
        draws = simulate_next(Z, test[:, :i], n_samples, h, 1.0, n_pi=n_pi, markov_order=markov_order,
                              seed=None if seed is None else seed + i)
        sim[:, i - 1] = draws.mean(axis=1)
    secs = time.perf_counter() - t0
    test_orig = test * scale
    params = {"phi": phi, "sigma": sigma, "d": d, "N": N, "M": M, "n_test": n_test, "n_samples": n_samples,
              "h": h, "n_pi": n_pi, "markov_order": markov_order, "data_seed": data_seed,
              "test_seed": test_seed, "seed": seed}
    return PathSet("multi_ar_predict", test_orig, sim * scale, params, secs, {"target": phi * test_orig[:, :-1]})


def generate_garch(M=1000, N=60, n_paths=1000, h=0.2, n_pi=100, deltati="calibrate", data_seed=0, seed=1):
    """Section 5.4 GARCH. Paper: M = 1000, N = 60, h = 0.2, N_pi = 100.

    The paper does not give Delta; "calibrate" uses Delta_i = Var(X_{i+1} - X_i)
    (slide 12).
    """
    X = garch_data(M, N, seed=data_seed)
    return _run("garch", X, n_paths, h, deltati, n_pi, seed, data_seed=data_seed)


def generate_fbm(
    M=1000, N=60, H=0.1, n_paths=1000, h=0.05, n_pi=100, markov_order=None, deltati="calibrate", data_seed=0, seed=1
):
    """Section 5.5 fBm. Paper: H = 0.1, M = 1000, N = 60, h = 0.05, N_pi = 100, full past.

    Warning: with the paper's setting a typical generated path has no data
    path within h after date 3, so the drift falls back to 0 and the output
    is a random walk (variance at t = 1 near 26 instead of 1). The quadratic
    variation and Hurst estimate still match, because they only see step sizes.

    h=0.5, markov_order=3 (condition on the last 3 dates) fixes the marginals,
    the variance and the roughness, but loses covariance between dates more
    than about 10 apart.

    Delta as in generate_garch.
    """
    X = fbm_data(M, N, H, seed=data_seed)
    return _run("fbm", X, n_paths, h, deltati, n_pi, seed, markov_order=markov_order, data_seed=data_seed, H=H)


def generate_apple(
    start="2010-01-01", end="2020-01-30", N=60, n_paths=1000, h=0.05, n_pi=100, deltati="calibrate", seed=1
):
    """Section 5.6 Apple, the generative part (Figures 10-13).

    2010-01-01 to 2020-01-30 with N = 60 gives about 2,500 windows, the paper's
    M = 2500. Generated log-returns are in .generated; price paths with
    S_0 = 1 are in .extra["data_prices"] and .extra["generated_prices"].
    """
    X = log_return_windows(apple_prices(start, end), N)
    res = _run("apple", X, n_paths, h, deltati, n_pi, seed, start=start, end=end)
    res.extra.update(data_prices=returns_to_prices(res.data), generated_prices=returns_to_prices(res.generated))
    return res


def generate_hedging_paths(
    start="2007-01-01", train_end="2017-12-31", val_end="2018-12-31", end="2020-01-30",
    N=60, n_paths=None, h=0.05, n_pi=100, deltati="calibrate", seed=1,
):
    """Section 5.6 deep hedging inputs: real and SBTS price paths, split by date.

    Chronological split from the paper: train 2007-2017, validation 2018,
    test 2019-01-01 to 2020-01-30 (the paper prints the validation end as
    "2028", a typo). No window crosses a split boundary. SBTS is fitted on the
    TRAIN windows only, so nothing from 2018 onward leaks into the synthetic data.

    Returns a PathSet with
      data      : train log-return windows, (W_train, N)
      generated : SBTS log-return paths, (n_paths, N)
      extra     : price paths with S_0 = 1, shape (n, N+1), under keys
                  train_prices, val_prices, test_prices, sbts_prices.
    This is everything the hedging network needs. Training that network
    (premium p plus Delta network, loss E|PnL|^2) is not done here.
    """
    import pandas as pd

    prices = apple_prices(start, end)
    idx = prices.index
    parts = {
        "train": prices[idx <= pd.Timestamp(train_end)],
        "val": prices[(idx > pd.Timestamp(train_end)) & (idx <= pd.Timestamp(val_end))],
        "test": prices[idx > pd.Timestamp(val_end)],
    }
    windows = {k: log_return_windows(v, N) for k, v in parts.items()}
    Xtr = windows["train"]
    if n_paths is None:
        n_paths = len(Xtr)
    res = _run("hedging", Xtr, n_paths, h, deltati, n_pi, seed, start=start, train_end=train_end,
               val_end=val_end, end=end)
    res.extra.update(
        train_prices=returns_to_prices(windows["train"][:, 1:]),
        val_prices=returns_to_prices(windows["val"][:, 1:]),
        test_prices=returns_to_prices(windows["test"][:, 1:]),
        sbts_prices=returns_to_prices(res.generated),
    )
    return res


def _run(name, X, n_paths, h, deltati, n_pi, seed, markov_order=None, **info):
    """Resolve Delta, run the sampler, time it, package the result."""
    if isinstance(deltati, str):
        if deltati != "calibrate":
            raise ValueError("deltati must be a number, an array, or 'calibrate'")
        delta_used = calibrate_deltati(X)
    else:
        delta_used = deltati
    t = time.perf_counter()
    G = simulate(X, n_paths, h, delta_used, n_pi=n_pi, markov_order=markov_order, seed=seed)
    secs = time.perf_counter() - t
    params = dict(M=X.shape[0], N=X.shape[1] - 1, n_paths=n_paths, h=h, n_pi=n_pi,
                  deltati=deltati, markov_order=markov_order, seed=seed, **info)
    return PathSet(name, X[:, 1:], G, params, secs, {"deltati_used": np.asarray(delta_used)})
