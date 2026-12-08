"""Evaluation metrics and figures from the paper (Section 5).

Everything here is something the paper or Pham's slides use to judge
generated paths. Each function names the table or figure it reproduces.

Array convention (same as generate_paths.PathSet): ``data`` and ``gen`` are
(n_paths, N) arrays of values at dates t_1..t_N, without the start value.

Numbers
    marginal_table            Table 1, Section 5.1 marginal metrics
    ks_pvalues                Fig 5 (left)
    correlation_difference    Table 2
    correlation_difference_by_date   Fig 5 (right)
    covariance_matrices       Figs 7, 13
    quadratic_variation       Figs 8, 12
    hurst_estimate            Section 5.5
    predictive_score          Table 3
    bandwidth_mse             Section 5, bandwidth selection rule
    daily_returns, excess_kurtosis, tail_distribution   Fig 11
    deep_hedging              Table 4, Fig 14

Figures (each returns a matplotlib Figure)
    plot_pairwise             Fig 2
    plot_sample_paths         Figs 3, 6, 10
    plot_first_last           Fig 4
    plot_marginals_and_correlation   Fig 5
    plot_covariance           Figs 7, 13
    plot_quadratic_variation  Figs 8, 12
    plot_tail                 Fig 11
    plot_pnl                  Fig 14
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, kurtosis

# ---------------------------------------------------------------------------
# Marginal metrics (Section 5.1, Table 1, Fig 5 left)
# ---------------------------------------------------------------------------


def ks_pvalues(data, gen):
    """Two-sample Kolmogorov-Smirnov p-value at each date, shape (N,).

    p > 0.05 means we cannot reject that data and generator share that marginal.
    """
    data, gen = np.asarray(data), np.asarray(gen)
    return np.array([ks_2samp(data[:, j], gen[:, j]).pvalue for j in range(data.shape[1])])


def marginal_table(data, gen, q=(0.05, 0.95)):
    """Table 1: KS p-value, 5% and 95% quantiles (and mean) per date, data vs SBTS."""
    data, gen = np.asarray(data), np.asarray(gen)
    lo, hi = q
    idx = [f"X_t{j + 1}" for j in range(data.shape[1])]
    return pd.DataFrame(
        {
            "p-value": ks_pvalues(data, gen),
            f"q{int(lo * 100)}": np.quantile(data, lo, axis=0),
            f"q{int(lo * 100)} SBTS": np.quantile(gen, lo, axis=0),
            f"q{int(hi * 100)}": np.quantile(data, hi, axis=0),
            f"q{int(hi * 100)} SBTS": np.quantile(gen, hi, axis=0),
            "mean": data.mean(axis=0),
            "mean SBTS": gen.mean(axis=0),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# Correlation and covariance (Table 2, Fig 5 right, Figs 7 and 13)
# ---------------------------------------------------------------------------


def correlation_difference(data, gen):
    """Table 2: generated correlation matrix minus data correlation matrix, (N, N)."""
    return np.corrcoef(np.asarray(gen).T) - np.corrcoef(np.asarray(data).T)


def correlation_difference_by_date(data, gen):
    """Fig 5 (right): for each date i, mean and std over j != i of rho_hat_ij - rho_ij.

    The paper's text is terse ("the difference between rho_i and rho_hat_i
    where rho_i is the sum over j of the correlation between X_i and X_j, and
    plot its mean and standard deviation"). The figure shows an Average line
    and a Std band per marginal index, which is what this returns.
    Returns (mean, std), each shape (N,).
    """
    D = correlation_difference(data, gen)
    np.fill_diagonal(D, np.nan)
    return np.nanmean(D, axis=1), np.nanstd(D, axis=1)


def covariance_matrices(data, gen):
    """Figs 7 and 13: empirical covariance matrices of data and SBTS, each (N, N)."""
    return np.cov(np.asarray(data).T), np.cov(np.asarray(gen).T)


# ---------------------------------------------------------------------------
# Temporal dynamics (Figs 8, 12, Section 5.5)
# ---------------------------------------------------------------------------


def quadratic_variation(paths, x0=0.0):
    """Sum over the grid of |X_{t_{i+1}} - X_{t_i}|^2 per path, with X_{t_0} = x0.

    For price paths with S_0 included as the first column, pass x0=None.
    """
    P = np.asarray(paths, dtype=float)
    if x0 is not None:
        P = np.concatenate([np.full((len(P), 1), x0), P], axis=1)
    return np.sum(np.diff(P, axis=1) ** 2, axis=1)


def hurst_estimate(paths, x0=0.0):
    """Section 5.5: H_hat = 1/2 [1 - log(sum |dX|^2) / log N], one value per path.

    Only depends on step sizes, so any process with fBm-sized steps
    (a random walk included) gets the right value. Pair it with
    covariance_matrices before reading it as evidence.
    """
    N = np.asarray(paths).shape[1]
    return 0.5 * (1 - np.log(quadratic_variation(paths, x0)) / np.log(N))


# ---------------------------------------------------------------------------
# Predictive score (Table 3) and bandwidth selection (Section 5)
# ---------------------------------------------------------------------------


def predictive_score(predicted_mean, true_mean):
    """Table 3: mean absolute error between SBTS conditional mean and phi X_t."""
    return float(np.mean(np.abs(np.asarray(predicted_mean) - np.asarray(true_mean))))


def bandwidth_mse(X_train, test, bandwidths, deltati, n_samples=50, n_pi=100, markov_order=None, seed=0):
    """Section 5 bandwidth rule: MSE_h = (1/Q) sum_q |mean_l Yhat^{q,l}_{t_N} - Y^q_{t_N}|^2.

    For each h, generate n_samples values of the last date given the true
    first N-1 dates of each test path, average them, and compare with the
    true last value. Choose the h with the smallest MSE.

    X_train : (M, N+1[, d]) training data in sampler convention (column 0 = start).
    test    : (Q, N[, d]) held-out paths without the start value.
    Returns a pandas Series indexed by h.
    """
    from sbts.sampler import simulate_next

    test = np.asarray(test, dtype=float)
    out = {}
    for h in bandwidths:
        draws = simulate_next(X_train, test[:, :-1], n_samples, h, deltati, n_pi=n_pi,
                              markov_order=markov_order, seed=seed)
        pred = draws.mean(axis=1)
        err = (pred - test[:, -1]) ** 2
        out[h] = float(np.mean(err if err.ndim == 1 else err.sum(axis=-1)))
    return pd.Series(out, name="MSE_h").rename_axis("h")


# ---------------------------------------------------------------------------
# Returns (Fig 11)
# ---------------------------------------------------------------------------


def daily_returns(prices):
    """R_t = S_{t+1} / S_t - 1 for price paths (n, N+1), flattened."""
    S = np.asarray(prices, dtype=float)
    return (S[:, 1:] / S[:, :-1] - 1).ravel()


def excess_kurtosis(x):
    """Excess kurtosis (0 for a Gaussian), as quoted under Fig 11."""
    return float(kurtosis(np.asarray(x).ravel(), fisher=True))


def tail_distribution(returns):
    """Fig 11: x -> P(|R| >= x). Returns (x sorted ascending, probability)."""
    x = np.sort(np.abs(np.asarray(returns).ravel()))
    return x, 1.0 - np.arange(len(x)) / len(x)


# ---------------------------------------------------------------------------
# Deep hedging (Section 5.6, Table 4, Fig 14)
# ---------------------------------------------------------------------------


def deep_hedging(train_prices, val_prices, test_prices, sbts_prices, epochs=1000, lr=5e-3, hidden=32, seed=0):
    """Table 4: hedge an ATM call (S_T - S_0)^+ trained on real vs SBTS paths.

    For each training set (real train windows, SBTS paths) fit a premium p and
    a hedge Delta(t_i, S_{t_i}) by minimising E|PnL|^2, with
        PnL = p + sum_i Delta(t_i, S_{t_i}) (S_{t_{i+1}} - S_{t_i}) - (S_T - S_0)^+.
    The validation set picks the best epoch (the paper's Figure 9 feeds the
    validation backtest back into training). Delta is a small feed-forward
    network of (t, S), the form written in the paper; Pham's slides say LSTM.

    Price arrays are (n, N+1) with S_0 = 1 in column 0.
    Returns (table, pnl) where table matches Table 4 (premium, PnL mean and
    std on the model's own training set, validation and test) and pnl holds
    the PnL arrays for Fig 14.
    """
    import torch

    def tensor(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32)

    sets = {"val": tensor(val_prices), "test": tensor(test_prices)}
    rows, pnl = {}, {}
    for name, train in (("Data", tensor(train_prices)), ("SBTS", tensor(sbts_prices))):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(2, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )
        payoff = torch.clamp(train[:, -1] - train[:, 0], min=0)
        p = torch.nn.Parameter(payoff.mean().detach().clone())
        opt = torch.optim.Adam([*net.parameters(), p], lr=lr)
        best = (float("inf"), None, None)
        for epoch in range(epochs):
            opt.zero_grad()
            loss = (_pnl(net, p, train) ** 2).mean()
            loss.backward()
            opt.step()
            if epoch % 10 == 9:
                with torch.no_grad():
                    v = float((_pnl(net, p, sets["val"]) ** 2).mean())
                if v < best[0]:
                    best = (v, {k: t.clone() for k, t in net.state_dict().items()}, float(p.detach()))
        net.load_state_dict(best[1])
        with torch.no_grad():
            p.fill_(best[2])
            res = {"train": _pnl(net, p, train).numpy()}
            res.update({k: _pnl(net, p, S).numpy() for k, S in sets.items()})
        pnl[name] = res
        rows[name] = {
            ("", "Premium"): best[2],
            **{(lab, stat): f(res[k]) for k, lab in (("train", "Training Set"), ("val", "Validation Set"),
                                                     ("test", "Test Set"))
               for stat, f in (("Mean", np.mean), ("Std", np.std))},
        }
    table = pd.DataFrame(rows).T
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table, pnl


def _pnl(net, p, S):
    import torch

    n, Np1 = S.shape
    t = torch.linspace(0, 1, Np1)[:-1].expand(n, -1)
    delta = net(torch.stack([t, S[:, :-1]], dim=-1)).squeeze(-1)
    gains = (delta * (S[:, 1:] - S[:, :-1])).sum(dim=1)
    return p + gains - torch.clamp(S[:, -1] - S[:, 0], min=0)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_pairwise(data, gen, labels=None):
    """Fig 2: joint density of each pair (X_ti, X_tj), data contours over SBTS fill."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    data, gen = np.asarray(data), np.asarray(gen)
    N = data.shape[1]
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    labels = labels or [f"$X_{{t_{k + 1}}}$" for k in range(N)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs), 4))
    for ax, (i, j) in zip(np.atleast_1d(axes), pairs, strict=True):
        sns.kdeplot(x=gen[:, i], y=gen[:, j], ax=ax, levels=8, fill=True, cmap="Reds", alpha=0.7)
        sns.kdeplot(x=data[:, i], y=data[:, j], ax=ax, levels=8, color="navy", linewidths=0.9)
        ax.set_xlabel(labels[i])
        ax.set_ylabel(labels[j])
    np.atleast_1d(axes)[0].plot([], [], c="navy", label="Data")
    np.atleast_1d(axes)[0].fill_between([], [], color="tomato", label="SBTS")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    return fig


def plot_sample_paths(data, gen, ylabel="Data", ylim=None, x0=0.0, n=4, seed=0):
    """Figs 3, 6, 10: n random data paths (left) and n SBTS paths (right)."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, Z, lab in ((axes[0], np.asarray(data), ylabel), (axes[1], np.asarray(gen), "SBTS")):
        for k in rng.choice(len(Z), n, replace=False):
            ax.plot(np.r_[x0, Z[k]], lw=1.2)
        ax.axhline(x0, ls="--", c="k", lw=0.8)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel("time")
        ax.set_ylabel(lab)
    fig.tight_layout()
    return fig


def plot_first_last(data, gen):
    """Fig 4: scatter of (X_t1, X_tN), data vs SBTS."""
    import matplotlib.pyplot as plt

    data, gen = np.asarray(data), np.asarray(gen)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.scatter(data[:, 0], data[:, -1], c="k", s=10, label="Data")
    ax.scatter(gen[:, 0], gen[:, -1], c="red", marker="*", s=14, label="SBTS")
    ax.set_xlabel("$X_{t_1}$")
    ax.set_ylabel("$X_{t_N}$")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_marginals_and_correlation(data, gen):
    """Fig 5: KS p-value per marginal (left), correlation difference by date (right)."""
    import matplotlib.pyplot as plt

    ks = ks_pvalues(data, gen)
    mu, sd = correlation_difference_by_date(data, gen)
    idx = np.arange(1, len(ks) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].scatter(idx, ks * 100, marker="*", c="k")
    axes[0].axhline(10, ls="--", c="r")
    axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("Marginal index")
    axes[0].set_ylabel("p-value (%)")
    axes[1].plot(idx, mu * 100, c="k", label="Average")
    axes[1].fill_between(idx, (mu - sd) * 100, (mu + sd) * 100, color="red", alpha=0.4, label="Std")
    axes[1].set_ylim(-10, 10)
    axes[1].set_xlabel("Marginal index")
    axes[1].set_ylabel("Correlation (%)")
    axes[1].legend()
    fig.tight_layout()
    return fig


def plot_covariance(data, gen, left_title="Data", vmax=None):
    """Figs 7 and 13: covariance heatmaps, data (left) and SBTS (right), shared scale."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    Cd, Cg = covariance_matrices(data, gen)
    vmax = vmax if vmax is not None else max(Cd.max(), Cg.max())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, C, title in ((axes[0], Cd, left_title), (axes[1], Cg, "SBTS")):
        sns.heatmap(C, ax=ax, cmap="rocket", vmin=0, vmax=vmax, square=True, xticklabels=False, yticklabels=False)
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_quadratic_variation(qv_data, qv_gen, data_label="Data", xlabel="Q"):
    """Figs 8 and 12: histograms with density curves of the quadratic variation."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    bins = np.histogram_bin_edges(np.r_[qv_data, qv_gen], 35)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    sns.histplot(qv_gen, bins=bins, stat="density", color="grey", alpha=0.7, kde=True, label="SBTS", ax=ax)
    sns.histplot(qv_data, bins=bins, stat="density", color="red", alpha=0.4, kde=True, label=data_label, ax=ax)
    ax.set_xlabel(xlabel)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_tail(data_prices, gen_prices, seed=0):
    """Fig 11: log-log tail P(|R| >= x) for data, SBTS, and a Gaussian with the data's std."""
    import matplotlib.pyplot as plt

    rd, rg = daily_returns(data_prices), daily_returns(gen_prices)
    rn = np.random.default_rng(seed).normal(0, rd.std(), rd.size)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for r, lab, c in ((rd, "Data", "olive"), (rg, "SBTS", "red"), (rn, "Gaussian", "purple")):
        x, p = tail_distribution(r)
        ax.step(x, p, where="post", label=lab, c=c)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$P(|R| \geq x)$")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_pnl(pnl):
    """Fig 14: PnL densities of the Data- and SBTS-trained hedges, on validation and test."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((axes[0], "val", "Validation set"), (axes[1], "test", "Test set")):
        for name, color in (("Data", "tab:blue"), ("SBTS", "tab:orange")):
            sns.kdeplot(pnl[name][key], ax=ax, fill=True, alpha=0.5, color=color, label=name)
        ax.set_xlabel("PnL")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    return fig
