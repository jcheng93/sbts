# `sbts` package

This folder holds all the code. The package has two layers:

- **The algorithm**: `kernels.py`, `drift.py`, `sampler.py`. These files know nothing about the experiments.
- **The experiments**: `generate_paths.py` makes the paths, and `metrics.py` measures them.

```
generate_paths.py  ──calls──>  sampler.py  ──calls──>  drift.py, kernels.py
        │
        └── returns PathSet ──>  metrics.py  ──>  notebook tables and figures
```

## Data convention

All functions use the same array shape:

- Input data `X` has shape `(M, N+1, d)` or `(M, N+1)`.
  `M` is the number of observed paths, `N` is the number of dates, and `d` is the dimension.
- Column 0 is the start value, the same for every path (0 for log-returns).
- Generated paths have shape `(n_paths, N, d)` or `(n_paths, N)`. They do not include column 0.

The reference repo uses the same convention.

## How SBTS works, in short

For each generated path and each date `t_i`:

1. **Weigh the observed paths** (`kernels.py`). Give each observed path a weight.
   The weight is large when its past values are close to the generated path's past values, and 0 when they are more than `h` away.
2. **Estimate the drift** (`drift.py`). Use the weights to compute a push toward the observed values at the next date `t_{i+1}`.
   The push grows as time runs out in the interval, so the path arrives at a plausible next value.
3. **Take Euler steps** (`sampler.py`). Split the interval into `n_pi` small steps.
   At each step, add the drift times the step length, plus Gaussian noise.

Repeat for every date. The result is one new path.

`markov_order=K` changes step 1. The weights then compare only the last `K` dates instead of the full past.
With a long full past, almost no observed path stays within `h`, so `markov_order` matters for long series.

## Algorithm files

### `kernels.py` (paper eq 4.1)

| Function | Purpose |
|---|---|
| `log_kernel(diff, h, kernel="quartic", mode="radial")` | Log weight for an array of differences. This is the function the sampler uses. |
| `log_quartic(sq_dist, h)` | Log of the quartic kernel `(h^2 - r^2)^2` inside `r < h`, `-inf` outside. |
| `log_gaussian(sq_dist, h)` | Log of the Gaussian kernel. Never zero. Not used by default. |

- `mode="radial"` applies the kernel to the distance between whole vectors. The reference repo does this. It is the default.
- `mode="product"` multiplies one kernel per component. The paper's formula does this.
- For `d = 1`, the two modes are the same.
- The kernel's normalising constant cancels in the drift, so the code leaves it out.

### `drift.py` (paper Proposition 3.3, eq 3.6)

| Function | Purpose |
|---|---|
| `log_weights_tilde(log_w_past, x_start, x_next, delta)` | Adds the interval-start term `|X_{i+1} - x_i|^2 / (2 Delta_i)` to the past weights. Called once per interval. |
| `sb_drift(log_w_tilde, y, x_next, rem)` | Drift at one Euler step. `rem` is the time left in the interval. |

- The drift is a weighted average of `(x_next - y) / rem`, with weights `exp(-|x_next - y|^2 / (2 rem))` times the past weights.
- All weights stay in log space. The code subtracts the largest log weight before it takes `exp`, so no value overflows.
- If no observed path has a positive weight, the drift is 0 and the path moves by noise only.

### `sampler.py` (paper Algorithm 1)

| Function | Purpose |
|---|---|
| `simulate(X, n_paths, h, deltati, ...)` | Generate `n_paths` new paths from data `X`. The main entry point. |
| `simulate_next(X, past, n_samples, h, deltati, ...)` | Generate the next value only, given an observed past. Used for Table 3 and the bandwidth rule. |
| `calibrate_deltati(X)` | `Delta_i = Var(X_{i+1} - X_i)` for each interval. For `d = 1` only (Pham's slides, slide 12). |
| `standardize(X)` | Divide each component by its standard deviation. Use with `Delta = 1` for `d > 1` (slide 12). Returns the data and the scale. |

Main arguments of `simulate`:

| Argument | Meaning | Default |
|---|---|---|
| `h` | Kernel bandwidth | required |
| `deltati` | Interval length, one number or one per interval | required |
| `n_pi` | Euler steps per interval | 100 |
| `markov_order` | Compare only the last `K` dates. `None` compares the full past. | `None` |
| `seed` | Random seed | `None` |
| `n_jobs` | Worker threads. `None` uses half the CPU cores. | `None` |
| `noise` | Fixed standard normal draws, for tests only | `None` |

**Choosing `deltati`.** Each Euler step adds noise with standard deviation `sqrt(Delta / n_pi)`.
This noise must be small compared with the data's scale. If `Delta` is too large, the generated values spread out too far.
`calibrate_deltati` sets `Delta` from the data, so the scale is right.

**Parallel runs.** `simulate` splits the paths into chunks of 128 and runs the chunks in threads.
Each chunk gets its own random stream from `np.random.SeedSequence(seed).spawn(...)`.
For a fixed seed, the output is the same for any `n_jobs`. A test checks this.

## Experiment files

### `generate_paths.py`

Each experiment has a data function (`*_data`) and a generation function (`generate_*`).
Every `generate_*` function returns a `PathSet`:

| Field | Content |
|---|---|
| `name` | Experiment name |
| `data` | Observed paths, without column 0 |
| `generated` | SBTS paths |
| `params` | Every setting used, including seeds |
| `seconds` | Time spent in SBTS generation |
| `extra` | Experiment-specific outputs, for example prices or train/test splits |

| Function | Paper | Default settings | Notes |
|---|---|---|---|
| `generate_toy_ar()` | 5.2, Tables 1-2, Fig 2 | M = 1000, h = 0.05, Delta = 7/252 | `Delta` from the authors' code |
| `generate_multi_ar(phi, sigma)` | 5.3 | d = 2, N = 24, h = 0.5, K = 1 | Standardised data, Delta = 1 |
| `predict_multi_ar(phi, sigma)` | 5.3, Table 3 | 100 test paths, 50 draws each | `extra["target"]` holds the true conditional mean `phi X_t` |
| `generate_garch()` | 5.4, Figs 3-5 | M = 1000, N = 60, h = 0.2 | Calibrated `Delta` |
| `generate_fbm()` | 5.5, Figs 6-8 | H = 0.1, N = 60, h = 0.05, full past | Paper setting. Fails; see the docstring. Use `h=0.5, markov_order=3` for a working version. |
| `generate_apple()` | 5.6, Figs 10-13 | 2010-01-01 to 2020-01-30, N = 60, h = 0.05 | Downloads AAPL prices once. Price paths in `extra`. |
| `generate_hedging_paths()` | 5.6, Table 4, Fig 14 | train to 2017, validation 2018, test 2019 to 2020-01-30 | SBTS sees the training years only |

Data functions: `toy_ar_data`, `multi_ar_data`, `garch_data`, `fbm_data`, `apple_prices`,
`log_return_windows`, `returns_to_prices`. Each docstring gives the model equation and the paper section.

### `metrics.py`

Each function names the table or figure it reproduces. Inputs are `(n_paths, N)` arrays, the same as `PathSet.data` and `PathSet.generated`.

| Function | Paper item | Output |
|---|---|---|
| `marginal_table(data, gen)` | Table 1 | KS p-value, 5% and 95% quantiles, mean per date |
| `ks_pvalues(data, gen)` | Fig 5 (left) | Two-sample KS p-value per date |
| `correlation_difference(data, gen)` | Table 2 | Generated correlation matrix minus data correlation matrix |
| `correlation_difference_by_date(data, gen)` | Fig 5 (right) | Mean and std of the difference for each date |
| `covariance_matrices(data, gen)` | Figs 7, 13 | Two covariance matrices |
| `quadratic_variation(paths)` | Figs 8, 12 | Sum of squared steps per path |
| `hurst_estimate(paths)` | Section 5.5 | Estimated Hurst exponent per path |
| `predictive_score(pred, true)` | Table 3 | Mean absolute error |
| `bandwidth_mse(X_train, test, bandwidths, deltati)` | Section 5, bandwidth rule | MSE for each candidate `h` |
| `daily_returns`, `excess_kurtosis`, `tail_distribution` | Fig 11 | Return statistics and tail curve |
| `deep_hedging(train, val, test, sbts)` | Table 4, Fig 14 | Premium and PnL statistics, plus PnL samples |

Plot functions (each returns a matplotlib Figure): `plot_pairwise` (Fig 2), `plot_sample_paths` (Figs 3, 6, 10),
`plot_first_last` (Fig 4), `plot_marginals_and_correlation` (Fig 5), `plot_covariance` (Figs 7, 13),
`plot_quadratic_variation` (Figs 8, 12), `plot_tail` (Fig 11), `plot_pnl` (Fig 14).

**Deep hedging details.** The hedge sells an at-the-money call `(S_T - S_0)^+`.
A small network gives the hedge ratio `Delta(t, S)`, and a separate number gives the premium `p`.
Training minimises `E|PnL|^2`. The validation set picks the best epoch.
The network has two hidden layers of 32 units. Training runs 1,000 epochs with learning rate 0.005.
The paper does not give these values. They are our choices.
