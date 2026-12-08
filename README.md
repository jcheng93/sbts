# SBTS: Schrödinger Bridge for time series generation

Group replication of *Nonparametric generative modeling for time series via Schrödinger Bridge*
(M. Hamdouche, P. Henry-Labordère, H. Pham, JMLR 27, 2026).
The paper calls the method SBTS.

## Overview

SBTS makes new time-series paths that look like a set of observed paths.
It needs no neural network and no training step.
At each date, it moves a generated path toward the observed paths whose past is close to the generated past.
A kernel measures "close". The bandwidth `h` sets how close is close enough.

This repository contains three parts:

1. **Path generation** (`src/sbts/generate_paths.py`). One function per experiment in Section 5 of the paper.
2. **Evaluation metrics** (`src/sbts/metrics.py`). The numbers and figures the paper uses to judge the generated paths.
3. **Replication notebook** (`notebooks/01_sbts_replication.ipynb`). Calls parts 1 and 2 and prints every table and figure next to the paper's numbers.

Part 1 uses the SBTS algorithm in three small files: `sampler.py`, `drift.py` and `kernels.py`.
See [src/sbts/README.md](src/sbts/README.md) for each file and each function.

## Where the code comes from

The authors' code is at [alexouadi/SBTS](https://github.com/alexouadi/SBTS) (the "reference repo").
The reference repo has four sampler files: `models/sbts_uni.py`, `models/sbts_uni_markovian.py`,
`models/sbts_multi.py` and `models/sbts_multi_markovian.py`.
Our sampler is a port of the two `multi` files.
One function covers all four variants:

- `d = 1` is the multivariate case with one column.
- The "markovian" variant is the setting `markov_order=K`.

The tests feed the same random numbers to our sampler and to a copy of the reference sampler.
The outputs agree to about 7 decimal places. See [tests/README.md](tests/README.md).

Differences from the reference repo:

- Our sampler generates many paths at once (vectorised) and runs chunks of paths in parallel threads.
- Our sampler keeps kernel weights in log space. The large term `exp(+|x|^2 / (2 Delta))` cannot overflow.
- Our sampler accepts a different interval length `Delta_i` for each date.
- Our code uses only numpy. The reference repo uses numba.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository and check out the branch:

   ```bash
   git clone https://github.com/jcheng93/sbts.git
   cd sbts
   git checkout param/models
   uv sync
   ```

3. Run the tests (about 20 seconds):

   ```bash
   uv run pytest -q
   ```

4. Generate one set of paths from Python:

   ```python
   from sbts.generate_paths import generate_garch
   res = generate_garch()           # about 20 s on 4 cores
   res.data.shape                   # (1000, 60) real paths
   res.generated.shape              # (1000, 60) SBTS paths
   res.params                       # every setting used
   ```

5. Run the full notebook (about 12 minutes on an Apple M-series laptop):

   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_sbts_replication.ipynb
   ```

Importing a module runs no experiment. Code runs only when you call a function.
All functions use fixed seeds, so a second run gives the same numbers.

The Apple and hedging experiments download AAPL prices from Yahoo Finance on the first call.
The code saves the prices as CSV files in `data/` (git-ignored) and reads them from there after that.

**If `import sbts` fails:** a folder synced by iCloud can hide the `.pth` file in `.venv`, and Python then skips it.
Run with the source folder on the path, for example `PYTHONPATH="$PWD/src" uv run pytest`.
A repository outside iCloud (for example `~/projects/sbts`) does not have this problem.

## Experiments and results

All "ours" numbers come from the saved notebook run.
"Paper" numbers come from the paper's tables and text.

| Section | Experiment | Paper | Ours | Verdict |
|---|---|---|---|---|
| 5.2 | Toy AR, Table 1, KS p-values at t1/t2/t3 | 0.98 / 0.74 / 0.90 | 0.86 / 0.999 / 0.95 | Match |
| 5.2 | Toy AR, Table 2, largest correlation difference | 0.014 | 0.020 | Match |
| 5.2 | Toy AR, runtime | 500 paths in 8 s | 1,000 paths in 0.9 s | |
| 5.3 | Table 3, predictive score (MAE) for 5 settings of (phi, sigma) | 0.161, 0.180, 0.244, 0.325, 0.295 | 0.179, 0.178, 0.189, 0.216, 0.207 | Equal or better on 4 of 5 |
| 5.4 | GARCH, Fig 5, dates with KS p-value above 10% | most dates | 100% (lowest 0.16) | Match |
| 5.4 | GARCH, runtime | 120 s | 22 s | |
| 5.5 | fBm (paper setting), Hurst estimate | 0.102 | 0.102 | Matches, but see below |
| 5.5 | fBm (paper setting), Var(X_t1), data = 1.04 | not given | 25.0 | Fails |
| 5.5 | fBm (h = 0.5, last 3 dates), Var(X_t1) / Hurst | not given | 0.96 / 0.098 | Works |
| 5.6 | Apple, excess kurtosis, data / SBTS | 1.96 / 2.34 | 4.47 / 5.35 | Same direction, different level |
| 5.6 | Hedging, Table 4, premium, Data / SBTS | 0.0488 / 0.0506 | 0.057 / 0.049 | Similar size, order flipped |
| 5.6 | Hedging, test PnL std, Data / SBTS | 0.015 / 0.013 | 0.009 / 0.007 | Same conclusion: SBTS hedge has smaller error |

### Notes on the results

- **Toy AR.** The paper prints unit time steps, but the authors' code uses `Delta = 7/252`.
  With `Delta = 1` the Euler noise is too large for data of this scale, and the marginals spread out.
  We use `7/252`, as the authors' code does. Table 1 then matches.
- **Table 3.** The paper does not give `N` or `h` for this experiment.
  We use `N = 24` and `h = 0.5`, so treat this row as indicative.
- **GARCH and fBm `Delta`.** The paper does not give `Delta` for these experiments.
  We use `Delta_i = Var(X_{i+1} - X_i)`, the rule from Pham's seminar slides (slide 12).
- **fBm.** With the paper's setting (h = 0.05, full past), a generated path has no observed path within `h` after about 3 dates.
  The drift then falls back to 0, and the output becomes a random walk with a large variance.
  The Hurst estimate still matches because it only measures step sizes. A random walk with small steps passes it.
  `generate_fbm(h=0.5, markov_order=3)` conditions only on the last 3 dates and fixes the marginals.
  That setting loses the correlation between dates more than about 10 steps apart.
  The notebook shows both settings.
- **Apple kurtosis.** We use yfinance adjusted close prices. The paper may use a different price series.
- **Hedging.** The paper does not give the network size, learning rate or stopping rule. These are our choices.
  Compare only the direction of the result, not the exact values.

## Repository layout

```
src/sbts/
  __init__.py         exports simulate, simulate_next, calibrate_deltati, standardize
  kernels.py          kernel weights (paper eq 4.1)
  drift.py            Schrödinger bridge drift estimate (paper eq 3.6)
  sampler.py          Euler scheme over all dates (paper Algorithm 1)
  generate_paths.py   data and SBTS paths for each experiment in Section 5
  metrics.py          tables and figures from Section 5
  README.md           details of each file and function
notebooks/
  00_environment_check.ipynb   checks that your environment matches the lockfile
  01_sbts_replication.ipynb    every table and figure, ours next to the paper's
  README.md                    what each notebook section shows
tests/
  upstream_reference.py   copy of the reference sampler, used only for comparison
  test_*.py               42 tests
  README.md               what the tests check
data/                     cached downloads (git-ignored)
```

## Managing dependencies

- Add a package: `uv add <package>` (dev-only tools: `uv add --dev <package>`).
- Remove a package: `uv remove <package>`.
- **Always commit `pyproject.toml` and `uv.lock` together.** After pulling, run `uv sync`.
- Do not `pip install` into `.venv`. It bypasses the lockfile.
