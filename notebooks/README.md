# Notebooks

| Notebook | Purpose |
|---|---|
| `00_environment_check.ipynb` | Checks that your Python and package versions match the lockfile. Run it once after `uv sync`. |
| `01_sbts_replication.ipynb` | Reproduces every table and figure in Section 5 of the paper. Shows our numbers next to the paper's. |
| `02_sbts_stresstest.ipynb` | Finance use case: SBTS stress paths for SPX when VIX goes from below 20 to above 28. Follows `SBTS_VIX20_to_VIX30_SPX_paths.md`. |

## `02_sbts_stresstest.ipynb`

Generates joint (SPX, VIX) paths for a 22-day volatility shock with `sbts.sampler.simulate` (quartic kernel, Markov order 1).
SBTS is trained on 1990–2018. The notebook then checks how well the generated paths match the realized 2019–2025 event windows. It compares SBTS against two baselines: replay of the training windows, and a model that shuffles daily moves across training windows. The checks cover:
- per-day KS distance;
- calibration of the daily bands (PIT values and coverage);
- path features: drawdown, realized vol, VIX spike timing, and SPX–VIX correlation;
- whole-path energy scores;
- a bandwidth sweep showing the trade-off between effective sample size and path fidelity.

Needs `data/VIX_History.csv` (Cboe). SPX comes from yfinance on the first run and is cached in `data/`.
A full run takes about 2 minutes.

## `01_sbts_replication.ipynb`

The notebook contains no algorithm code. It imports two modules:

```python
from sbts import generate_paths as gp   # makes the paths
from sbts import metrics as mt          # measures and plots them
```

Each section calls one `gp.generate_*` function, then the `mt` functions for that experiment.
The paper's numbers are typed into the cells for comparison.

| Section | Calls | Shows |
|---|---|---|
| 5.2 Toy AR | `gp.generate_toy_ar` | Table 1, Table 2, Fig 2 |
| 5.3 Multivariate AR | `gp.predict_multi_ar` for 5 settings of (phi, sigma) | Table 3 |
| 5.4 GARCH | `gp.generate_garch` | Figs 3, 4, 5 |
| 5.5 fBm | `gp.generate_fbm` twice: the paper setting, and `h = 0.5, markov_order = 3` | Figs 6, 7, 8, Hurst estimate table |
| 5.6 Apple | `gp.generate_apple` | Excess kurtosis, Figs 10, 11, 12, 13 |
| 5.6 Deep hedging | `gp.generate_hedging_paths`, then `mt.deep_hedging` | Table 4, Fig 14 |

## Run it

From the repository root:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_sbts_replication.ipynb
```

A full run takes about 12 minutes on an Apple M-series laptop.
The deep hedging section takes the longest (about 4.5 minutes to generate the SBTS paths).
The first run needs internet to download AAPL prices.

The committed notebook includes the outputs of the last full run, so you can read the results without running it.
