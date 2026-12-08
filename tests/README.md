# Tests

Run all tests:

```bash
uv run pytest -q
```

There are 42 tests. They take about 20 seconds.

## Parity with the reference repo

`upstream_reference.py` is a copy of the sampler from the authors' repo
([alexouadi/SBTS](https://github.com/alexouadi/SBTS), `models/sbts_multi.py` and `models/sbts_multi_markovian.py`).
We removed numba and let the caller pass in the Brownian draws. The tests use this file only for comparison.

The parity tests give the same random draws to our sampler and to the reference copy.
Then they check that the two outputs agree to `rtol = 1e-7`.

## What each file checks

| File | Checks |
|---|---|
| `test_drift.py` | With one observed path, the drift is the Brownian bridge drift. The drift matches the formula computed directly. No NaN when no observed path is in range (drift is 0). Log space survives values that overflow in linear space. Radial and product kernels agree for `d = 1`. |
| `test_sampler.py` | Parity with the reference sampler (full past, and `markov_order = 1, 2, 3`). Output shapes. No NaN with a tiny bandwidth. Same output for 1 thread and 4 threads. Seed reproducibility. Calibrated `Delta`. |
| `test_generate_paths.py` | Toy AR follows its equations. fBm covariance matches theory. fBm quadratic variation and GARCH scale match the paper's figures. Multivariate AR has the right stationary variance. Log-return windows convert to prices and back. `simulate_next` lands on the only observed path, matches the kernel-weighted mean, and handles an empty past. Each `generate_*` function runs on small settings. fBm: the paper setting becomes a random walk, and `h = 0.5, markov_order = 3` keeps the variance and roughness. |
| `test_metrics.py` | KS table and correlation difference on known inputs. Quadratic variation by hand. Hurst estimate recovers H on true fBm. Predictive score and returns. Bandwidth rule prefers a sensible `h`. Deep hedging runs and reduces the PnL spread. Every plot function returns a Figure. |

## Helper files

- `conftest.py` puts `tests/` on the import path.
- `helpers.py` re-exports the data functions from `sbts.generate_paths` for short test code.
