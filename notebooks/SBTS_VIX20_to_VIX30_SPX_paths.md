# Toy Experiment: SBTS Stress Paths, VIX < 20 → VIX > 28

**Idea.** A stress test usually shocks the endpoint ("VIX goes to 30"). Use kernel SBTS to generate the **paths** SPX takes to get there, and measure something path-dependent: the chance that a 5% drawdown stop is hit.

**Train:** 1990-01-01 to 2018-12-31. **Test:** 2019-01-01 to 2025-12-31.

---

## 1. Data

- **VIX:** your Cboe file (`VIX_History.csv`), using the `CLOSE` column.
- **SPX:** yfinance `^GSPC` close.

```python
import pandas as pd, yfinance as yf
vix = pd.read_csv("VIX_History.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
spx = yf.download("^GSPC", start="1990-01-01", end="2026-01-01")["Close"].squeeze()
df = pd.concat({"spx": spx, "vix": vix}, axis=1).dropna()
```

Inner-join on date, then split into `train` (through 2018-12-31) and `test` (2019 onward).

---

## 2. Event windows

- **Window:** 23 consecutive trading days, $t_0, \dots, t_{22}$.
- **Event:** $\text{VIX}_{t_0} < 20$ and $\text{VIX}_{t_{22}} > 28$.
- **Path coordinates** (one row per day):
$$
X_{t_i} = \Big(\log \tfrac{S_{t_i}}{S_{t_0}},\ \log \text{VIX}_{t_i}\Big)
$$
- Build the event windows separately for `train` and `test`.
- **Episodes:** windows whose start dates are within 22 days of each other count as one episode. Print the number of episodes in each split. You need at least 4 training episodes; if you have fewer, relax the end condition to $\text{VIX}_{t_{22}} > 26$.

---

## 3. Scaling

Divide each coordinate by the standard deviation of its daily changes, computed on the **training** windows:
$$
s_S = \operatorname{sd}(\Delta \log S), \qquad s_\ell = \operatorname{sd}(\Delta \log \text{VIX}).
$$
Generate in scaled units, then multiply back. Without this, the unit-variance Brownian noise swamps the data.

---

## 4. SBTS generator: use the existing repo code

Don't write a new generator. Feed the existing SBTS kernel implementation (the authors' GitHub code) the prepared array and set its options as below.

**Input:** the $M$ scaled training event windows $\tilde X^{(m)}$, as an array of shape `(M, 23, 2)`. Columns are scaled $\log(S_t/S_{t_0})$ and scaled $\log \text{VIX}_t$.

**Settings:**

| Setting | Value |
|---|---|
| Kernel | Quartic, as in the paper: $K(u) \propto (1 - \lvert u\rvert^2)^2\,\mathbf 1_{\lvert u\rvert \le 1}$, with $u = (y_i - \tilde X^{(m)}_{t_i})/h$ |
| Conditioning | Markov order 1 (current point only) if the code supports it; otherwise its default full-history product kernel, which needs a larger $h$ |
| Bandwidth $h$ | Start at 1 (scaled units); see the diagnostic below |
| Euler sub-steps $N_\pi$ | 100 |
| Paths $L$ | 5,000 |

**Start point.** The starting VIX varies (anything below 20), so each path's start should be drawn from the training windows' scaled starting values, $\big(0,\ \log \text{VIX}^{(m)}_{t_0} / s_\ell\big)$. This reproduces the event's own spread of starting levels.
- This is what the paper's algorithm already does. It starts from a virtual origin $X_0 = 0$ and generates the first grid point, which here is $t_0$. So the repo's first generated point is the start $(0, \tilde\ell_0)$, drawn from the training starts. Nothing needs to be added.
- **Optional:** to stress a specific starting level (e.g. VIX 15 today), fix the start at $\log 15 / s_\ell$ instead, if the code allows conditioning on an initial value.

**Points to verify in the repo code before running:**
1. **Zero weights.** The quartic kernel is exactly 0 beyond distance $h$. If a generated point has **no** training window within $h$, the weights are all zero and the drift is $0/0$. Check how the code handles this. Count, for each day, the share of paths with all-zero weights; if it's above 0, increase $h$.
2. **Effective sample size.** If the code exposes the kernel weights, log $n_{\text{eff}} = 1/\sum_m \bar\omega_m^2$ at the start of each day. If it falls below 10, increase $h$. If the weights aren't exposed, use the count of windows with nonzero weight as a rough substitute.
3. **Scaling.** Confirm the code doesn't rescale the data internally. If it does, skip Section 3.

**Sanity checks:**
- Every path ends with VIX above 28, approximately.
- With $h$ very small, paths reproduce training windows (the memorization limit). This needs care with the quartic kernel, because zero weights appear quickly as $h$ shrinks.

---

## 5. What to measure on each path

Use $S_t = e^{x^S_t}$ with $S_{t_0} = 1$:

| Quantity | Definition |
|---|---|
| Max drawdown | $\text{MDD} = \min_t \big(S_t/\max_{s\le t} S_s - 1\big)$ |
| Stop hit | $\text{MDD} \le -5\%$ (checked at daily closes) |
| Stop P&L | $S$ at the first close where the drawdown is ≤ −5% (gap-through means it can be worse than −5%); otherwise $S_{t_{22}}$ |
| Terminal return | $S_{t_{22}} - 1$ |

Compare two simple strategies: **hold** (terminal return) and **5% stop** (stop P&L).

---

## 6. Test (2019–2025)

1. **Generate** $L$ paths from the training set (Section 4).
2. **Report from SBTS:** $\mathbb P(\text{stop hit})$, the MDD quantiles (5/50/95%), and the mean P&L of hold vs stop.
3. **Compute the same on the test event windows**, weighting each test episode equally.
4. **Compare:**
   - the predicted vs realized stop-hit frequency;
   - for each test episode, the percentile of its realized MDD within the SBTS distribution.
5. **Baseline:** repeat steps 2–4 using the raw training windows instead of SBTS paths (historical replay). Does SBTS calibrate as well as or better than replay on the test episodes?

---

## 7. Two plots

1. **Fan chart:** SBTS quantiles of $S_t$ over 22 days, with the test windows overlaid.
2. **Same endpoint, different path:** two SBTS paths with similar terminal return (say −7% to −9%), one where the stop triggers and one where it doesn't.

---

## 8. Caveats (one line each)

- Count **episodes**, not windows. Overlapping windows from one crisis are not independent.
- SBTS can only recombine training episodes; the test period may contain paths unlike anything before 2019.
- These are real-world (physical) scenario statistics, not option prices.
- yfinance is unofficial data. Fine for a toy experiment; spot-check a few SPX dates against another source.
- With an open-ended event (start < 20, end > 28), outcomes depend on the starting level: a VIX 12 → 35 window is a bigger shock than 19 → 29. When comparing test episodes with SBTS, also report each test episode's starting and ending VIX.
