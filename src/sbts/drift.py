"""Schrodinger bridge drift, kernel estimate of Proposition 3.3 (paper eq. 4.1).

For t in [t_i, t_{i+1}) and a current state y, the drift is a weighted
average of Brownian bridge drifts toward the data's next values:

    a(t, y) = sum_m w_m (X^m_{i+1} - y) / (rem * sum_m w_m),   rem = t_{i+1} - t,

    log w_m = log K(past_m) + log F_i(t, x_i, y, X^m_{i+1}),
    log F_i = -|X^m_{i+1} - y|^2 / (2 rem) + |X^m_{i+1} - x_i|^2 / (2 Delta_i).

x_i is the GENERATED value at the start of the interval (frozen), y is the
running Euler state. This matches the reference repo's weights_tilde trick.

Intuition: each data path m proposes "go to X^m_{i+1}", the straight-line
Brownian bridge pull (X^m_{i+1} - y) / rem. The kernel keeps only paths whose
past looks like ours, and F_i favours targets that are close now relative to
how far they were at the start of the interval.
"""

import numpy as np


def log_weights_tilde(log_w_past, x_start, x_next, delta):
    """Fold the interval-start term of F_i into the past weights.

    Parameters
    ----------
    log_w_past : (P, M) log kernel weights of each data path's past.
    x_start : (P, d) generated value at the start of the interval, x_i.
    x_next : (M, d) data values at the next date, X^m_{i+1}.
    delta : float, interval length Delta_i = t_{i+1} - t_i.

    Returns
    -------
    (P, M) array: log_w_past + |X^m_{i+1} - x_i|^2 / (2 Delta_i).
    """
    return log_w_past + _sq_dist(x_start, x_next) / (2.0 * delta)


def sb_drift(log_w_tilde, y, x_next, rem):
    """Kernel estimate of the SBTS drift at one Euler step.

    Parameters
    ----------
    log_w_tilde : (P, M) output of log_weights_tilde for this interval.
    y : (P, d) current Euler state of each generated path.
    x_next : (M, d) data values at the next date.
    rem : float, time remaining to the next date, t_{i+1} - t > 0.

    Returns
    -------
    (P, d) drift. A generated path with no data path of positive weight
    (all kernels zero) gets drift 0, the same fallback as the reference repo.
    """
    lw = log_w_tilde - _sq_dist(y, x_next) / (2.0 * rem)
    m = np.max(lw, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)  # all -inf rows stay all-zero below
    w = np.exp(lw - m)
    den = w.sum(axis=1)
    # sum_m w_m (x_m - y) = w @ x_next - den * y, avoids a (P, M, d) tensor
    num = w @ x_next - den[:, None] * y
    out = np.zeros_like(y)
    ok = den > 0
    out[ok] = num[ok] / (den[ok, None] * rem)
    return out


def _sq_dist(a, b):
    """Pairwise squared Euclidean distances, (P, d) x (M, d) -> (P, M)."""
    d2 = np.sum(a * a, axis=1)[:, None] - 2.0 * (a @ b.T) + np.sum(b * b, axis=1)[None, :]
    return np.maximum(d2, 0.0)
