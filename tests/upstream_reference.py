"""Test oracle: the reference repo's sampler, copied as plain Python.

Source: alexouadi/SBTS, models/sbts_multi.py (simulate_kernel_vectorized)
and models/sbts_multi_markovian.py (simulate_kernel_vectorized_mark),
branch master. Only two edits:
  1. the numba decorators are removed (numba is not a project dependency);
  2. the Brownian draws are passed in, so both implementations can share noise.
Logic is otherwise line-for-line the reference code. Do not "fix" it here.
"""

import numpy as np


def kernel(x, h):
    x_norm = np.sqrt(np.sum(x ** 2, axis=1))
    return np.where(x_norm < h, (h ** 2 - x_norm ** 2) ** 2, 0)


def simulate_kernel_vectorized(N, M, d, X, N_pi, h, deltati, Brownian):
    time_step_Euler = deltati / N_pi
    v_time_step_Euler = np.arange(0, deltati + 1e-9, time_step_Euler)
    assert len(v_time_step_Euler) == N_pi + 1, "float grid gave the wrong step count"
    X_ = X[0, 0].copy()
    weights = np.ones(M)
    timeSeriesVector = np.zeros((N + 1, d))
    index_ = 0
    for i in range(N):
        if i > 0:
            weights[:] *= kernel(X[:, i] - X_, h)
        else:
            weights[:] = 1 / M
        weights_tilde = weights.copy()
        diff = X[:, i + 1] - X_
        weights_tilde *= np.exp(np.sum(diff ** 2 / (2 * deltati), axis=1))
        for k in range(len(v_time_step_Euler) - 1):
            timeprev = v_time_step_Euler[k]
            timestep = v_time_step_Euler[k + 1] - v_time_step_Euler[k]
            timestepsqrt = np.sqrt(timestep)
            if k == 0:
                expec_den = np.sum(weights)
                numerator = np.sum(weights[:, np.newaxis] * (X[:, i + 1] - X_), axis=0)
            else:
                diff = X[:, i + 1] - X_
                termtoadd = np.sum(diff ** 2, axis=1)
                termtoadd = weights_tilde * np.exp(-termtoadd / (2 * (deltati - timeprev)))
                expec_den = np.sum(termtoadd, axis=0)
                numerator = np.sum(termtoadd[:, np.newaxis] * (X[:, i + 1] - X_), axis=0)
            drift = (1 / (deltati - timeprev)) * (numerator / expec_den) if expec_den > 0 else np.zeros(d)
            X_ += drift * timestep + Brownian[index_] * timestepsqrt
            index_ += 1
        timeSeriesVector[i + 1, :] = X_
    return timeSeriesVector


def simulate_kernel_vectorized_mark(N, M, d, K, X, N_pi, h, deltati, Brownian):
    time_step_Euler = deltati / N_pi
    v_time_step_Euler = np.arange(0, deltati + 1e-9, time_step_Euler)
    assert len(v_time_step_Euler) == N_pi + 1, "float grid gave the wrong step count"
    X_ = X[0, 0].copy()
    weights = np.ones(M)
    timeSeriesVector = np.zeros((N + 1, d))
    last_K = np.empty((K, d), dtype=X.dtype)
    index_queue = 0
    index_ = 0
    for i in range(N):
        if i > 0:
            if index_queue >= K:
                X_oldest = last_K[0]
                kernel_oldest = kernel(X[:, i - K] - X_oldest, h)
                if np.any(kernel_oldest == 0):
                    weights = np.ones(M)
                    ind_ref = i - K
                    for j in range(1, K):
                        weights[:] *= kernel(X[:, ind_ref + j] - last_K[j], h)
                else:
                    weights /= kernel_oldest
                last_K[:-1] = last_K[1:]
                last_K[-1] = X_
            else:
                last_K[index_queue] = X_
            index_queue += 1
            weights[:] *= kernel(X[:, i] - X_, h)
        else:
            weights[:] = 1 / M
        weights_tilde = weights.copy()
        diff = X[:, i + 1] - X_
        weights_tilde *= np.exp(np.sum(diff ** 2 / (2 * deltati), axis=1))
        for k in range(len(v_time_step_Euler) - 1):
            timeprev = v_time_step_Euler[k]
            timestep = v_time_step_Euler[k + 1] - v_time_step_Euler[k]
            timestepsqrt = np.sqrt(timestep)
            if k == 0:
                expec_den = np.sum(weights)
                numerator = np.sum(weights[:, np.newaxis] * (X[:, i + 1] - X_), axis=0)
            else:
                diff = X[:, i + 1] - X_
                termtoadd = np.sum(diff ** 2, axis=1)
                termtoadd = weights_tilde * np.exp(-termtoadd / (2 * (deltati - timeprev)))
                expec_den = np.sum(termtoadd, axis=0)
                numerator = np.sum(termtoadd[:, np.newaxis] * (X[:, i + 1] - X_), axis=0)
            drift = (1 / (deltati - timeprev)) * (numerator / expec_den) if expec_den > 0 else np.zeros(d)
            X_ += drift * timestep + Brownian[index_] * timestepsqrt
            index_ += 1
        timeSeriesVector[i + 1, :] = X_
    return timeSeriesVector
