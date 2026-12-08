"""SBTS path generation, Algorithm 1 of the paper.

Port of models/sbts_multi.py and models/sbts_multi_markovian.py from
alexouadi/SBTS, with these changes:

* Vectorised over generated paths (the reference generates one path per call).
* Weights kept in log space, so exp(+|x|^2 / (2 Delta)) cannot overflow.
* Euler grid built with integer steps instead of np.arange on floats.
* Delta may differ per interval (Pham's slides, slide 12).
* Markov order is a parameter instead of a separate file.
* Pure numpy, no numba.

Data convention (same as the reference repo): X has shape (M, N+1, d) or
(M, N+1), where column 0 is the starting value shared by all paths
(0 for log-returns). The output drops that column.
"""

import numpy as np

from sbts.drift import log_weights_tilde, sb_drift
from sbts.kernels import log_kernel


def simulate(
    X,
    n_paths,
    h,
    deltati,
    n_pi=100,
    markov_order=None,
    kernel="quartic",
    kernel_mode="radial",
    seed=None,
    x0=None,
    batch_size=None,
    noise=None,
    n_jobs=None,
):
    """Generate SBTS sample paths.

    Parameters
    ----------
    X : np.ndarray
        Data paths, shape (M, N+1, d) or (M, N+1).
    n_paths : int
        Number of paths to generate.
    h : float
        Kernel bandwidth.
    deltati : float or array of length N
        Interval lengths Delta_i = t_{i+1} - t_i on the diffusion time grid.
    n_pi : int
        Euler steps per interval.
    markov_order : int or None
        If K, condition only on the last K dates. None conditions on the full past.
    kernel, kernel_mode : str
        See sbts.kernels.log_kernel. Defaults match the reference repo.
    seed : int or None
        Seed. Each chunk of paths gets its own stream spawned from it, so a
        fixed seed gives the same paths whatever n_jobs is.
    x0 : float, array of shape (d,), or None
        Starting value. None uses X[0, 0] like the reference repo.
    batch_size : int or None
        Paths per chunk (default 128). Chunks run in parallel. Results for a
        fixed seed depend on batch_size, not on n_jobs.
    noise : np.ndarray or None
        Optional standard normal draws, shape (n_paths, N, n_pi, d).
        Used by the tests to compare against the reference code.
    n_jobs : int or None
        Worker threads. None uses half the CPU cores (on Apple silicon, about
        the performance cores; more threads were slower in our benchmark).
        1 runs serially.

    Returns
    -------
    np.ndarray
        Shape (n_paths, N, d), or (n_paths, N) when X was 2-d.
    """
    X3, was_2d = _as_3d(X)
    _, Np1, d = X3.shape
    N = Np1 - 1
    if N < 1:
        raise ValueError("X needs at least two time columns")
    deltas = np.broadcast_to(np.asarray(deltati, dtype=float), (N,)).copy()
    if np.any(deltas <= 0):
        raise ValueError("deltati must be positive")
    if markov_order is not None and markov_order < 1:
        raise ValueError("markov_order must be >= 1 or None")
    if noise is not None and noise.shape != (n_paths, N, n_pi, d):
        raise ValueError(f"noise must have shape {(n_paths, N, n_pi, d)}")

    start = X3[0, 0] if x0 is None else np.broadcast_to(np.asarray(x0, float), (d,))
    bounds = _chunks(n_paths, batch_size or CHUNK)
    seeds = np.random.SeedSequence(seed).spawn(len(bounds))
    out = np.empty((n_paths, N, d))

    def work(k):
        b0, b1 = bounds[k]
        rng = np.random.default_rng(seeds[k])
        eps = noise[b0:b1] if noise is not None else None
        out[b0:b1] = _simulate_chunk(X3, start, b1 - b0, deltas, h, n_pi, markov_order, kernel, kernel_mode, rng, eps)

    _parallel(work, len(bounds), n_jobs)
    return out[..., 0] if was_2d else out


def _simulate_chunk(X3, start, P, deltas, h, n_pi, markov_order, kernel, kernel_mode, rng, eps):
    """Algorithm 1 for P paths. eps, if given, has shape (P, N, n_pi, d)."""
    M, Np1, d = X3.shape
    out = np.empty((P, Np1 - 1, d))
    y = np.tile(start, (P, 1)).astype(float)
    log_w = np.full((P, M), -np.log(M))  # i = 0: uniform, no past to match
    window = []
    for i in range(Np1 - 1):
        if i > 0:
            # compare data value at date i with our generated value at date i
            lk = log_kernel(X3[None, :, i, :] - y[:, None, :], h, kernel, kernel_mode)
            if markov_order is None:
                log_w = log_w + lk
            else:
                window.append(lk)
                if len(window) > markov_order:
                    window.pop(0)
                log_w = -np.log(M) + np.sum(window, axis=0)
        y = _run_interval(log_w, y, X3[:, i + 1, :], deltas[i], n_pi, rng, None if eps is None else eps[:, i])
        out[:, i] = y
    return out


CHUNK = 128  # paths per parallel chunk


def _chunks(n, size):
    return [(b0, min(n, b0 + size)) for b0 in range(0, n, size)]


def _parallel(work, n_tasks, n_jobs):
    """Run work(k) for k in range(n_tasks) on threads.

    numpy releases the GIL inside its array operations, so threads use all
    cores without copying the data to each worker. BLAS is held to one thread
    per worker to avoid oversubscribing the cores.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    from threadpoolctl import threadpool_limits

    n_jobs = max(1, (os.cpu_count() or 2) // 2) if n_jobs is None else n_jobs
    if n_jobs <= 1 or n_tasks <= 1:
        for k in range(n_tasks):
            work(k)
        return
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=min(n_jobs, n_tasks)) as ex:
        list(ex.map(work, range(n_tasks)))


def simulate_next(
    X,
    past,
    n_samples,
    h,
    deltati,
    n_pi=100,
    markov_order=None,
    kernel="quartic",
    kernel_mode="radial",
    seed=None,
    x0=None,
    n_jobs=None,
):
    """Generate the next value given an observed past (one-step prediction).

    Runs Algorithm 1 over a single interval, with the kernel weights built
    from the TRUE past instead of a generated one. This is what the
    predictive score (paper Table 3) and the bandwidth rule (Section 5) use.

    Parameters
    ----------
    X : np.ndarray
        Data paths, shape (M, N+1, d) or (M, N+1), column 0 = start value.
    past : np.ndarray
        Observed values at dates 1..i, shape (Q, i, d) or (Q, i).
        i = 0 (an empty past) means predicting the first date.
    n_samples : int
        Draws per query path.
    deltati : float or array of length N
        As in simulate(); the entry for interval i is used.
    Other parameters as in simulate().

    Returns
    -------
    np.ndarray
        Shape (Q, n_samples, d), or (Q, n_samples) when X was 2-d.
    """
    X3, was_2d = _as_3d(X)
    M, Np1, d = X3.shape
    N = Np1 - 1
    past = np.asarray(past, dtype=float)
    if past.ndim == 2 and was_2d:
        past = past[:, :, None]
    if past.ndim != 3 or past.shape[2] != d:
        raise ValueError("past must have shape (Q, i, d) matching X")
    Q, i, _ = past.shape
    if i >= N:
        raise ValueError(f"past covers {i} dates; X only has {N}")
    deltas = np.broadcast_to(np.asarray(deltati, dtype=float), (N,))
    start = X3[0, 0] if x0 is None else np.broadcast_to(np.asarray(x0, float), (d,))

    first = 1 if markov_order is None else max(1, i - markov_order + 1)
    log_w = np.full((Q, M), -np.log(M))
    for j in range(first, i + 1):
        log_w = log_w + log_kernel(X3[None, :, j, :] - past[:, None, j - 1, :], h, kernel, kernel_mode)
    y = np.tile(start, (Q, 1)) if i == 0 else past[:, -1, :].copy()

    # repeat each query n_samples times, then run the interval in parallel chunks
    log_w = np.repeat(log_w, n_samples, axis=0)
    y = np.repeat(y, n_samples, axis=0)
    bounds = _chunks(len(y), CHUNK)
    seeds = np.random.SeedSequence(seed).spawn(len(bounds))
    x_next = X3[:, i + 1, :]

    def work(k):
        b0, b1 = bounds[k]
        rng = np.random.default_rng(seeds[k])
        y[b0:b1] = _run_interval(log_w[b0:b1], y[b0:b1], x_next, deltas[i], n_pi, rng, None)

    _parallel(work, len(bounds), n_jobs)
    out = y.reshape(Q, n_samples, d)
    return out[..., 0] if was_2d else out


def _run_interval(log_w, y, x_next, delta, n_pi, rng, eps):
    """Euler steps across one interval [t_i, t_{i+1}). Returns y at t_{i+1}.

    eps, if given, has shape (P, n_pi, d) of standard normals.
    """
    lwt = log_weights_tilde(log_w, y, x_next, delta)
    dt = delta / n_pi
    sqdt = np.sqrt(dt)
    for k in range(n_pi):
        rem = delta - k * dt
        a = sb_drift(lwt, y, x_next, rem)
        z = eps[:, k] if eps is not None else rng.standard_normal(y.shape)
        y = y + a * dt + sqdt * z
    return y


def calibrate_deltati(X):
    """Variance-matched interval lengths, Delta_i = Var(X_{i+1} - X_i).

    Recipe from Pham's seminar slides (slide 12) for d = 1. For d > 1 the
    slides standardise each component and use Delta_i = 1, see standardize().
    """
    X3, _ = _as_3d(X)
    if X3.shape[2] != 1:
        raise ValueError("calibrate_deltati is for d = 1; use standardize() for d > 1")
    return np.var(np.diff(X3[:, :, 0], axis=1), axis=0, ddof=1)


def standardize(X):
    """Scale each component by its std over paths and dates (slide 12, d > 1).

    Returns the scaled data and the per-component scale, so generated paths
    can be mapped back with out * scale.
    """
    X3, was_2d = _as_3d(X)
    scale = X3[:, 1:, :].reshape(-1, X3.shape[2]).std(axis=0, ddof=1)
    Z = X3 / scale
    return (Z[..., 0] if was_2d else Z), scale


def _as_3d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        return X[:, :, None], True
    if X.ndim == 3:
        return X, False
    raise ValueError("X must have shape (M, N+1) or (M, N+1, d)")
