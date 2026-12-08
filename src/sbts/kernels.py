"""Kernels for the Nadaraya-Watson drift estimator (paper eq. 4.1).

All kernels return LOG weights. Working in log space lets the sampler
multiply many kernel values and exponential factors without overflow.
A weight of zero is returned as -inf.

The normalising constant of each kernel is dropped. It cancels in the
ratio of eq. 4.1, so it never changes the drift.
"""

import numpy as np


def log_quartic(sq_dist, h):
    """Log of the quartic kernel (h^2 - r^2)^2 on r < h, as in the reference repo.

    Parameters
    ----------
    sq_dist : np.ndarray
        Squared distances r^2, any shape.
    h : float
        Bandwidth. Points with r >= h get weight zero (log weight -inf).
    """
    h2 = h * h
    inside = sq_dist < h2
    out = np.full(np.shape(sq_dist), -np.inf)
    out[inside] = 2.0 * np.log(h2 - sq_dist[inside])
    return out


def log_gaussian(sq_dist, h):
    """Log of the Gaussian kernel exp(-r^2 / (2 h^2)). Never zero."""
    return -sq_dist / (2.0 * h * h)


_KERNELS = {"quartic": log_quartic, "gaussian": log_gaussian}


def log_kernel(diff, h, kernel="quartic", mode="radial"):
    """Log kernel weight for difference vectors.

    Parameters
    ----------
    diff : np.ndarray
        Differences with the feature dimension last, shape (..., d).
    h : float
        Bandwidth.
    kernel : {"quartic", "gaussian"}
        Kernel profile.
    mode : {"radial", "product"}
        "radial" applies the kernel to the Euclidean norm of the d-vector.
        This matches the reference repo (alexouadi/SBTS, models/sbts_multi.py).
        "product" multiplies one 1-d kernel per component, which is the
        multiplicative form written in the paper. For d = 1 they are identical.
    """
    if kernel not in _KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}")
    f = _KERNELS[kernel]
    if mode == "radial":
        return f(np.sum(diff * diff, axis=-1), h)
    if mode == "product":
        return np.sum(f(diff * diff, h), axis=-1)
    raise ValueError(f"unknown mode {mode!r}")
