"""Shared test data generators (re-exported from the package)."""

from sbts.generate_paths import multi_ar_data, toy_ar_data


def toy_ar(M, seed=0):
    return toy_ar_data(M, seed)


def multi_ar(M, N, d, phi, sigma, seed=0):
    return multi_ar_data(M, N, d, phi, sigma, seed)
