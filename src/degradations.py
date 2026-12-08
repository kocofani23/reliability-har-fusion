# src/degradations.py
"""Synthetic degradations of (N, 128, 3) sensor windows."""
import numpy as np


def drop_modality(X):
    """Return all-zero windows. mask all False."""
    return np.zeros_like(X), np.zeros(len(X), dtype=bool)


def gaussian_noise(X, sigma, rng):
    """Add white noise. sigma is in the same units as X (m/s^2 or rad/s)."""
    noise = rng.normal(0.0, sigma, size=X.shape).astype(X.dtype)
    return (X + noise).astype(X.dtype), np.ones(len(X), dtype=bool)


def bias_shift(X, b, rng):
    """Add a constant offset to every sample of a randomly chosen axis."""
    axis = rng.integers(0, X.shape[-1])
    Xd = X.copy()
    Xd[..., axis] += b
    return Xd, np.ones(len(X), dtype=bool)


def time_shift(X, k, rng):
    """Temporal shuffle: permute samples within each window.
    Breaks phase, spectral content, and cross-axis correlations while
    preserving per-axis marginal statistics."""
    Xd = np.empty_like(X)
    for i in range(len(X)):
        Xd[i] = X[i, rng.permutation(X.shape[1]), :]
    return Xd, np.ones(len(X), dtype=bool)


def saturate(X, clip):
    """Clip amplitude to [-clip, clip]."""
    Xd = np.clip(X, -clip, clip)
    return Xd.astype(X.dtype), np.ones(len(X), dtype=bool)


def conflict_swap(X, y, frac, rng):
    """For `frac` of windows, replace with a window of a *different* class.

    Returns (X_swapped, swap_mask) where swap_mask[i] is True if row i was
    replaced with a conflicting class.
    """
    N = len(X)
    swap = rng.random(N) < frac
    if not swap.any():
        return X.copy(), swap
    Xd = X.copy()
    for i in np.where(swap)[0]:
        wrong = np.where(y != y[i])[0]
        j = rng.choice(wrong)
        Xd[i] = X[j]
    return Xd, swap