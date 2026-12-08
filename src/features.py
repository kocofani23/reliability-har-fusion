# src/features.py
"""Per-window features for accelerometer and gyroscope signals."""
import numpy as np

def _safe_corr(a, b, eps=1e-9):
    if np.std(a) < eps or np.std(b) < eps:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def time_features(x: np.ndarray) -> np.ndarray:
    """x: (N, 128, 3) -> (N, F_time)."""
    mean = x.mean(axis=1)
    std  = x.std(axis=1)
    mn   = x.min(axis=1)
    mx   = x.max(axis=1)
    energy = (x ** 2).sum(axis=1)

    corr_xy = np.array([_safe_corr(w[:,0], w[:,1]) for w in x])
    corr_xz = np.array([_safe_corr(w[:,0], w[:,2]) for w in x])
    corr_yz = np.array([_safe_corr(w[:,1], w[:,2]) for w in x])
    return np.concatenate(
        [mean, std, mn, mx, energy,
         corr_xy[:,None], corr_xz[:,None], corr_yz[:,None]], axis=1
    )

def freq_features(x: np.ndarray, fs: float = 50.0) -> np.ndarray:
    """x: (N, 128, 3) -> (N, F_freq) via FFT band powers + spectral entropy."""
    X = np.fft.rfft(x, axis=1)
    P = np.abs(X) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], d=1.0/fs)
    bands = [(0,1),(1,2),(2,4),(4,8),(8,16),(16,25)]
    feats = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        feats.append(P[:, m, :].sum(axis=1))          # (N,3)
    Pn = P / (P.sum(axis=1, keepdims=True) + 1e-12)
    ent = -(Pn * np.log(Pn + 1e-12)).sum(axis=1)      # (N,3)
    return np.concatenate([*feats, ent], axis=1)

def quality_features(x: np.ndarray) -> np.ndarray:
    """Observable signal-quality features, independent of the class label."""
    # saturation rate, flatline rate, noise floor, dynamic range, kurtosis proxy
    sat = (np.abs(x) >= 0.99 * np.abs(x).max(axis=1, keepdims=True)).mean(axis=1)
    flat = (np.diff(x, axis=1) == 0).mean(axis=1)
    rng  = x.max(axis=1) - x.min(axis=1)
    kurt = ((x - x.mean(1, keepdims=True)) ** 4).mean(1) / (x.var(1) ** 2 + 1e-12)
    return np.concatenate([sat, flat, rng, kurt], axis=1)