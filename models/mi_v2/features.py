import numpy as np
from scipy.signal import welch
from typing import Tuple


def bandpower_welch(x: np.ndarray, fs: int, bands=((8,12),(13,30))) -> np.ndarray:
    # x: samples x channels
    nperseg = min(256, len(x))
    if nperseg < 32:
        nperseg = len(x)
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, axis=0)
    feats = []
    for low, high in bands:
        idx = (f >= low) & (f <= high)
        bp = np.trapz(Pxx[idx, :], f[idx], axis=0)
        feats.append(bp)
    return np.concatenate(feats, axis=0)  # shape: (bands*channels,)


def epoch_to_feature(x: np.ndarray, fs: int) -> np.ndarray:
    """Compute simple features for one trial: alpha/beta bandpower per channel.
    Returns 1D feature vector.
    """
    x = x.astype(np.float64)
    return bandpower_welch(x, fs)
