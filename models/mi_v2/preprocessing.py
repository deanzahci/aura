import numpy as np
from scipy.signal import iirnotch, butter, filtfilt
from typing import Tuple


def notch_filter(x: np.ndarray, fs: int, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(w0=freq/(fs/2), Q=q)
    return filtfilt(b, a, x, axis=0)


def bandpass_filter(x: np.ndarray, fs: int, low: float = 8.0, high: float = 30.0, order: int = 4) -> np.ndarray:
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, x, axis=0)


def basic_clean(x: np.ndarray, fs: int) -> np.ndarray:
    x = notch_filter(x, fs, 50.0)
    x = notch_filter(x, fs, 60.0)
    x = bandpass_filter(x, fs, 8.0, 30.0)
    return x
