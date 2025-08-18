import numpy as np
from scipy.signal import iirnotch, butter, filtfilt


def notch_filter(x: np.ndarray, fs: int, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(w0=freq/(fs/2), Q=q)
    return filtfilt(b, a, x, axis=0)


def bandpass_filter(x: np.ndarray, fs: int, low: float = 8.0, high: float = 30.0, order: int = 4) -> np.ndarray:
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, x, axis=0)


def basic_clean(x: np.ndarray, fs: int, notch_50: bool, notch_60: bool, bp_low: float, bp_high: float, bp_order: int, car: bool = False) -> np.ndarray:
    y = x.copy()
    # Optional common average reference (per sample, across channels)
    if car and y.ndim == 2 and y.shape[1] > 1:
        y = y - y.mean(axis=1, keepdims=True)
    if notch_50:
        y = notch_filter(y, fs, 50.0)
    if notch_60:
        y = notch_filter(y, fs, 60.0)
    y = bandpass_filter(y, fs, bp_low, bp_high, order=bp_order)
    return y

