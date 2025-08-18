import numpy as np
import warnings
from scipy.signal import welch, stft
from scipy.stats import entropy as scipy_entropy, skew, kurtosis


def _calc_entropy(x: np.ndarray) -> float:
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    hist, _ = np.histogram(x, bins=50, range=(0, 1), density=True)
    return scipy_entropy(hist + 1e-8)


def _hjorth(x: np.ndarray):
    eps = 1e-10
    d1 = np.diff(x, axis=0)
    d2 = np.diff(d1, axis=0)
    v0 = np.var(x, axis=0) + eps
    v1 = np.var(d1, axis=0) + eps
    v2 = np.var(d2, axis=0) + eps
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / (mobility + eps)
    return mobility, complexity


def _bandpower_welch(x: np.ndarray, fs: int, band: tuple) -> np.ndarray:
    """Welch bandpower per-channel with FIXED params for stability.
    x: (samples, channels) -> returns (channels,)
    """
    # FIXED parameters for consistent output length
    nperseg = 256  # Always use 256-point segments
    noverlap = 128  # Always use 50% overlap
    # Zero-pad if signal is too short
    if len(x) < nperseg:
        pad_len = nperseg - len(x)
        x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=0)
    idx = (f >= band[0]) & (f <= band[1])
    if not np.any(idx):
        return np.zeros(x.shape[1], dtype=float)
    bp = np.trapz(Pxx[idx, :], f[idx], axis=0)  # per channel
    return np.asarray(bp).reshape(-1)


def _bandpowers_welch_multi(x: np.ndarray, fs: int, bands: list[tuple[float, float]]) -> np.ndarray:
    """Return stacked bandpowers per-channel for each band in bands.
    Output shape: (len(bands) * n_channels,)
    """
    # FIXED parameters for consistent output length
    nperseg = 256  # Always use 256-point segments
    noverlap = 128  # Always use 50% overlap
    # Zero-pad if signal is too short
    if len(x) < nperseg:
        pad_len = nperseg - len(x)
        x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=0)
    out = []
    for band in bands:
        idx = (f >= band[0]) & (f <= band[1])
        if not np.any(idx):
            out.append(np.zeros(x.shape[1], dtype=float))
        else:
            bp = np.trapz(Pxx[idx, :], f[idx], axis=0)
            out.append(np.asarray(bp).reshape(-1))
    return np.concatenate(out, axis=0)


def _tf_bandpower(x: np.ndarray, fs: int, band: tuple) -> np.ndarray:
    """STFT mean power in band per-channel with FIXED params.
    x: (samples, channels) -> returns (channels,)
    """
    # FIXED parameters for consistent output length
    nperseg = 128  # Always use 128-point segments for STFT
    noverlap = 64   # Always use 50% overlap
    # Zero-pad if signal is too short
    if len(x) < nperseg:
        pad_len = nperseg - len(x)
        x = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
    f, t, Zxx = stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=0)
    power = np.abs(Zxx) ** 2
    idx = (f >= band[0]) & (f <= band[1])
    if not np.any(idx) or power.size == 0:
        return np.zeros(x.shape[1], dtype=float)
    # Extract power in frequency band and average over time
    band_power = power[idx, :, :].mean(axis=(0, 2))  # mean over freq bins and time
    # Ensure output has correct shape (n_channels,)
    if band_power.size != x.shape[1]:
        if band_power.size < x.shape[1]:
            band_power = np.pad(band_power, (0, x.shape[1] - band_power.size))
        else:
            band_power = band_power[:x.shape[1]]
    return np.asarray(band_power).reshape(-1)


def extract_features_per_channel(epoch: np.ndarray, fs: int) -> np.ndarray:
    """Compute mi_v1-like features per channel and concatenate.
    epoch: (samples, channels)
    returns: 1D vector length = channels * features_per_channel
    """
    alpha = (8, 12)
    beta = (13, 30)
    # Additional narrow bands for filter-bank like features
    fbands = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]

    # Helper to ensure 1D arrays of expected length
    def _ensure_len(arr: np.ndarray, n: int, name: str) -> np.ndarray:
        a = np.asarray(arr).reshape(-1)
        if a.size != n:
            warnings.warn(f"Feature group {name} length {a.size} != {n}; padding/truncating.")
            if a.size < n:
                a = np.pad(a, (0, n - a.size))
            else:
                a = a[:n]
        return a

    n_ch = epoch.shape[1]

    # Per-channel stats computed along samples
    mean_val = _ensure_len(epoch.mean(axis=0), n_ch, 'Mean')
    std_val = _ensure_len(epoch.std(axis=0), n_ch, 'STD')
    ptp_val = _ensure_len((epoch.max(axis=0) - epoch.min(axis=0)), n_ch, 'PTP')
    skew_val = _ensure_len(skew(epoch, axis=0, bias=False), n_ch, 'Skew')
    kurt_val = _ensure_len(kurtosis(epoch, axis=0, bias=False), n_ch, 'Kurt')
    # Entropy per-channel (compute on normalized samples)
    entropy_vals = _ensure_len(np.array([_calc_entropy(epoch[:, i]) for i in range(n_ch)]), n_ch, 'Entropy')
    rms_val = _ensure_len(np.sqrt((epoch ** 2).mean(axis=0)), n_ch, 'RMS')
    median_val = _ensure_len(np.median(epoch, axis=0), n_ch, 'Median')
    mobility_raw, complexity_raw = _hjorth(epoch)
    mobility = _ensure_len(mobility_raw, n_ch, 'HjorthMob')
    complexity = _ensure_len(complexity_raw, n_ch, 'HjorthComp')

    # Band powers
    alpha_bp = _ensure_len(_bandpower_welch(epoch, fs, alpha), n_ch, 'AlphaBP')
    beta_bp = _ensure_len(_bandpower_welch(epoch, fs, beta), n_ch, 'BetaBP')
    fbanks_bp = np.asarray(_bandpowers_welch_multi(epoch, fs, fbands)).reshape(-1)
    # Expect len(fbands) * n_ch
    fb_expected = len(fbands) * n_ch
    if fbanks_bp.size != fb_expected:
        warnings.warn(f"FBanks length {fbanks_bp.size} != {fb_expected}; padding/truncating.")
        if fbanks_bp.size < fb_expected:
            fbanks_bp = np.pad(fbanks_bp, (0, fb_expected - fbanks_bp.size))
        else:
            fbanks_bp = fbanks_bp[:fb_expected]

    # STFT-based mean power
    alpha_tf = _ensure_len(_tf_bandpower(epoch, fs, alpha), n_ch, 'TF_Alpha')
    beta_tf = _ensure_len(_tf_bandpower(epoch, fs, beta), n_ch, 'TF_Beta')

    feats = [
        alpha_bp, beta_bp, fbanks_bp,
        mean_val, std_val, ptp_val, skew_val, kurt_val,
        entropy_vals, rms_val, median_val, mobility, complexity,
        alpha_tf, beta_tf,
    ]
    vec = np.concatenate(feats, axis=0)
    # Guard against unexpected length mismatch
    expected_groups = 2 + 6 + 12  # Alpha,Beta + 6 FB bands + 12 stats/tf groups
    expected_len = expected_groups * n_ch
    if vec.shape[0] != expected_len:
        warnings.warn(f"Feature length {vec.shape[0]} != expected {expected_len}; padding/truncating (final).")
        if vec.shape[0] < expected_len:
            vec = np.pad(vec, (0, expected_len - vec.shape[0]))
        else:
            vec = vec[:expected_len]
    return vec


def feature_names(n_channels: int):
    """
    Generate feature names in the same order as extract_features_per_channel concatenates
    features: metric-major blocks each of length n_channels (Alpha all ch, Beta all ch, ...).
    """
    per = [
        'Alpha', 'Beta',
        # filter-bank narrow bands
        'FB_8_12', 'FB_12_16', 'FB_16_20', 'FB_20_24', 'FB_24_28', 'FB_28_32',
        'Mean', 'STD', 'PeakToPeak',
        'Skewness', 'Kurtosis', 'Entropy', 'RMS', 'Median',
        'HjorthMobility', 'HjorthComplexity', 'TF_AlphaPower', 'TF_BetaPower'
    ]
    names = []
    # Order: for each metric, list all channels
    for p in per:
        for ch in range(n_channels):
            names.append(f"ch{ch}_{p}")
    return names
