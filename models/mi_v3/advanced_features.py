"""
Advanced feature extraction for MI classification.
Adds connectivity, nonlinear, and Riemannian features.
"""
import numpy as np
from scipy.signal import hilbert, coherence
from scipy.stats import pearsonr
from sklearn.covariance import LedoitWolf
import pywt


def phase_locking_value(x: np.ndarray, y: np.ndarray) -> float:
    """Compute phase locking value between two signals."""
    analytic_x = hilbert(x)
    analytic_y = hilbert(y)
    phase_diff = np.angle(analytic_x) - np.angle(analytic_y)
    plv = np.abs(np.mean(np.exp(1j * phase_diff)))
    return plv


def connectivity_features(epoch: np.ndarray, fs: int) -> np.ndarray:
    """Extract connectivity features between channel pairs."""
    n_channels = epoch.shape[1]
    n_pairs = n_channels * (n_channels - 1) // 2
    
    plv_features = np.zeros(n_pairs)
    coherence_features = np.zeros(n_pairs)
    correlation_features = np.zeros(n_pairs)
    
    idx = 0
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            # Phase locking value
            plv_features[idx] = phase_locking_value(epoch[:, i], epoch[:, j])
            
            # Coherence in alpha band (8-12 Hz)
            f, coh = coherence(epoch[:, i], epoch[:, j], fs=fs, nperseg=min(256, len(epoch)))
            alpha_idx = (f >= 8) & (f <= 12)
            coherence_features[idx] = np.mean(coh[alpha_idx])
            
            # Pearson correlation
            correlation_features[idx], _ = pearsonr(epoch[:, i], epoch[:, j])
            
            idx += 1
    
    return np.concatenate([plv_features, coherence_features, correlation_features])


def wavelet_features(epoch: np.ndarray, wavelet='db4', levels=5) -> np.ndarray:
    """Extract wavelet-based features."""
    features = []
    
    for ch in range(epoch.shape[1]):
        signal = epoch[:, ch]
        coeffs = pywt.wavedec(signal, wavelet, level=levels)
        
        # Energy in each level
        energies = [np.sum(c**2) for c in coeffs]
        
        # Relative energies
        total_energy = sum(energies)
        rel_energies = [e / (total_energy + 1e-8) for e in energies]
        
        features.extend(rel_energies)
    
    return np.array(features)


def riemannian_features(epoch: np.ndarray) -> np.ndarray:
    """Extract Riemannian geometry features from covariance matrices."""
    # Regularized covariance estimation
    lw = LedoitWolf()
    cov = lw.fit(epoch).covariance_
    
    # Log-Euclidean features (upper triangular of log covariance)
    log_cov = np.real(np.log(cov + 1e-8 * np.eye(cov.shape[0])))
    
    # Extract upper triangular part
    triu_idx = np.triu_indices(cov.shape[0], k=1)
    features = log_cov[triu_idx]
    
    # Add diagonal elements (log variances)
    features = np.concatenate([features, np.diag(log_cov)])
    
    return features


def nonlinear_features(epoch: np.ndarray) -> np.ndarray:
    """Extract nonlinear dynamics features."""
    features = []
    
    for ch in range(epoch.shape[1]):
        signal = epoch[:, ch]
        
        # Higuchi fractal dimension
        kmax = 10
        n = len(signal)
        lk = []
        for k in range(1, kmax + 1):
            lm = []
            for m in range(k):
                lmi = 0
                maxI = (n - 1 - m) // k
                for i in range(1, maxI):
                    lmi += abs(signal[m + i * k] - signal[m + (i - 1) * k])
                lmi = lmi * (n - 1) / (maxI * k * k)
                lm.append(lmi)
            lk.append(np.mean(lm))
        
        # Linear regression on log-log plot
        x = np.log(range(1, kmax + 1))
        y = np.log(lk)
        hfd = -np.polyfit(x, y, 1)[0]  # Slope is negative of fractal dimension
        
        # Sample entropy (simplified version)
        def _sample_entropy(U, m=2, r=0.2):
            N = len(U)
            def _maxdist(xi, xj, N):
                return max([abs(ua - va) for ua, va in zip(xi, xj)])
            
            def _phi(m):
                patterns = np.array([U[i:i+m] for i in range(N - m + 1)])
                C = np.zeros(N - m + 1)
                for i in range(N - m + 1):
                    template_i = patterns[i]
                    for j in range(N - m + 1):
                        if _maxdist(template_i, patterns[j], m) <= r:
                            C[i] += 1.0
                phi = np.mean(C)
                return phi
            
            return np.log(_phi(m) / (_phi(m + 1) + 1e-8))
        
        # Normalize signal for sample entropy
        norm_signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        try:
            sampen = _sample_entropy(norm_signal)
        except:
            sampen = 0.0
        
        features.extend([hfd, sampen])
    
    return np.array(features)


def extract_advanced_features(epoch: np.ndarray, fs: int) -> np.ndarray:
    """Extract all advanced features and concatenate."""
    conn_feat = connectivity_features(epoch, fs)
    wav_feat = wavelet_features(epoch)
    riem_feat = riemannian_features(epoch)
    nonlin_feat = nonlinear_features(epoch)
    
    return np.concatenate([conn_feat, wav_feat, riem_feat, nonlin_feat])
