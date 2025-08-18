"""
Filter Bank Common Spatial Patterns (FBCSP) implementation.
"""
import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.linalg import eigh  # stable generalized eigen-solver


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """Filter Bank CSP with multiple frequency bands."""
    
    def __init__(self, n_components=2, filter_bands=None, fs=125, order=4):
        self.n_components = n_components
        self.fs = fs
        self.order = order
        
        if filter_bands is None:
            # Default frequency bands for MI
            self.filter_bands = [
                (8, 12),   # Alpha
                (12, 16),  # Low beta
                (16, 20),  # Mid beta  
                (20, 24),  # High beta
                (24, 30),  # Gamma
            ]
        else:
            self.filter_bands = filter_bands
        
        self.csp_filters = {}
        self.feature_dim = len(self.filter_bands) * n_components * 2  # 2 features per component
    
    def _bandpass_filter(self, data, low_freq, high_freq):
        """Apply bandpass filter to data."""
        nyquist = self.fs / 2.0
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        # Ensure frequencies are in valid range
        low = max(0.01, min(low, 0.99))
        high = max(low + 0.01, min(high, 0.99))
        
        b, a = butter(self.order, [low, high], btype='band')
        
        if data.ndim == 1:
            return filtfilt(b, a, data)
        else:
            return np.array([filtfilt(b, a, data[:, ch]) for ch in range(data.shape[1])]).T
    
    def _compute_csp(self, X_class1, X_class2, n_components):
        """Compute CSP filters for two classes."""
        # X_class1, X_class2: list of trials, each (samples, channels)
        
        # Compute covariance matrices for each class
        cov_class1 = np.zeros((X_class1[0].shape[1], X_class1[0].shape[1]))
        cov_class2 = np.zeros((X_class2[0].shape[1], X_class2[0].shape[1]))
        
        for trial in X_class1:
            cov_trial = np.cov(trial.T)
            cov_class1 += cov_trial / len(X_class1)
        
        for trial in X_class2:
            cov_trial = np.cov(trial.T)
            cov_class2 += cov_trial / len(X_class2)
        
        # Composite covariance
        Cc = cov_class1 + cov_class2
        # Solve generalized eigenvalue problem: cov_class1 * w = lambda * Cc * w
        # Use symmetric solver for stability
        eigenvals, eigenvects = eigh(cov_class1, Cc)
        
        # Sort by eigenvalues
        idx = np.argsort(eigenvals)[::-1]
        eigenvals = eigenvals[idx]
        eigenvects = eigenvects[:, idx]
        
        # Select first and last n_components
        selected_idx = list(range(n_components)) + list(range(-n_components, 0))
        W = eigenvects[:, selected_idx]
        
        return W.T  # Return as (n_filters, n_channels)
    
    def fit(self, X, y):
        """Fit FBCSP on training data.
        
        Args:
            X: List of trials, each (samples, channels)
            y: Labels (0 or 1)
        """
        X = np.array(X, dtype=object)
        y = np.array(y)
        
        # Separate classes
        class_0_trials = [X[i] for i in range(len(X)) if y[i] == 0]
        class_1_trials = [X[i] for i in range(len(X)) if y[i] == 1]
        
        if len(class_0_trials) == 0 or len(class_1_trials) == 0:
            raise ValueError("Need trials from both classes")
        
        # For each frequency band, compute CSP filters
        for band_name, (low_freq, high_freq) in enumerate(self.filter_bands):
            # Filter all trials in this band
            filtered_class_0 = []
            filtered_class_1 = []
            
            for trial in class_0_trials:
                filtered_trial = self._bandpass_filter(trial, low_freq, high_freq)
                filtered_class_0.append(filtered_trial)
            
            for trial in class_1_trials:
                filtered_trial = self._bandpass_filter(trial, low_freq, high_freq)
                filtered_class_1.append(filtered_trial)
            
            # Compute CSP for this band
            W = self._compute_csp(filtered_class_0, filtered_class_1, self.n_components)
            self.csp_filters[band_name] = W
        
        return self
    
    def transform(self, X):
        """Transform data using fitted FBCSP.
        
        Args:
            X: List of trials, each (samples, channels)
            
        Returns:
            features: (n_trials, n_features)
        """
        X = np.array(X, dtype=object)
        n_trials = len(X)
        features = np.zeros((n_trials, self.feature_dim))
        
        for trial_idx in range(n_trials):
            trial = X[trial_idx]
            feature_idx = 0
            
            for band_idx, (low_freq, high_freq) in enumerate(self.filter_bands):
                # Filter trial in this band
                filtered_trial = self._bandpass_filter(trial, low_freq, high_freq)
                
                # Apply CSP filters
                W = self.csp_filters[band_idx]
                csp_trial = W @ filtered_trial.T  # (n_filters, samples)
                
                # Compute log variance features
                for filt_idx in range(W.shape[0]):
                    var_feat = np.var(csp_trial[filt_idx])
                    log_var_feat = np.log(var_feat + 1e-8)
                    features[trial_idx, feature_idx] = log_var_feat
                    feature_idx += 1
        
        return features


def extract_fbcsp_features(epochs, labels, n_components=2, test_epochs=None):
    """Extract FBCSP features with proper train/test split.
    
    Args:
        epochs: Training epochs list
        labels: Training labels
        test_epochs: Test epochs (if None, return fitted transformer)
        
    Returns:
        If test_epochs is None: fitted FBCSP transformer
        Else: (train_features, test_features)
    """
    fbcsp = FilterBankCSP(n_components=n_components)
    fbcsp.fit(epochs, labels)
    
    if test_epochs is None:
        return fbcsp
    else:
        train_features = fbcsp.transform(epochs)
        test_features = fbcsp.transform(test_epochs)
        return train_features, test_features
