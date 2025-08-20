import os
import json
import joblib
import numpy as np
from typing import List


class P300Deployer:
    """Lightweight deployer for p300_v1 models.

    Expects a cache directory with:
    - model.joblib (saved sklearn pipeline)
    - manifest.json (feature_order, p300_channels, fs, scaler_n_features_in)
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.model = None
        self.manifest = None
        self._load()

    def _load(self):
        model_path = os.path.join(self.cache_dir, 'model.joblib')
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
        manifest_path = os.path.join(self.cache_dir, 'manifest.json')
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                self.manifest = json.load(f)

    def predict_from_features(self, X_full: np.ndarray) -> np.ndarray:
        if self.manifest is None:
            raise RuntimeError('manifest.json missing in cache')
        expected = len(self.manifest.get('feature_order', []))
        if X_full.ndim != 2 or X_full.shape[1] != expected:
            raise RuntimeError(f'features shape mismatch: expected (*, {expected})')
        if self.model is None:
            raise RuntimeError('model.joblib missing in cache')
        return self.model.predict(X_full)

    def predict_epochs(self, epochs: List[np.ndarray]) -> np.ndarray:
        """Accepts epochs: array-like of shape (n_epochs, channels, timepoints) OR list of (channels x timepoints)
        Extracts the same features as training and predicts.
        """
        if self.manifest is None:
            raise RuntimeError('manifest.json missing in cache')
        fs = self.manifest.get('fs')
        p300_channels = self.manifest.get('p300_channels')
        # Build features per epoch using same windows as training
        feats = []
        for ep in epochs:
            arr = np.asarray(ep)
            if arr.ndim == 2 and arr.shape[0] != len(p300_channels) and arr.shape[1] == len(p300_channels):
                arr = arr.T
            win_s = int(0.25 * fs)
            win_e = int(0.5 * fs)
            peak_amp = np.max(arr[:, win_s:win_e], axis=1)
            n200_min = np.min(arr[:, int(0.15*fs):int(0.25*fs)], axis=1)
            p2p = peak_amp - n200_min
            lat = np.argmax(arr[:, win_s:win_e], axis=1) / fs * 1000
            mean_amp = np.mean(arr[:, win_s:win_e], axis=1)
            auc = np.sum(arr[:, win_s:win_e], axis=1)
            vec = np.hstack([peak_amp, p2p, lat, mean_amp, auc])
            feats.append(vec)
        X = np.vstack(feats)
        return self.predict_from_features(X)


if __name__ == '__main__':
    cache = os.path.join(os.path.dirname(__file__), 'cache', 'default')
    d = P300Deployer(cache)
    print('Loaded deployer; manifest keys:', list(d.manifest.keys()) if d.manifest else None)
