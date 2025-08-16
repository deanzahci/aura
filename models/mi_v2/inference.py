"""
Minimal inference helper for MI model exported by export_model.py.

Usage example
-------------
from models.mi_v2.inference import MIClassifier
clf = MIClassifier('artifacts/mi_v2_svm.joblib')
# trial: numpy array (samples x channels)
label, proba = clf.predict(trial, fs=512)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
from joblib import load

from .preprocessing import basic_clean
from .features import epoch_to_feature


@dataclass
class Prediction:
    label: int
    confidence: float


class MIClassifier:
    def __init__(self, model_path: str):
        self.pipe = load(model_path)
        # Best-effort: check whether estimator supports predict_proba
        self._has_proba = hasattr(self.pipe, 'predict_proba') or hasattr(getattr(self.pipe, 'named_steps', {}).get('clf', None), 'predict_proba')

    def _predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        # Try pipeline-level first (works for sklearn Pipeline)
        if hasattr(self.pipe, 'predict_proba'):
            return self.pipe.predict_proba(X)
        # Fallback to final estimator
        clf = getattr(self.pipe, 'named_steps', {}).get('clf', None)
        if clf is not None and hasattr(clf, 'predict_proba'):
            return clf.predict_proba(X)
        return None

    def predict(self, trial: np.ndarray, fs: float) -> Tuple[int, float]:
        """
        Predict class for a single MI trial.
        - trial: 2D array (samples x channels)
        - fs: sampling rate in Hz
        Returns (label, confidence)
        """
        if trial.ndim != 2:
            raise ValueError('trial must be 2D: samples x channels')

        x = basic_clean(trial, fs)
        feat = epoch_to_feature(x, fs)
        X = feat.reshape(1, -1)

        proba = self._predict_proba(X)
        if proba is not None:
            label = int(np.argmax(proba[0]))
            confidence = float(np.max(proba[0]))
            return label, confidence

        # Fallback when no probabilities: use decision function or distance
        if hasattr(self.pipe, 'decision_function'):
            scores = self.pipe.decision_function(X)
            if scores.ndim == 1:
                # binary: map to pseudo-probability via sigmoid-like scaling
                s = float(scores[0])
                confidence = 1.0 / (1.0 + np.exp(-abs(s)))
                label = int(1 if s >= 0 else 0)
                return label, confidence
            else:
                label = int(np.argmax(scores[0]))
                confidence = float(np.max(scores[0]))
                return label, confidence

        # Last resort
        label = int(self.pipe.predict(X)[0])
        return label, 0.5
