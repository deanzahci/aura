"""Adapter helpers to serve the P300 model from `models/p300_v1`.

Provides a small, dependency-light wrapper that:
- loads the trained `P300Deployer` from `models/p300_v1/cache/default`
- exposes `predict_from_files(eeg_file, events_file)` which returns model predictions

This keeps FastAPI wiring small and focused.
"""

import os
from typing import List

import numpy as np

from .p300_model import P300Classifier
from .deploy import P300Deployer

_CACHE_DIR = os.path.join(os.path.dirname(__file__), 'cache', 'default')

_deployer: P300Deployer | None = None


def get_deployer(cache_dir: str | None = None) -> P300Deployer:
    """Return a cached P300Deployer instance, loading from cache if needed."""
    global _deployer
    if _deployer is None:
        _deployer = P300Deployer(cache_dir or _CACHE_DIR)
    return _deployer


def predict_from_files(eeg_file_path: str, events_file_path: str) -> List[int]:
    """Compute predictions from raw EEG + events CSV files.

    Args:
        eeg_file_path: path to raw EEG file (tab/tsv-like, as expected by P300Classifier.load_data)
        events_file_path: path to events CSV (with 'timestamp' and 'event' columns)

    Returns:
        List of predicted labels (0/1) for each extracted epoch, or an empty list if no epochs.
    """
    # Use the P300Classifier helper to build epochs from CSV files so behavior matches training
    p = P300Classifier()
    eeg_df, events_df = p.load_data(eeg_file_path, events_file_path)
    event_samples = p.synchronize_timestamps(eeg_df, events_df)
    filt = p.preprocess_eeg(eeg_df)
    epochs = p.extract_epochs(filt, event_samples)

    if epochs is None or len(epochs) == 0:
        return []

    # Ensure epochs is a list of (channels x timepoints) arrays for the deployer
    if isinstance(epochs, np.ndarray):
        # epochs shape: (n_epochs, channels, timepoints)
        epoch_list = [epochs[i] for i in range(epochs.shape[0])]
    else:
        epoch_list = list(epochs)

    deployer = get_deployer()
    preds = deployer.predict_epochs(epoch_list)
    return preds.tolist() if hasattr(preds, 'tolist') else list(preds)
