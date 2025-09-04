import os
import glob
import numpy as np
from scipy.io import loadmat
from typing import Dict, List, Tuple

# Contract
# - load_mat_subjects(data_dir) -> Dict[str, dict]: keys subject_id, values dict with keys:
#   {'fs': int, 'left': List[np.ndarray], 'right': List[np.ndarray]}


def _as_2d(trial: np.ndarray) -> np.ndarray:
    # Ensure shape: samples x channels
    arr = np.asarray(trial)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def load_mat_subjects(data_dir: str) -> Dict[str, dict]:
    """Load .mat MI dataset (GigaDB-like) into memory.
    Expects each subject file contains 'eeg' with fields: srate, imagery_left, imagery_right.
    Returns dict: sid -> {fs, left, right}
    """
    paths = sorted(glob.glob(os.path.join(data_dir, '*.mat')))
    subjects: Dict[str, dict] = {}
    for p in paths:
        sid = os.path.splitext(os.path.basename(p))[0]
        try:
            m = loadmat(p)
            eeg = m['eeg'][0][0]
            fs = int(eeg['srate'][0][0])
            
            # Extract imagery trials - data is organized as (channels x samples*trials)
            imagery_left = eeg['imagery_left']  # (channels, samples*trials)
            imagery_right = eeg['imagery_right']  # (channels, samples*trials)
            n_trials = int(eeg['n_imagery_trials'][0][0])
            
            # Calculate samples per trial
            n_channels = imagery_left.shape[0]
            total_samples = imagery_left.shape[1]
            samples_per_trial = total_samples // n_trials
            
            # Reshape and split into individual trials
            left_trials = []
            right_trials = []
            
            for trial_idx in range(n_trials):
                start_idx = trial_idx * samples_per_trial
                end_idx = (trial_idx + 1) * samples_per_trial
                
                # Extract trial data (channels x samples) and transpose to (samples x channels)
                left_trial = imagery_left[:, start_idx:end_idx].T
                right_trial = imagery_right[:, start_idx:end_idx].T
                
                left_trials.append(_as_2d(left_trial))
                right_trials.append(_as_2d(right_trial))
            
            if len(left_trials) == 0 or len(right_trials) == 0:
                # print(f"[WARN] Skip {sid}: No valid trials found")
                continue
                
            subjects[sid] = {
                'fs': fs,
                'left': left_trials,
                'right': right_trials,
            }
            # print(f"[INFO] Loaded {sid}: {len(left_trials)} left, {len(right_trials)} right trials, {samples_per_trial} samples/trial, {n_channels} channels")
        except Exception as e:
            # print(f"[WARN] Skip {sid}: {e}")
            import traceback
            traceback.print_exc()
    return subjects


def split_trials(subjects: Dict[str, dict]) -> Tuple[List[np.ndarray], List[int], List[str], List[int]]:
    """Flatten subjects into X(list of trials), y(labels 0: left, 1: right), groups(subject id), fs(list).
    Trials are raw time-series arrays (samples x channels).
    """
    X: List[np.ndarray] = []
    y: List[int] = []
    groups: List[str] = []
    fs_list: List[int] = []
    for sid, info in subjects.items():
        fs = info['fs']
        for tr in info['left']:
            X.append(tr)
            y.append(0)
            groups.append(sid)
            fs_list.append(fs)
        for tr in info['right']:
            X.append(tr)
            y.append(1)
            groups.append(sid)
            fs_list.append(fs)
    return X, y, groups, fs_list
