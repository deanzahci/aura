import os
import csv
import json
from typing import Dict, List, Tuple, Optional
import numpy as np

from .io_openbci import read_openbci_csv, extract_exg_and_ts
from .preprocessing import basic_clean


def _load_events(run_dir: str) -> List[Dict]:
    # Prefer CSV for exact per-trial timestamps
    rec_csv = None
    for fn in os.listdir(run_dir):
        if fn.startswith("record-") and fn.endswith(".csv"):
            rec_csv = os.path.join(run_dir, fn)
            break
    if rec_csv is None:
        raise FileNotFoundError(f"record-*.csv not found in {run_dir}")

    events = []
    with open(rec_csv, "r") as f:
        rd = csv.DictReader(f)
        for row in rd:
            # keep only exec window and label
            events.append({
                "trial": int(row["trial"]),
                "block": int(row["block"]),
                "label": int(row["label"]),
                "exec_start": float(row["ts_exec_start_unix"]),
                "exec_end": float(row["ts_exec_end_unix"]),
                "cue_onset": float(row["ts_cue_onset_unix"]),
                "fix_start": float(row["ts_fix_start_unix"]),
            })
    return events


def _load_eeg(run_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    eeg_csv = None
    for fn in os.listdir(run_dir):
        if fn.startswith("eeg-") and fn.endswith(".csv"):
            eeg_csv = os.path.join(run_dir, fn)
            break
    if eeg_csv is None:
        raise FileNotFoundError(f"eeg-*.csv not found in {run_dir}")

    mat, _ = read_openbci_csv(eeg_csv)
    exg, ts = extract_exg_and_ts(mat)
    return exg, ts


def build_epochs(
    data_root: str,
    runs: List[int],
    channels: List[int],
    fs: int,
    use_cue_window: bool,
    fixed_len: Optional[float],
    slack_pre: float,
    slack_post: float,
    notch_50: bool,
    notch_60: bool,
    bp_low: float,
    bp_high: float,
    bp_order: int,
    car: bool = False,
    winsor: Optional[float] = None,
    debug_max_trials: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (epochs, labels)
    epochs: list of np.ndarray (samples x channels) concatenated into ragged via array of objects or padded? 
    For feature extraction, we can keep variable length; but for simplicity we will slice by timestamps to exact window.
    """
    X_epochs: List[np.ndarray] = []
    y: List[int] = []
    run_ids: List[int] = []
    n_gap_reject = 0
    n_spike_reject = 0

    for run in runs:
        run_dir = os.path.join(data_root, str(run))
        events = _load_events(run_dir)
        exg, ts = _load_eeg(run_dir)

        # Select channels
        exg_sel = exg[:, channels]

        # For each trial, derive window [start, end] with slack and (optionally) cue->exec
        for ev in events:
            if fixed_len is not None:
                # fixed window centered at the middle of exec window
                mid = (ev["exec_start"] + ev["exec_end"]) / 2.0
                half = fixed_len / 2.0
                start = mid - half
                end = mid + half
            else:
                if use_cue_window:
                    start = ev["cue_onset"] - slack_pre
                    end = ev["exec_end"] + slack_post
                else:
                    start = ev["exec_start"] - slack_pre
                    end = ev["exec_end"] + slack_post

            # Find sample indices in EEG ts
            idx = np.where((ts >= start) & (ts <= end))[0]
            if idx.size < int(0.5 * fs):  # require at least 0.5s of data
                continue

            # Handle gaps due to unstable packets: keep the longest contiguous chunk
            ts_sub = ts[idx]
            if ts_sub.size >= 2:
                dt = np.diff(ts_sub)
                exp = 1.0 / fs
                gap_mask = dt > (2.5 * exp)
                if np.any(gap_mask):
                    breaks = np.where(gap_mask)[0] + 1
                    segments = np.split(idx, breaks)
                    segments = [seg for seg in segments if seg.size > 0]
                    seg = max(segments, key=lambda s: s.size)
                    if seg.size < int(0.5 * fs):
                        n_gap_reject += 1
                        continue
                    idx = seg

            epoch = exg_sel[idx, :]
            # Optional mild winsorization per channel to clip spikes
            if winsor is not None and winsor > 0:
                lo = np.percentile(epoch, winsor, axis=0)
                hi = np.percentile(epoch, 100 - winsor, axis=0)
                epoch = np.clip(epoch, lo, hi)

            # Robust spike detection using MAD per channel
            med = np.median(epoch, axis=0)
            mad = np.median(np.abs(epoch - med), axis=0) + 1e-9
            zrob = np.abs((epoch - med) / (1.4826 * mad))
            # reject if >1% samples in any channel exceed robust z-score > 8
            if np.any((zrob > 8.0).mean(axis=0) > 0.01):
                n_spike_reject += 1
                continue
            # Clean
            epoch = basic_clean(epoch, fs, notch_50, notch_60, bp_low, bp_high, bp_order, car=car)

            X_epochs.append(epoch)
            y.append(ev["label"])  # 0: REST, 1: MI_GRASP
            run_ids.append(run)

            if debug_max_trials is not None and len(y) >= debug_max_trials:
                break
        if debug_max_trials is not None and len(y) >= debug_max_trials:
            break

    if not X_epochs:
        raise RuntimeError("No epochs built — check timestamps alignment and config")
    if n_gap_reject or n_spike_reject:
        # print(f"[Epochs] rejected due to gaps: {n_gap_reject}, spikes: {n_spike_reject}")

    return np.array(X_epochs, dtype=object), np.array(y, dtype=int), np.array(run_ids, dtype=int)
