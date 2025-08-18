"""Adapter for mi_v3 to expose a simple predict helper for FastAPI.

Uses existing `models.mi_v3.infer.FBcspDeployer` and `dataset.build_epochs` logic.
"""
import os
from typing import List, Optional

import numpy as np

from .infer import FBcspDeployer
from .dataset import build_epochs

# Default cache path (pick a precomputed cache present in repo)
CACHE_DIR_DEFAULT = os.path.join(os.path.dirname(__file__), 'cache', 'r1-2-3_ch0-1-2-3-4-5-6_cue0_pre0.25_post0.75_fix2.5_fs125_bp8.0-30.0-o4_n501_n601_csp1-6')


def predict_from_run(data_root: str, runs: list[int], cache_dir: Optional[str] = None, fs: int = 125) -> List[int]:
    """Build epochs for the given runs under data_root and predict using cached model.

    Args:
        data_root: path containing per-run subfolders or run folders as expected by dataset.build_epochs
        runs: list of run numbers (integers) to load
        cache_dir: optional deploy cache path; defaults to `CACHE_DIR_DEFAULT`
        fs: sampling rate (default 125)

    Returns:
        List[int]: predicted labels
    """
    X_epochs, y, run_ids = build_epochs(
        data_root=data_root,
        runs=runs,
        channels=[0,1,2,3,4,5,6],
        fs=fs,
        use_cue_window=False,
        fixed_len=2.5,
        slack_pre=0.25,
        slack_post=0.75,
        notch_50=True,
        notch_60=True,
        bp_low=8.0,
        bp_high=30.0,
        bp_order=4,
        car=False,
    )

    if X_epochs is None or len(X_epochs) == 0:
        return []

    epoch_list = [X_epochs[i] for i in range(len(X_epochs))]
    deployer = FBcspDeployer(cache_dir or CACHE_DIR_DEFAULT)
    preds = deployer.predict_epochs(epoch_list, fs)
    return preds.tolist()
