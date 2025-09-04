import os
import json
import joblib
import numpy as np
from typing import List, Optional

from .features import extract_features_per_channel, feature_names
from .csp import csp_transform


class FBcspDeployer:
    """Lightweight loader for a cached FBCSP-style model artifacts.

    Behavior:
    - Loads `manifest.json` if present in cache_dir and uses explicit
      `selected_indices` to pick features.
    - Accepts either raw epochs (list of (samples x channels) arrays) OR
      precomputed feature matrices (n_epochs x n_full_features). If CSP
      was used during training but CSP filters are not saved (`csp_W.joblib`),
      raw-epoch inference is disallowed and the user must pass precomputed features.
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.model = None
        self.scaler = None
        self.manifest = None
        self.csp_W = None
        self._load()

    def _load(self):
        # model
        mpath = os.path.join(self.cache_dir, "best_model.joblib")
        mpath_alt = os.path.join(self.cache_dir, "model.joblib")
        if os.path.exists(mpath):
            self.model = joblib.load(mpath)
        elif os.path.exists(mpath_alt):
            self.model = joblib.load(mpath_alt)

        # scaler
        spath = os.path.join(self.cache_dir, "scaler.joblib")
        if os.path.exists(spath):
            self.scaler = joblib.load(spath)

        # csp weights (optional)
        wpath = os.path.join(self.cache_dir, "csp_W.joblib")
        if os.path.exists(wpath):
            self.csp_W = joblib.load(wpath)

        # manifest (optional but preferred)
        mjson = os.path.join(self.cache_dir, "manifest.json")
        if os.path.exists(mjson):
            with open(mjson, "r") as f:
                self.manifest = json.load(f)

    def predict_from_features(self, X_full: np.ndarray) -> np.ndarray:
        """Predict given a precomputed full feature matrix (n_epochs x n_full_features).

        This is the most robust path when CSP filters are not available locally.
        """
        if self.manifest is None:
            raise RuntimeError("manifest.json is required for predict_from_features to know feature order")
        sel_idx = self.manifest.get("selected_indices")
        if sel_idx is None:
            raise RuntimeError("manifest missing selected_indices")
        sel_idx = list(map(int, sel_idx))
        if X_full.shape[1] != len(self.manifest.get("feature_order", [])):
            raise RuntimeError(f"X_full has {X_full.shape[1]} features but manifest.feature_order lists {len(self.manifest.get('feature_order', []))}")

        X_sel = X_full[:, sel_idx]
        if self.scaler is not None:
            X_sel = self.scaler.transform(X_sel)
        if self.model is None:
            raise RuntimeError("No saved model found in cache")
        return self.model.predict(X_sel)

    def predict_epochs(self, epochs: List[np.ndarray], fs: int) -> np.ndarray:
        """Predict from raw epochs (list of arrays samples x channels).

        If CSP was used during training, `csp_W.joblib` must be present in cache
        to compute CSP features here. Otherwise, call `predict_from_features` with
        a precomputed full-feature matrix (e.g., from `features.extract_features_per_channel`).
        """
        # Build canonical feature vector per epoch from extractors
        feats = [extract_features_per_channel(ep, fs) for ep in epochs]
        X = np.vstack(feats)
        n_ch = epochs[0].shape[1]

        # If manifest indicates CSP columns were appended, we need csp_W to compute them
        csp_needed = (self.manifest and self.manifest.get("csp_components", 0) > 0)
        if csp_needed:
            if self.csp_W is None:
                raise RuntimeError("CSP components were used at training time but csp_W.joblib is not present. Use precomputed features or add csp_W to cache.")
            csp_feats = np.vstack([csp_transform(ep, self.csp_W) for ep in epochs])
            X = np.hstack([X, csp_feats])

        # If manifest exists, use explicit indices
        if self.manifest is not None:
            sel_idx = self.manifest.get("selected_indices")
            if sel_idx is None:
                raise RuntimeError("manifest missing selected_indices")
            sel_idx = list(map(int, sel_idx))
            X = X[:, sel_idx]

        if self.scaler is not None:
            X = self.scaler.transform(X)

        if self.model is None:
            raise RuntimeError("No model found in cache_dir")

        return self.model.predict(X)


def cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--fs", type=int, default=125)
    args = ap.parse_args()

    # Load some epochs from a run for demo prediction
    from .dataset import build_epochs
    try:
        X_epochs, y, run_ids = build_epochs(
            data_root=args.data_root,
            runs=[args.run],
            channels=[0, 1, 2, 3, 4, 5, 6],
            fs=args.fs,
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
    except Exception as e:
        raise RuntimeError(f"Failed to build epochs for run {args.run} from data_root={args.data_root}: {e}")

    deploy = FBcspDeployer(args.cache_dir)
    try:
        preds = deploy.predict_epochs(X_epochs, args.fs)
    except RuntimeError as e:
        # Fall back to using precomputed features artifact if CSP weights missing
        features_path = os.path.join(args.cache_dir, "features.joblib")
        if os.path.exists(features_path):
            fullX = joblib.load(features_path)
            preds = deploy.predict_from_features(fullX)
        else:
            raise
    # print("preds:\n", preds[:20])


if __name__ == '__main__':
    cli()
