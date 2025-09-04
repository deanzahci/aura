"""
Train a final MI model on all available subjects and export a deployable pipeline.

Notes
- This script intentionally trains on all subjects (no CV) to produce a single
  model file for app inference.
- The evaluation of generalization should be done with train_robust.py (LOSO).
- Output: joblib file containing a sklearn Pipeline (StandardScaler + classifier)
  trained on alpha/beta bandpower features after notch + bandpass.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any

import numpy as np
from joblib import dump
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Local imports
from .data_loader import load_mat_subjects, split_trials
from .preprocessing import basic_clean
from .features import epoch_to_feature


def build_classifier(model: str) -> Pipeline:
    if model == 'svm':
        # probability=True enables predict_proba for app-side confidence
        clf = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True)
    elif model == 'lda':
        clf = LinearDiscriminantAnalysis()
    elif model == 'logreg':
        clf = LogisticRegression(max_iter=2000)
    elif model == 'svm_balanced':
        clf = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=0)
    elif model == 'rf':
        clf = RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, class_weight='balanced', random_state=0)
    elif model == 'hgb':
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', clf)
    ])


def export_model(data_dir: str, model_name: str, out_path: str, meta_path: str | None = None,
                 limit_subjects: int | None = None) -> Dict[str, Any]:
    # print(f"[INFO] Loading subjects from {data_dir} ...")
    subjects = load_mat_subjects(data_dir)
    if limit_subjects is not None and limit_subjects > 0:
        sel = list(subjects.keys())[:limit_subjects]
        subjects = {k: subjects[k] for k in sel}
        # print(f"[INFO] Limited to {len(subjects)} subjects")

    # print("[INFO] Building feature matrix ...")
    X_list, y_list, groups, fs_list = split_trials(subjects)
    y = np.asarray(y_list, dtype=int)

    feats = []
    for tr, fs in zip(X_list, fs_list):
        x = basic_clean(tr, fs)
        f = epoch_to_feature(x, fs)
        feats.append(f)
    X = np.vstack(feats)

    n_features = X.shape[1]
    unique_fs = sorted(set(fs_list))
    n_channels = X_list[0].shape[1] if len(X_list) else None
    # print(f"[INFO] Feature matrix: {X.shape}, unique fs: {unique_fs}, channels: {n_channels}")

    # print(f"[INFO] Training final {model_name.upper()} pipeline ...")
    pipe = build_classifier(model_name)
    pipe.fit(X, y)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    dump(pipe, out_path)
    # print(f"[INFO] Saved model to {out_path}")

    meta = {
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'model': model_name,
        'feature': 'alpha(8-12) + beta(13-30) bandpower per channel (Welch)',
        'preprocessing': {
            'notch': [50, 60],
            'bandpass': [8, 30]
        },
        'n_features': n_features,
        'n_channels': n_channels,
        'unique_fs': unique_fs,
        'training_samples': int(X.shape[0])
    }
    if meta_path:
        os.makedirs(os.path.dirname(meta_path) or '.', exist_ok=True)
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        # print(f"[INFO] Saved metadata to {meta_path}")

    return meta


def main():
    ap = argparse.ArgumentParser(description='Export deployable MI pipeline')
    ap.add_argument('--data-dir', required=True, help='Path to .mat files directory')
    ap.add_argument('--model', default='svm', choices=['svm', 'lda', 'logreg', 'svm_balanced', 'rf', 'hgb'])
    ap.add_argument('--out', default='artifacts/mi_v2_svm.joblib')
    ap.add_argument('--meta', default='artifacts/mi_v2_meta.json')
    ap.add_argument('--max-subjects', type=int, default=0, help='Optional limit for quick build')
    args = ap.parse_args()

    limit = args.max_subjects if args.max_subjects and args.max_subjects > 0 else None
    export_model(args.data_dir, args.model, args.out, args.meta, limit)


if __name__ == '__main__':
    main()
