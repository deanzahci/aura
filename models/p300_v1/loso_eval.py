#!/usr/bin/env python3
"""LOSO evaluation script for p300_v1

This script performs Leave-One-Subject-Out (LOSO) evaluation where each
`openbci-<n>.csv` / `stim-<n>.csv` pair is treated as a subject.

Usage:
  python loso_eval.py --data-dir data
  python loso_eval.py --data-dir data/p300/data --model LDA --dry-run

"""
import os
import argparse
import json
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score
import joblib


def find_data_files(base_dir):
    files = []
    for i in range(1, 11):
        candidates = [
            (os.path.join(base_dir, f'openbci-{i}.csv'), os.path.join(base_dir, f'stim-{i}.csv')),
            (os.path.join(base_dir, f'openbci-{i:02}.csv'), os.path.join(base_dir, f'stim-{i:02}.csv')),
        ]
        for eeg_path, stim_path in candidates:
            if os.path.exists(eeg_path) and os.path.exists(stim_path):
                files.append((i, eeg_path, stim_path))
                break
    return files


def load_subject_features(p300, eeg_file, stim_file):
    try:
        eeg_data, events_data = p300.load_data(eeg_file, stim_file)
        samples = p300.synchronize_timestamps(eeg_data, events_data)
        filtered = p300.preprocess_eeg(eeg_data)
        target = p300.extract_epochs(filtered, samples)
        baseline = p300.extract_baseline_epochs(filtered, samples)
        if len(target) == 0 and len(baseline) == 0:
            return None, None
        epochs = np.concatenate([target, baseline], axis=0)
        labels = p300.create_labels(len(target), len(baseline))
        feats = p300.extract_features(epochs)
        return feats, labels
    except Exception as e:
        # print(f"Warning: failed to load/process {eeg_file}: {e}")
        return None, None


def loso(p300, files, model_name='LDA', verbose=True):
    """Run LOSO retraining per fold. Supports models in p300.models and p300.voting_models."""
    from copy import deepcopy
    results = []

    for left_out in files:
        left_id, left_eeg, left_stim = left_out
        if verbose:
            # print(f"\nLOSO fold: left-out subject {left_id}")

        X_train_list = []
        y_train_list = []
        X_test = None
        y_test = None

        for fid, eeg_f, stim_f in files:
            feats, labels = load_subject_features(p300, eeg_f, stim_f)
            if feats is None:
                if verbose:
                    # print(f"  skipping file {fid} (no epochs)")
                continue
            if fid == left_id:
                X_test = feats
                y_test = labels
            else:
                X_train_list.append(feats)
                y_train_list.append(labels)

        if X_test is None or len(X_train_list) == 0:
            # print(f"  Skipping fold {left_id}: insufficient data (train {len(X_train_list)}, test {X_test is not None})")
            continue

        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)

        # Clone model pipeline from p300
        if model_name in p300.models:
            model = clone(p300.models[model_name])
        elif model_name in p300.voting_models:
            model = clone(p300.voting_models[model_name])
        else:
            raise ValueError(f"Unknown model: {model_name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        bal = balanced_accuracy_score(y_test, y_pred)

        results.append({
            'left_out': left_id,
            'acc': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1),
            'balanced_accuracy': float(bal),
            'confusion_matrix': cm.tolist(),
            'n_test': int(len(y_test))
        })

        if verbose:
            # print(f"  Fold {left_id} acc={acc:.3f} f1={f1:.3f} bal_acc={bal:.3f} n_test={len(y_test)}")

    return results


def evaluate_with_pretrained(p300, files, model_path, verbose=True):
    """Evaluate a pre-trained model (joblib) on each subject separately."""
    results = []
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load pretrained model '{model_path}': {e}")

    for fid, eeg_f, stim_f in files:
        if verbose:
            # print(f"\nEvaluating pretrained model on subject {fid}...")
        feats, labels = load_subject_features(p300, eeg_f, stim_f)
        if feats is None:
            # print(f"  skipping file {fid} (no epochs)")
            continue

        try:
            y_pred = model.predict(feats)
        except Exception as e:
            # print(f"  prediction failed for subject {fid}: {e}")
            continue

        acc = accuracy_score(labels, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(labels, y_pred, average='binary', zero_division=0)
        cm = confusion_matrix(labels, y_pred)
        bal = balanced_accuracy_score(labels, y_pred)

        results.append({
            'subject': fid,
            'acc': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1),
            'balanced_accuracy': float(bal),
            'confusion_matrix': cm.tolist(),
            'n_test': int(len(labels))
        })

        if verbose:
            # print(f"  Subject {fid} acc={acc:.3f} f1={f1:.3f} bal_acc={bal:.3f} n_test={len(labels)}")

    return results


def main():
    parser = argparse.ArgumentParser(description='LOSO evaluation for p300_v1')
    parser.add_argument('--data-dir', default='data', help='Base data directory (defaults to data or data/p300/data)')
    parser.add_argument('--model', default='RandomForest', help='Model name (LDA, SVM, RandomForest, RF, Hard Voting, Soft Voting)')
    parser.add_argument('--dry-run', action='store_true', help='Only discover files and report; do not run training')
    parser.add_argument('--save', default=None, help='Path to save JSON results')
    parser.add_argument('--pretrained', default=None, help='Path to a pretrained joblib model to evaluate per-subject')
    args = parser.parse_args()

    # prefer data/p300/data layout
    repo_candidate = os.path.join(args.data_dir, 'p300', 'data')
    base = args.data_dir
    if os.path.isdir(repo_candidate):
        base = repo_candidate

    files = find_data_files(base)
    # print(f"Discovered {len(files)} subject files: {[f[0] for f in files]}")
    if len(files) == 0:
        # print("No data files found. Expected openbci-<n>.csv and stim-<n>.csv pairs under the --data-dir path.")
        return

    # Import P300Classifier lazily (so script can be dry-runed without heavy deps failing earlier)
    from p300_model import P300Classifier
    p300 = P300Classifier()

    if args.dry_run:
        # print("Dry run requested — stopping before LOSO training.")
        return

    # Normalize model name aliases (allow RF, rf -> RandomForest, "hard"/"soft" -> voting names)
    model_name = args.model
    mn = model_name.strip().lower()
    if mn in ('rf', 'randomforest', 'random_forest', 'random-forest'):
        model_name = 'RandomForest'
    elif mn in ('lda',):
        model_name = 'LDA'
    elif mn in ('svm',):
        model_name = 'SVM'
    elif mn in ('hard', 'hardvoting', 'hard_voting', 'hard voting'):
        model_name = 'Hard Voting'
    elif mn in ('soft', 'softvoting', 'soft_voting', 'soft voting'):
        model_name = 'Soft Voting'

    if args.pretrained:
        results = evaluate_with_pretrained(p300, files, args.pretrained)
    else:
        results = loso(p300, files, model_name=model_name)

    if len(results) == 0:
        # print("No LOSO folds completed — check that each file contains valid epochs.")
        return

    # Summarize with additional aggregates
    accs = [r['acc'] for r in results]
    f1s = [r['f1'] for r in results]
    bals = [r.get('balanced_accuracy', 0.0) for r in results]

    summary = {
        'folds': len(results),
        'mean_acc': float(np.mean(accs)),
        'std_acc': float(np.std(accs, ddof=0)),
        'mean_f1': float(np.mean(f1s)),
        'std_f1': float(np.std(f1s, ddof=0)),
        'mean_balanced_accuracy': float(np.mean(bals)),
        'std_balanced_accuracy': float(np.std(bals, ddof=0)),
        'results': results
    }

    # print("\n=== LOSO SUMMARY ===")
    # print(f"folds: {summary['folds']}  mean_acc={summary['mean_acc']:.3f} std_acc={summary['std_acc']:.3f} mean_f1={summary['mean_f1']:.3f}")

    if args.save:
        with open(args.save, 'w') as fh:
            json.dump(summary, fh, indent=2)
        # print(f"Saved results to {args.save}")


if __name__ == '__main__':
    main()
