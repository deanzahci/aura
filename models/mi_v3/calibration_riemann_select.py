"""
Calibration-driven model selection including Riemannian methods.
For each test run, sample k calibration trials from the run, train candidate
pipelines (feature-based and Riemannian) on train+calib and evaluate on held-out
trials from that run. Aggregate results by calib size.
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import joblib
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.decomposition import PCA

from .dataset import build_epochs
from .features import extract_features_per_channel
from .csp import compute_csp_filters, csp_transform
from .train_riemann import estimate_covariance, riemann_mean, tangent_space_mapping, MinimumDistanceClassifier


def build_features(X_epochs: np.ndarray, fs: int) -> np.ndarray:
    feats = [extract_features_per_channel(epoch, fs) for epoch in X_epochs]
    return np.vstack(feats)


def evaluate_candidates(X_train_epochs, y_train, X_eval_epochs, y_eval, params):
    """Train and evaluate multiple candidate pipelines; return best name and metrics."""
    fs = params['fs']
    use_csp = params['use_csp']
    csp_components = params['csp_components']
    top_k = params['top_k']
    robust_scale = params['robust_scale']

    # Feature-based baseline
    X_train = build_features(X_train_epochs, fs)
    X_eval = build_features(X_eval_epochs, fs)

    if use_csp:
        W, _ = compute_csp_filters(X_train_epochs, y_train, n_components=csp_components)
        csp_tr = np.vstack([csp_transform(ep, W) for ep in X_train_epochs])
        csp_ev = np.vstack([csp_transform(ep, W) for ep in X_eval_epochs])
        X_train = np.hstack([X_train, csp_tr])
        X_eval = np.hstack([X_eval, csp_ev])

    ksel = min(top_k, X_train.shape[1])
    selector = SelectKBest(score_func=mutual_info_classif, k=ksel)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_eval_sel = selector.transform(X_eval)

    scaler = RobustScaler() if robust_scale else StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_eval_scaled = scaler.transform(X_eval_sel)

    candidates = [
        ("LDA", LinearDiscriminantAnalysis()),
        ("LogReg", LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0.5, max_iter=2000, class_weight='balanced')),
        ("SVMLinear", SVC(kernel='linear', class_weight='balanced'))
    ]

    best_name = None
    best_f1 = -1
    best_metrics = None

    for name, clf in candidates:
        try:
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_eval_scaled)
            f1 = f1_score(y_eval, y_pred, average='weighted', zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_name = name
                best_metrics = {
                    'name': name,
                    'f1': f1,
                    'acc': accuracy_score(y_eval, y_pred),
                    'prec': precision_score(y_eval, y_pred, average='weighted', zero_division=0),
                    'rec': recall_score(y_eval, y_pred, average='weighted', zero_division=0)
                }
        except Exception:
            continue

    # Riemannian MDM (SCM)
    try:
        # Build covariance matrices per epoch
        train_cov = np.array([estimate_covariance(ep, method='scm') for ep in X_train_epochs])
        eval_cov = np.array([estimate_covariance(ep, method='scm') for ep in X_eval_epochs])

        mdm = MinimumDistanceClassifier()
        mdm.fit(train_cov, np.array(y_train))
        y_pred = mdm.predict(eval_cov)
        f1 = f1_score(y_eval, y_pred, average='weighted', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_name = 'Riemannian_MDM'
            best_metrics = {'name': 'Riemannian_MDM', 'f1': f1, 'acc': accuracy_score(y_eval, y_pred), 'prec': precision_score(y_eval, y_pred, average='weighted', zero_division=0), 'rec': recall_score(y_eval, y_pred, average='weighted', zero_division=0)}
    except Exception:
        pass

    # Riemannian TangentSpace + LDA
    try:
        train_cov = np.array([estimate_covariance(ep, method='scm') for ep in X_train_epochs])
        eval_cov = np.array([estimate_covariance(ep, method='scm') for ep in X_eval_epochs])
        reference = riemann_mean(train_cov)
        X_train_ts = tangent_space_mapping(train_cov, reference)
        X_eval_ts = tangent_space_mapping(eval_cov, reference)

        scaler2 = StandardScaler()
        X_train_ts_s = scaler2.fit_transform(X_train_ts)
        X_eval_ts_s = scaler2.transform(X_eval_ts)

        lda = LinearDiscriminantAnalysis()
        lda.fit(X_train_ts_s, y_train)
        y_pred = lda.predict(X_eval_ts_s)
        f1 = f1_score(y_eval, y_pred, average='weighted', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_name = 'Riemannian_TS_LDA'
            best_metrics = {'name': 'Riemannian_TS_LDA', 'f1': f1, 'acc': accuracy_score(y_eval, y_pred), 'prec': precision_score(y_eval, y_pred, average='weighted', zero_division=0), 'rec': recall_score(y_eval, y_pred, average='weighted', zero_division=0)}
    except Exception:
        pass

    return best_name, best_metrics


def run_calib_selection(args):
    cache_dir = Path('models/mi_v3/cache')
    cache_dir.mkdir(exist_ok=True)

    # Load epochs
    X_epochs_all, y_all, run_ids_all = build_epochs(
        data_root=args.data_root,
        runs=args.runs,
        channels=args.channels,
        fs=args.fs,
        use_cue_window=False,
        fixed_len=args.fixed_len,
        slack_pre=args.slack_pre,
        slack_post=args.slack_post,
        notch_50=args.notch_50,
        notch_60=args.notch_60,
        bp_low=args.bp_low,
        bp_high=args.bp_high,
        bp_order=args.bp_order,
        car=False,
        winsor=None,
        debug_max_trials=args.debug_max_trials,
    )

    unique_runs = np.unique(run_ids_all)

    results = {s: [] for s in args.calib_sizes}

    for test_run in unique_runs:
        tr_mask_all = run_ids_all != test_run
        te_mask_all = run_ids_all == test_run

        X_train_epochs_base = X_epochs_all[tr_mask_all]
        y_train_base = y_all[tr_mask_all]

        X_test_epochs_full = X_epochs_all[te_mask_all]
        y_test_full = y_all[te_mask_all]

        n_test = len(y_test_full)
        if n_test < 4:
            # print(f"Skipping test run {test_run}: too few trials ({n_test})")
            continue

        for s in args.calib_sizes:
            for rep in range(args.repeats):
                # stratified sample from test run per class
                idx_by_label = {}
                for lbl in np.unique(y_test_full):
                    idxs = np.where(y_test_full == lbl)[0]
                    idx_by_label[lbl] = list(idxs)

                calib_idx = []
                for lbl, idxs in idx_by_label.items():
                    k = min(int(s // 2), len(idxs))
                    if k == 0:
                        k = 1 if len(idxs) > 0 else 0
                    chosen = random.sample(idxs, k)
                    calib_idx.extend(chosen)

                calib_idx = sorted(set(calib_idx))
                test_idx = [i for i in range(len(y_test_full)) if i not in calib_idx]
                if len(test_idx) == 0:
                    continue

                X_calib_epochs = X_test_epochs_full[calib_idx] if calib_idx else np.empty((0,), dtype=object)
                y_calib = y_test_full[calib_idx] if calib_idx else np.array([], dtype=int)
                X_eval_epochs = X_test_epochs_full[test_idx]
                y_eval = y_test_full[test_idx]

                # Combine train + calib
                if X_calib_epochs.size:
                    X_train_epochs = np.concatenate([X_train_epochs_base, X_calib_epochs])
                    y_train = np.concatenate([y_train_base, y_calib])
                else:
                    X_train_epochs = X_train_epochs_base
                    y_train = y_train_base

                params = {
                    'fs': args.fs,
                    'use_csp': args.use_csp,
                    'csp_components': args.csp_components,
                    'top_k': args.top_k,
                    'robust_scale': args.robust_scale
                }

                best_name, best_metrics = evaluate_candidates(X_train_epochs, y_train, X_eval_epochs, y_eval, params)
                if best_metrics is not None:
                    results[s].append(best_metrics)

    # summarize
    summary = {}
    for s, vals in results.items():
        if len(vals) == 0:
            summary[s] = None
            continue
        f1s = [v['f1'] for v in vals]
        summary[s] = {'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)), 'n': len(f1s)}

    out_file = cache_dir / 'calibration_riemann_results.json'
    with open(out_file, 'w') as f:
        json.dump({'summary': summary, 'raw': results}, f, indent=2)

    # print('\nCalibration selection summary:')
    for s, v in summary.items():
        if v is None:
            # print(f'  {s}: no results')
        else:
            # print(f"  {s}: f1={v['f1_mean']:.3f} ± {v['f1_std']:.3f} (n={v['n']})")

    # print(f"Results saved to: {out_file}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=str, required=True)
    ap.add_argument('--runs', nargs='+', type=int, default=[1,2,3])
    ap.add_argument('--channels', nargs='+', type=int, default=[0,1,2,3,4,5,6])
    ap.add_argument('--fs', type=int, default=125)
    ap.add_argument('--fixed-len', type=float, default=2.5)
    ap.add_argument('--calib-sizes', nargs='+', type=int, default=[2,4,8,16])
    ap.add_argument('--repeats', type=int, default=8)
    ap.add_argument('--use-csp', action='store_true')
    ap.add_argument('--csp-components', type=int, default=8)
    ap.add_argument('--top-k', type=int, default=128)
    ap.add_argument('--robust-scale', action='store_true')
    ap.add_argument('--slack-pre', type=float, default=0.25)
    ap.add_argument('--slack-post', type=float, default=0.75)
    ap.add_argument('--notch-50', action='store_true')
    ap.add_argument('--notch-60', action='store_true')
    ap.add_argument('--bp-low', type=float, default=8.0)
    ap.add_argument('--bp-high', type=float, default=30.0)
    ap.add_argument('--bp-order', type=int, default=4)
    ap.add_argument('--debug-max-trials', type=int, default=None)
    args = ap.parse_args()

    run_calib_selection(args)
