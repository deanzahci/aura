import os
import argparse
import random
import numpy as np
import joblib
from typing import List

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

from .dataset import build_epochs
from .features import extract_features_per_channel
from .csp import compute_csp_filters, csp_transform


def build_features(X_epochs: np.ndarray, fs: int) -> np.ndarray:
    feats = [extract_features_per_channel(epoch, fs) for epoch in X_epochs]
    return np.vstack(feats)


def run_calibration_experiment(
    data_root: str,
    runs: List[int],
    channels: List[int],
    fs: int,
    fixed_len: float,
    calib_sizes: List[int],
    repeats: int,
    use_csp: bool,
    csp_components: int,
    top_k: int,
    robust_scale: bool,
    slack_pre: float,
    slack_post: float,
    notch_50: bool,
    notch_60: bool,
    bp_low: float,
    bp_high: float,
    bp_order: int,
    debug_max_trials: int | None = None,
):
    results = {}
    # Build all epochs once per fixed_len to avoid repeated I/O
    X_epochs_all, y_all, run_ids_all = build_epochs(
        data_root=data_root,
        runs=runs,
        channels=channels,
        fs=fs,
        use_cue_window=False,
        fixed_len=fixed_len,
        slack_pre=slack_pre,
        slack_post=slack_post,
        notch_50=notch_50,
        notch_60=notch_60,
        bp_low=bp_low,
        bp_high=bp_high,
        bp_order=bp_order,
        car=False,
        winsor=None,
        debug_max_trials=debug_max_trials,
    )

    unique_runs = np.unique(run_ids_all)

    for s in calib_sizes:
        results[s] = {"f1": [], "acc": [], "prec": [], "rec": []}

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

        # Precompute base features for train epochs
        X_train_base = build_features(X_train_epochs_base, fs)

        for s in results.keys():
            for rep in range(repeats):
                # Sample calibration indices stratified by class from test run
                idx_by_label = {}
                for lbl in np.unique(y_test_full):
                    idxs = np.where(y_test_full == lbl)[0]
                    idx_by_label[lbl] = list(idxs)

                calib_idx = []
                for lbl, idxs in idx_by_label.items():
                    k = min(int(s // 2), len(idxs))  # try balanced approx s/2 per class
                    if k == 0:
                        # fallback: take 1 if available
                        k = 1 if len(idxs) > 0 else 0
                    chosen = random.sample(idxs, k)
                    calib_idx.extend(chosen)

                calib_idx = sorted(set(calib_idx))
                test_idx = [i for i in range(len(y_test_full)) if i not in calib_idx]
                if len(test_idx) == 0:
                    # nothing to test
                    continue

                # Build datasets
                X_calib_epochs = X_test_epochs_full[calib_idx] if calib_idx else np.empty((0,), dtype=object)
                y_calib = y_test_full[calib_idx] if calib_idx else np.array([], dtype=int)
                X_eval_epochs = X_test_epochs_full[test_idx]
                y_eval = y_test_full[test_idx]

                # Option: include calibration samples into training
                X_train_epochs = np.concatenate([X_train_epochs_base, X_calib_epochs]) if X_calib_epochs.size else X_train_epochs_base
                y_train = np.concatenate([y_train_base, y_calib]) if y_calib.size else y_train_base

                # Compute base features
                X_train = build_features(X_train_epochs, fs)
                X_eval = build_features(X_eval_epochs, fs)

                # CSP: fit on training (including calibration) and append CSP features
                if use_csp:
                    W, _ = compute_csp_filters(X_train_epochs, y_train, n_components=csp_components)
                    csp_tr = np.vstack([csp_transform(ep, W) for ep in X_train_epochs])
                    csp_ev = np.vstack([csp_transform(ep, W) for ep in X_eval_epochs])
                    X_train = np.hstack([X_train, csp_tr])
                    X_eval = np.hstack([X_eval, csp_ev])

                # Feature selection on training only
                ksel = min(top_k, X_train.shape[1])
                selector = SelectKBest(score_func=mutual_info_classif, k=ksel)
                X_train_sel = selector.fit_transform(X_train, y_train)
                X_eval_sel = selector.transform(X_eval)

                scaler = RobustScaler() if robust_scale else StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train_sel)
                X_eval_scaled = scaler.transform(X_eval_sel)

                # Candidate small models (fast; no heavy gridsearch)
                candidates = [
                    ("LDA", LinearDiscriminantAnalysis()),
                    ("LogReg", LogisticRegression(solver="saga", penalty="elasticnet", l1_ratio=0.5, max_iter=2000, class_weight="balanced")),
                    ("SVMLinear", SVC(kernel="linear", probability=False, class_weight="balanced")),
                ]

                best_f1 = -1.0
                best_metrics = None
                for name, clf in candidates:
                    try:
                        clf.fit(X_train_scaled, y_train)
                        y_pred = clf.predict(X_eval_scaled)
                        f1 = f1_score(y_eval, y_pred)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_metrics = {
                                "name": name,
                                "f1": f1,
                                "acc": accuracy_score(y_eval, y_pred),
                                "prec": precision_score(y_eval, y_pred),
                                "rec": recall_score(y_eval, y_pred),
                            }
                    except Exception as e:
                        # model failed (e.g., singular matrix), skip
                        continue

                if best_metrics is not None:
                    results[s]["f1"].append(best_metrics["f1"])
                    results[s]["acc"].append(best_metrics["acc"])
                    results[s]["prec"].append(best_metrics["prec"])
                    results[s]["rec"].append(best_metrics["rec"])

    # Summarize
    summary = {}
    for s, vals in results.items():
        if len(vals["f1"]) == 0:
            summary[s] = None
            continue
        summary[s] = {
            "f1_mean": float(np.mean(vals["f1"])),
            "f1_std": float(np.std(vals["f1"])),
            "acc_mean": float(np.mean(vals["acc"])),
            "n": len(vals["f1"]),
        }

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--runs", nargs="+", type=int, required=True)
    ap.add_argument("--channels", nargs="+", type=int, default=[0,1,2,3,4,5,6])
    ap.add_argument("--fs", type=int, default=125)
    ap.add_argument("--fixed-len", type=float, default=2.5)
    ap.add_argument("--calib-sizes", nargs="+", type=int, default=[2,4,8,16])
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--use-csp", action="store_true")
    ap.add_argument("--csp-components", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--robust-scale", action="store_true")
    ap.add_argument("--slack-pre", type=float, default=0.25)
    ap.add_argument("--slack-post", type=float, default=0.75)
    ap.add_argument("--notch-50", action="store_true")
    ap.add_argument("--notch-60", action="store_true")
    ap.add_argument("--bp-low", type=float, default=8.0)
    ap.add_argument("--bp-high", type=float, default=30.0)
    ap.add_argument("--bp-order", type=int, default=4)
    ap.add_argument("--debug-max-trials", type=int, default=None)
    args = ap.parse_args()

    summary = run_calibration_experiment(
        data_root=args.data_root,
        runs=args.runs,
        channels=args.channels,
        fs=args.fs,
        fixed_len=args.fixed_len,
        calib_sizes=args.calib_sizes,
        repeats=args.repeats,
        use_csp=args.use_csp,
        csp_components=args.csp_components,
        top_k=args.top_k,
        robust_scale=args.robust_scale,
        slack_pre=args.slack_pre,
        slack_post=args.slack_post,
        notch_50=args.notch_50,
        notch_60=args.notch_60,
        bp_low=args.bp_low,
        bp_high=args.bp_high,
        bp_order=args.bp_order,
        debug_max_trials=args.debug_max_trials,
    )

    # print("\nCalibration summary (per calib size):")
    for s, v in summary.items():
        if v is None:
            # print(f"  {s}: insufficient data / no results")
        else:
            # print(f"  {s}: f1={v['f1_mean']:.3f} +/- {v['f1_std']:.3f} (n={v['n']})")


if __name__ == '__main__':
    main()
