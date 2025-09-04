import os
import argparse
import joblib
import numpy as np
from typing import List

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import VotingClassifier

from .config import V3Config
from .dataset import build_epochs
from .features import extract_features_per_channel, feature_names
from .models import get_classifiers, get_param_grids
from .csp import compute_csp_filters, csp_transform


def build_features(X_epochs: np.ndarray, fs: int) -> np.ndarray:
    feats = [extract_features_per_channel(epoch, fs) for epoch in X_epochs]
    return np.vstack(feats)


def cache_paths(cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    return (
        os.path.join(cache_dir, "features.joblib"),
        os.path.join(cache_dir, "labels.joblib"),
        os.path.join(cache_dir, "best_model.joblib"),
        os.path.join(cache_dir, "metrics.joblib"),
        os.path.join(cache_dir, "scaler.joblib"),
        os.path.join(cache_dir, "selected_names.joblib"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=V3Config.data_root, type=str)
    ap.add_argument("--runs", nargs="+", type=int, default=None)
    ap.add_argument("--channels", nargs="+", type=int, default=None)
    ap.add_argument("--use-cue", dest="use_cue", action="store_true")
    ap.add_argument("--no-use-cue", dest="use_cue", action="store_false")
    ap.set_defaults(use_cue=V3Config.use_cue_window)
    ap.add_argument("--slack-pre", type=float, default=V3Config.slack_pre)
    ap.add_argument("--slack-post", type=float, default=V3Config.slack_post)
    ap.add_argument("--fixed-len", type=float, default=None, help="Fixed epoch length in seconds; if set, overrides slack windows")
    ap.add_argument("--fs", type=int, default=V3Config.fs)
    ap.add_argument("--notch-50", action="store_true", default=V3Config.notch_50)
    ap.add_argument("--notch-60", action="store_true", default=V3Config.notch_60)
    ap.add_argument("--bp-low", type=float, default=V3Config.bp_low)
    ap.add_argument("--bp-high", type=float, default=V3Config.bp_high)
    ap.add_argument("--bp-order", type=int, default=V3Config.bp_order)
    ap.add_argument("--top-k", type=int, default=V3Config.top_k)
    ap.add_argument("--car", action="store_true", help="Apply common average reference before filtering")
    ap.add_argument("--winsor", type=float, default=None, help="Winsorize each epoch per-channel at given percentile (e.g., 0.5)")
    ap.add_argument("--use-csp", action="store_true", help="Augment features with CSP log-variance")
    ap.add_argument("--csp-components", type=int, default=6)
    ap.add_argument("--test-size", type=float, default=V3Config.test_size)
    ap.add_argument("--cv", type=str, default=None, choices=[None, "loso"], help="Cross-validation mode: loso = leave-one-run-out")
    ap.add_argument("--robust-scale", action="store_true", help="Use RobustScaler instead of StandardScaler (LOSO fold内で適用)")
    ap.add_argument("--sweep-fixed", nargs="*", type=float, default=None, help="Sweep fixed window lengths in LOSO (e.g., 2.0 2.5 3.0)")
    ap.add_argument("--random-state", type=int, default=V3Config.random_state)
    ap.add_argument("--cache-dir", type=str, default=V3Config.cache_dir)
    ap.add_argument("--debug-max-trials", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="Faster run: use a small classifier set without GridSearch/Voting")
    args = ap.parse_args()

    cfg = V3Config()
    data_root = args.data_root
    runs = args.runs if args.runs is not None else cfg.runs
    channels = args.channels if args.channels is not None else cfg.channels

    # Build a cache subfolder keyed by data-dependent config to prevent stale re-use
    runs_key = '-'.join(map(str, runs))
    ch_key = '-'.join(map(str, channels))
    cache_id = (
        f"r{runs_key}_ch{ch_key}"
        f"_cue{int(args.use_cue)}_pre{args.slack_pre}_post{args.slack_post}"
        f"_fix{args.fixed_len if args.fixed_len is not None else 0}"
        f"_fs{args.fs}_bp{args.bp_low}-{args.bp_high}-o{args.bp_order}"
    f"_n50{int(args.notch_50)}_n60{int(args.notch_60)}"
    f"_car{int(args.car)}_win{args.winsor if args.winsor is not None else 0}"
        f"_csp{int(args.use_csp)}-{args.csp_components if args.use_csp else 0}"
    )
    effective_cache_dir = os.path.join(args.cache_dir, cache_id)
    fX, fy, fmodel, fmetrics, fscaler, fselected = cache_paths(effective_cache_dir)

    if os.path.exists(fX) and os.path.exists(fy):
        X = joblib.load(fX)
        y = joblib.load(fy)
        # print("[Cache HIT] features & labels loaded.")
    else:
        # Build epochs from raw
        X_epochs, y, run_ids = build_epochs(
            data_root=data_root,
            runs=runs,
            channels=channels,
            fs=args.fs,
            use_cue_window=args.use_cue,
            fixed_len=args.fixed_len,
            slack_pre=args.slack_pre,
            slack_post=args.slack_post,
            notch_50=args.notch_50,
            notch_60=args.notch_60,
            bp_low=args.bp_low,
            bp_high=args.bp_high,
            bp_order=args.bp_order,
            car=args.car,
            winsor=args.winsor,
            debug_max_trials=args.debug_max_trials,
        )
        # mi_v1-style artifact removal (amplitude/variance)
        amps = np.array([np.max(np.abs(ep)) for ep in X_epochs])
        vars_ = np.array([np.var(ep) for ep in X_epochs])
        a_th = np.percentile(amps, 95.0)
        v_th = np.percentile(vars_, 95.0)
        keep = (amps <= a_th) & (vars_ <= v_th)
        kept = int(keep.sum())
        # print(f"[Artifacts] kept {kept}/{len(X_epochs)} epochs (amp<= {a_th:.2f}, var<= {v_th:.2f})")
        X_epochs = X_epochs[keep]
        y = y[keep]
        # Extract features
        X = build_features(X_epochs, args.fs)
        # Note: For LOSO we will compute CSP per-fold to avoid leakage.
        joblib.dump(X, fX)
        joblib.dump(y, fy)
        joblib.dump(run_ids, os.path.join(effective_cache_dir, "run_ids.joblib"))
        # print("[Cache SAVE] features & labels saved.")

    if args.cv == "loso":
        # Perform leave-one-run-out CV using run_ids
        run_ids_path = os.path.join(effective_cache_dir, "run_ids.joblib")
        if os.path.exists(run_ids_path):
            run_ids = joblib.load(run_ids_path)
        else:
            # fall back to rebuilding minimal run_ids by reloading epochs without cache
            X_epochs_tmp, y_tmp, run_ids = build_epochs(
                data_root=data_root,
                runs=runs,
                channels=channels,
                fs=args.fs,
                use_cue_window=args.use_cue,
                fixed_len=args.fixed_len,
                slack_pre=args.slack_pre,
                slack_post=args.slack_post,
                notch_50=args.notch_50,
                notch_60=args.notch_60,
                bp_low=args.bp_low,
                bp_high=args.bp_high,
                bp_order=args.bp_order,
                car=args.car,
                winsor=args.winsor,
                debug_max_trials=args.debug_max_trials,
            )

    # Always derive folds from the current epoch build later to avoid mismatch with cache
    # unique_runs will be computed from run_ids_all per fixed_len sweep
        fixed_lens = args.sweep_fixed if args.sweep_fixed else [args.fixed_len]
        best_overall = None
        for flen in fixed_lens:
            # Build all epochs/features for this window length
            X_epochs_all, y_all, run_ids_all = build_epochs(
                data_root=data_root,
                runs=runs,
                channels=channels,
                fs=args.fs,
                use_cue_window=args.use_cue,
                fixed_len=flen,
                slack_pre=args.slack_pre,
                slack_post=args.slack_post,
                notch_50=args.notch_50,
                notch_60=args.notch_60,
                bp_low=args.bp_low,
                bp_high=args.bp_high,
                bp_order=args.bp_order,
                car=args.car,
                winsor=args.winsor,
                debug_max_trials=args.debug_max_trials,
            )
            X_base_all = build_features(X_epochs_all, args.fs)

            # Derive unique runs from the current build to avoid empty folds under debug caps
            unique_runs = np.unique(run_ids_all)
            fold_metrics = []
            for test_run in unique_runs:
                tr_mask = run_ids_all != test_run
                te_mask = run_ids_all == test_run
                if te_mask.sum() == 0 or tr_mask.sum() == 0:
                    continue
                # print(f"[LOSO] Test run {int(test_run)}: te={int(te_mask.sum())}, tr={int(tr_mask.sum())}")

                if args.use_csp:
                    W, _ = compute_csp_filters(X_epochs_all[tr_mask], y_all[tr_mask], n_components=args.csp_components)
                    csp_tr = np.vstack([csp_transform(ep, W) for ep in X_epochs_all[tr_mask]])
                    csp_te = np.vstack([csp_transform(ep, W) for ep in X_epochs_all[te_mask]])
                    X_tr_raw = np.hstack([X_base_all[tr_mask], csp_tr])
                    X_te_raw = np.hstack([X_base_all[te_mask], csp_te])
                else:
                    X_tr_raw = X_base_all[tr_mask]
                    X_te_raw = X_base_all[te_mask]
                y_tr, y_te = y_all[tr_mask], y_all[te_mask]

                selector = SelectKBest(score_func=mutual_info_classif, k=min(args.top_k, X_tr_raw.shape[1]))
                X_tr = selector.fit_transform(X_tr_raw, y_tr)
                X_te = selector.transform(X_te_raw)
                scaler = RobustScaler() if args.robust_scale else StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_te = scaler.transform(X_te)

                clfs = get_classifiers()
                grids = get_param_grids()
                if args.fast:
                    # keep only light, strong baselines
                    clfs = {k: v for k, v in clfs.items() if k in ("LDA", "SVM_Linear")}
                best_f1 = -1.0
                best_name, best_model = None, None
                trained = []
                for name, clf in clfs.items():
                    if not args.fast and name in grids:
                        grid = GridSearchCV(clf, grids[name], cv=3, n_jobs=-1)
                        grid.fit(X_tr, y_tr)
                        model = grid.best_estimator_
                    else:
                        model = clf.fit(X_tr, y_tr)
                    trained.append((name, model))
                    y_pred = model.predict(X_te)
                    f1 = f1_score(y_te, y_pred)
                    if f1 > best_f1:
                        best_f1, best_name, best_model = f1, name, model

                # try voting
                if not args.fast:
                    try:
                        hard = VotingClassifier(trained, voting="hard").fit(X_tr, y_tr)
                        y_pred = hard.predict(X_te)
                        f1 = f1_score(y_te, y_pred)
                        if f1 > best_f1:
                            best_f1, best_name, best_model = f1, "VotingHard", hard
                    except Exception:
                        pass
                    soft_models = [(n, m) for n, m in trained if hasattr(m, "predict_proba")]
                    if soft_models:
                        try:
                            soft = VotingClassifier(soft_models, voting="soft").fit(X_tr, y_tr)
                            y_pred = soft.predict(X_te)
                            f1 = f1_score(y_te, y_pred)
                            if f1 > best_f1:
                                best_f1, best_name, best_model = f1, "VotingSoft", soft
                        except Exception:
                            pass
                y_pred = best_model.predict(X_te)
                fold_metrics.append({
                    "run": int(test_run),
                    "accuracy": float(accuracy_score(y_te, y_pred)),
                    "precision": float(precision_score(y_te, y_pred)),
                    "recall": float(recall_score(y_te, y_pred)),
                    "f1": float(f1_score(y_te, y_pred)),
                })

            mean_metrics = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in ["accuracy", "precision", "recall", "f1"]}
            # print(f"\nLOSO (fixed_len={flen}) per-run metrics:")
            for fm in fold_metrics:
                # print(f"  run {fm['run']}: acc={fm['accuracy']:.3f} f1={fm['f1']:.3f}")
            # print("Mean:", mean_metrics)
            if best_overall is None or mean_metrics["f1"] > best_overall["mean"]["f1"]:
                best_overall = {"fixed_len": flen, "folds": fold_metrics, "mean": mean_metrics}

        # print("\nBest over sweep:", best_overall)
        joblib.dump(best_overall, os.path.join(effective_cache_dir, "loso_metrics.joblib"))
        return
    else:
        # Non-LOSO: proceed with global feature selection and scaling
        n_ch = len(channels)
        names = feature_names(n_ch)
        if args.use_csp:
            # Compute CSP on full set to append to features
            run_ids_path = os.path.join(effective_cache_dir, "run_ids.joblib")
            if os.path.exists(run_ids_path):
                # Need epochs to compute CSP; rebuild quickly
                X_epochs_all, y_all, _ = build_epochs(
                    data_root=data_root,
                    runs=runs,
                    channels=channels,
                    fs=args.fs,
                    use_cue_window=args.use_cue,
                    fixed_len=args.fixed_len,
                    slack_pre=args.slack_pre,
                    slack_post=args.slack_post,
                    notch_50=args.notch_50,
                    notch_60=args.notch_60,
                    bp_low=args.bp_low,
                    bp_high=args.bp_high,
                    bp_order=args.bp_order,
                    debug_max_trials=args.debug_max_trials,
                )
                W, _ = compute_csp_filters(X_epochs_all, y_all, n_components=args.csp_components)
                csp_feats = np.vstack([csp_transform(ep, W) for ep in X_epochs_all])
                X = np.hstack([X, csp_feats])
                names = names + [f"CSP_{i}" for i in range(args.csp_components)]
                # Persist CSP weights so inference can compute CSP features from raw epochs
                try:
                    wpath = os.path.join(effective_cache_dir, 'csp_W.joblib')
                    joblib.dump(W, wpath)
                    # print(f"Saved CSP weights to {wpath}")
                except Exception:
                    # print('Warning: failed to save CSP weights to cache')
        # Safety: ensure names length matches X feature dimension
        if len(names) < X.shape[1]:
            names = names + [f"f{i}" for i in range(len(names), X.shape[1])]
        elif len(names) > X.shape[1]:
            names = names[:X.shape[1]]

        selector = SelectKBest(score_func=mutual_info_classif, k=min(args.top_k, X.shape[1]))
        X_sel = selector.fit_transform(X, y)
        sel_idx = selector.get_support(indices=True)
        sel_names = [names[i] for i in sel_idx]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sel)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=args.test_size, stratify=y, random_state=args.random_state
        )

    clfs = get_classifiers()
    grids = get_param_grids()

    best_acc = -1.0
    best_f1 = -1.0
    best_name = None
    best_model = None
    best_metrics = None
    trained = []

    for name, clf in clfs.items():
        # print(f"Training {name}...")
        if name in grids:
            grid = GridSearchCV(clf, grids[name], cv=3, n_jobs=-1)
            grid.fit(X_train, y_train)
            model = grid.best_estimator_
        else:
            model = clf.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
        trained.append((name, model))
        # print(f"  => acc={acc:.3f} f1={f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_acc = acc
            best_name = name
            best_model = model
            best_metrics = metrics

    # Voting ensembles
    hard = VotingClassifier(trained, voting="hard").fit(X_train, y_train)
    y_pred = hard.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    if f1 > best_f1:
        best_f1, best_acc, best_name, best_model = f1, acc, "VotingHard", hard
        best_metrics = {"accuracy": acc, "precision": precision_score(y_test, y_pred),
                        "recall": recall_score(y_test, y_pred), "f1": f1}

    soft_models = [(n, m) for n, m in trained if hasattr(m, "predict_proba")]
    if soft_models:
        soft = VotingClassifier(soft_models, voting="soft").fit(X_train, y_train)
        y_pred = soft.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1, best_acc, best_name, best_model = f1, acc, "VotingSoft", soft
            best_metrics = {"accuracy": acc, "precision": precision_score(y_test, y_pred),
                            "recall": recall_score(y_test, y_pred), "f1": f1}

    # print("\nBest model:", best_name)
    # print("Metrics:", best_metrics)
    # print("\nClassification report:\n", classification_report(y_test, best_model.predict(X_test)))

    # Cache artifacts
    joblib.dump(best_model, fmodel)
    joblib.dump(best_metrics, fmetrics)
    joblib.dump(scaler, fscaler)
    joblib.dump(sel_names, fselected)
    # print(f"Saved model and artifacts to {effective_cache_dir}")

    # Write a manifest.json so deployers can deterministically load features
    try:
        import json
        sel_idx_list = sel_idx.tolist() if hasattr(sel_idx, 'tolist') else list(sel_idx)
        manifest = {
            'n_channels': n_ch,
            'csp_components': args.csp_components if args.use_csp else 0,
            'feature_order': names,
            'selected_names': sel_names,
            'selected_indices': sel_idx_list,
            'scaler_n_features_in': getattr(scaler, 'n_features_in_', None),
            'sklearn_version': getattr(__import__('sklearn'), '__version__', None),
        }
        with open(os.path.join(effective_cache_dir, 'manifest.json'), 'w') as mf:
            json.dump(manifest, mf, indent=2)
        # print(f'Wrote manifest to {os.path.join(effective_cache_dir, "manifest.json")}')
    except Exception:
        # print('Warning: failed to write manifest.json')

    # Write a small summary log like mi_v1
    logs_dir = os.path.join(os.path.dirname(args.cache_dir), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    with open(os.path.join(logs_dir, "summary.txt"), "w") as f:
        f.write("=== mi_v3 Summary ===\n")
        f.write(f"Best Model: {best_name}\n")
        for k, v in best_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("\nSelected Features:\n")
        f.write(', '.join(sel_names))


if __name__ == "__main__":
    main()
