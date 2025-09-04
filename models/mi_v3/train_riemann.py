"""
Riemannian Geometry-based training pipeline for mi_v3.
Uses covariance matrices as features in Riemannian manifold space.
Lightweight implementation without pyriemann dependency.
"""

import os
import argparse
import joblib
import numpy as np
from typing import List
from scipy.linalg import eigh, solve, logm, expm, sqrtm
import scipy.linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.covariance import LedoitWolf, OAS

from .config import V3Config
from .dataset import build_epochs


def estimate_covariance(epoch: np.ndarray, method: str = 'scm') -> np.ndarray:
    """
    Estimate covariance matrix from single epoch.
    
    Args:
        epoch: (n_samples, n_channels)
        method: 'scm' (sample covariance) or 'ledoit_wolf'
    
    Returns:
        Covariance matrix (n_channels, n_channels)
    """
    if method == 'scm':
        # Sample covariance matrix
        X = epoch.T  # (n_channels, n_samples)
        X = X - X.mean(axis=1, keepdims=True)  # Center
        cov = X @ X.T / max(X.shape[1] - 1, 1)
    elif method == 'ledoit_wolf':
        # Use sklearn's LedoitWolf for stable shrinkage
        lw = LedoitWolf().fit(epoch)
        cov = lw.covariance_
    elif method == 'oas':
        oas = OAS().fit(epoch)
        cov = oas.covariance_
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return cov


def riemann_mean(covs: np.ndarray, max_iter: int = 50, tol: float = 1e-6) -> np.ndarray:
    """
    Compute Riemannian mean of covariance matrices.
    
    Args:
        covs: (n_matrices, n_channels, n_channels)
    
    Returns:
        Mean covariance matrix (n_channels, n_channels)
    """
    n_matrices, n_channels, _ = covs.shape
    
    # Initialize with arithmetic mean
    C = np.mean(covs, axis=0)
    
    for i in range(max_iter):
        C_old = C.copy()

        # Compute log-Euclidean update
        C_sqrt_inv = np.linalg.inv(sqrtm(C))
        logs = []
        for cov in covs:
            temp = C_sqrt_inv @ cov @ C_sqrt_inv
            logs.append(logm(temp))

        log_mean = np.mean(logs, axis=0)
        C_sqrt = sqrtm(C)
        C = C_sqrt @ expm(log_mean) @ C_sqrt
        
        # Check convergence
        if np.linalg.norm(C - C_old, 'fro') < tol:
            break
    
    return np.real_if_close(C)


def riemann_distance(C1: np.ndarray, C2: np.ndarray) -> float:
    """
    Compute Riemannian distance between two covariance matrices.
    """
    C1_sqrt_inv = np.linalg.inv(sqrtm(C1))
    temp = C1_sqrt_inv @ C2 @ C1_sqrt_inv
    eigenvals = eigh(temp, eigvals_only=True)
    eigenvals = np.clip(np.real_if_close(eigenvals), 1e-12, None)
    return float(np.sqrt(np.sum(np.log(eigenvals) ** 2)))


def tangent_space_mapping(covs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Map covariance matrices to tangent space at reference point.
    
    Args:
        covs: (n_matrices, n_channels, n_channels)
        reference: Reference covariance matrix (n_channels, n_channels)
    
    Returns:
        Tangent vectors (n_matrices, n_features)
    """
    n_matrices, n_channels, _ = covs.shape
    ref_sqrt_inv = np.linalg.inv(sqrtm(reference))
    
    tangents = []
    for cov in covs:
        temp = ref_sqrt_inv @ cov @ ref_sqrt_inv
        log_temp = logm(temp)
        # Vectorize upper triangular part
        idx = np.triu_indices(n_channels)
        tangent_vec = log_temp[idx]
        # Apply sqrt(2) to off-diagonal elements
        tangent_vec[idx[0] != idx[1]] *= np.sqrt(2)
        tangents.append(np.real_if_close(tangent_vec))
    
    return np.array(tangents)


class MinimumDistanceClassifier:
    """Minimum Distance to Mean classifier in Riemannian space."""
    
    def __init__(self):
        self.class_means_ = {}
        self.classes_ = None
    
    def fit(self, X_cov: np.ndarray, y: np.ndarray):
        """
        Fit classifier.
        
        Args:
            X_cov: Covariance matrices (n_samples, n_channels, n_channels)
            y: Labels (n_samples,)
        """
        self.classes_ = np.unique(y)
        
        for cls in self.classes_:
            cls_covs = X_cov[y == cls]
            self.class_means_[cls] = riemann_mean(cls_covs)
        
        return self
    
    def predict(self, X_cov: np.ndarray) -> np.ndarray:
        """Predict labels for covariance matrices."""
        predictions = []
        
        for cov in X_cov:
            distances = {}
            for cls, mean_cov in self.class_means_.items():
                distances[cls] = riemann_distance(cov, mean_cov)
            
            pred_cls = min(distances, key=distances.get)
            predictions.append(pred_cls)
        
        return np.array(predictions)


def build_riemann_features(X_epochs: np.ndarray, method: str = 'ledoit_wolf') -> np.ndarray:
    """
    Build covariance matrices from epochs for Riemannian analysis.
    
    Args:
        X_epochs: Array of epochs (object array with 2D arrays)
        method: Covariance estimation method
    
    Returns:
        Covariance matrices (n_trials, n_channels, n_channels)
    """
    covs = []
    for epoch in X_epochs:
        if epoch.ndim == 2:
            cov = estimate_covariance(epoch, method)
            covs.append(cov)
        else:
            raise ValueError(f"Expected 2D epoch, got {epoch.ndim}D")
    
    return np.array(covs)


def run_riemann_loso(
    data_root: str,
    runs: List[int],
    channels: List[int],
    fs: int,
    fixed_len: float,
    cov_estimator: str = 'oas',
    **kwargs
):
    """
    Run Leave-One-Subject-Out (LOSO) evaluation with Riemannian methods.
    """
    # Load all data
    X_epochs_all, y_all, run_ids_all = build_epochs(
        data_root=data_root,
        runs=runs,
        channels=channels,
        fs=fs,
        use_cue_window=False,
        fixed_len=fixed_len,
        slack_pre=0.25,
        slack_post=0.75,
        notch_50=True,
        notch_60=True,
        bp_low=8.0,
        bp_high=30.0,
        bp_order=4,
        car=False,
        winsor=None,
    )
    
    # print(f"[Riemann] Loaded {len(X_epochs_all)} epochs from runs {runs}")
    
    unique_runs = np.unique(run_ids_all)
    fold_metrics = []
    
    # Define Riemannian classifiers to test
    classifiers = {
        'MDM': MinimumDistanceClassifier(),
        'TangentSpace_LDA': 'tangent_lda',
        'TangentSpace_SVM': 'tangent_svm'
    }
    
    for test_run in unique_runs:
        # print(f"\n[LOSO] Testing on run {test_run}")
        
        tr_mask = run_ids_all != test_run
        te_mask = run_ids_all == test_run
        
        if te_mask.sum() == 0 or tr_mask.sum() == 0:
            continue
            
        # Build covariance matrices
        X_train_cov = build_riemann_features(X_epochs_all[tr_mask], cov_estimator)
        X_test_cov = build_riemann_features(X_epochs_all[te_mask], cov_estimator)
        y_train, y_test = y_all[tr_mask], y_all[te_mask]
        
        # print(f"  Train: {X_train_cov.shape[0]} covariance matrices {X_train_cov.shape}")
        # print(f"  Test:  {X_test_cov.shape[0]} covariance matrices {X_test_cov.shape}")
        
        best_f1 = -1.0
        best_method = None
        best_metrics = None
        
        for name, clf in classifiers.items():
            try:
                if name == 'MDM':
                    # Direct Riemannian classification
                    clf.fit(X_train_cov, y_train)
                    y_pred = clf.predict(X_test_cov)
                    
                elif name.startswith('TangentSpace'):
                    # Map to tangent space and use conventional classifier
                    ref_mean = riemann_mean(X_train_cov)
                    X_train_tangent = tangent_space_mapping(X_train_cov, ref_mean)
                    X_test_tangent = tangent_space_mapping(X_test_cov, ref_mean)
                    
                    if 'LDA' in name:
                        clf_inner = LinearDiscriminantAnalysis()
                    else:  # SVM
                        clf_inner = SVC(kernel='linear', C=1.0)
                    
                    clf_inner.fit(X_train_tangent, y_train)
                    y_pred = clf_inner.predict(X_test_tangent)
                
                f1 = f1_score(y_test, y_pred)
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred)
                rec = recall_score(y_test, y_pred)
                
                # print(f"    {name:20s}: acc={acc:.3f} f1={f1:.3f}")
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_method = name
                    best_metrics = {
                        'method': name,
                        'accuracy': acc,
                        'precision': prec,
                        'recall': rec,
                        'f1': f1
                    }
                    
            except Exception as e:
                # print(f"    {name:20s}: FAILED ({e})")
                continue
        
        if best_metrics:
            fold_metrics.append({
                'run': int(test_run),
                'method': best_method,
                'accuracy': float(best_metrics['accuracy']),
                'precision': float(best_metrics['precision']),
                'recall': float(best_metrics['recall']),
                'f1': float(best_metrics['f1'])
            })
    
    # Calculate mean metrics
    if fold_metrics:
        mean_metrics = {
            'accuracy': float(np.mean([fm['accuracy'] for fm in fold_metrics])),
            'precision': float(np.mean([fm['precision'] for fm in fold_metrics])),
            'recall': float(np.mean([fm['recall'] for fm in fold_metrics])),
            'f1': float(np.mean([fm['f1'] for fm in fold_metrics]))
        }
        
        # print(f"\n[Riemann LOSO Summary]")
        for fm in fold_metrics:
            # print(f"  run {fm['run']}: {fm['method']:20s} f1={fm['f1']:.3f}")
        # print(f"\nMean: {mean_metrics}")
        
        return {
            'folds': fold_metrics,
            'mean': mean_metrics,
            'config': {
                'fixed_len': fixed_len,
                'cov_estimator': cov_estimator,
                'channels': channels
            }
        }
    else:
        # print("[ERROR] No successful fold evaluations")
        return None


def main():
    ap = argparse.ArgumentParser(description="Riemannian Geometry MI-BCI Training")
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--runs", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--channels", nargs="+", type=int, default=[0,1,2,3,4,5,6])
    ap.add_argument("--fixed-len", type=float, default=2.5)
    ap.add_argument("--cov-estimator", type=str, default='ledoit_wolf', 
                    choices=['scm', 'ledoit_wolf', 'oas'],
                    help="Covariance estimator: scm=sample covariance, ledoit_wolf=shrinkage")
    args = ap.parse_args()
    
    result = run_riemann_loso(
        data_root=args.data_root,
        runs=args.runs,
        channels=args.channels,
        fs=125,
        fixed_len=args.fixed_len,
        cov_estimator=args.cov_estimator
    )
    
    if result:
        # Save results
        cache_dir = f"models/mi_v3/cache/riemann_fix{args.fixed_len}_{args.cov_estimator}"
        os.makedirs(cache_dir, exist_ok=True)
        joblib.dump(result, os.path.join(cache_dir, "riemann_loso_results.joblib"))
        # print(f"\nResults saved to {cache_dir}")


if __name__ == '__main__':
    main()
