"""
Advanced Riemannian geometry optimization with multiple covariance estimators 
and tangent space dimensionality reduction.
"""
import argparse
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.linalg import logm, sqrtm, inv

from .dataset import build_epochs

def estimate_covariance(X, method='scm', shrinkage=None):
    """Estimate covariance matrix with different methods."""
    n_trials, n_channels, n_samples = X.shape
    
    if method == 'scm':
        # Sample Covariance Matrix
        cov_matrices = np.zeros((n_trials, n_channels, n_channels))
        for i in range(n_trials):
            cov_matrices[i] = np.cov(X[i])
        return cov_matrices
    
    elif method == 'ledoit_wolf':
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf()
        cov_matrices = np.zeros((n_trials, n_channels, n_channels))
        for i in range(n_trials):
            cov_matrices[i] = lw.fit(X[i].T).covariance_
        return cov_matrices
    
    elif method == 'oas':
        from sklearn.covariance import OAS
        oas = OAS()
        cov_matrices = np.zeros((n_trials, n_channels, n_channels))
        for i in range(n_trials):
            cov_matrices[i] = oas.fit(X[i].T).covariance_
        return cov_matrices
    
    elif method == 'regularized':
        # Simple regularization: C + λI
        alpha = shrinkage or 0.1
        cov_matrices = np.zeros((n_trials, n_channels, n_channels))
        for i in range(n_trials):
            C = np.cov(X[i])
            cov_matrices[i] = C + alpha * np.eye(n_channels)
        return cov_matrices

def riemann_mean(cov_matrices, max_iter=50, tol=1e-6):
    """Compute Riemannian mean of covariance matrices."""
    n_matrices, n_channels, _ = cov_matrices.shape
    
    # Initialize with arithmetic mean
    mean_cov = np.mean(cov_matrices, axis=0)
    
    for _ in range(max_iter):
        # Update step
        log_sum = np.zeros((n_channels, n_channels))
        for i in range(n_matrices):
            # Compute log(mean^-1/2 * C_i * mean^-1/2)
            mean_sqrt_inv = inv(sqrtm(mean_cov))
            temp = mean_sqrt_inv @ cov_matrices[i] @ mean_sqrt_inv
            log_sum += logm(temp)
        
        # Update mean
        log_mean = log_sum / n_matrices
        mean_sqrt = sqrtm(mean_cov)
        new_mean = mean_sqrt @ sqrtm(np.eye(n_channels) + log_mean) @ mean_sqrt
        
        # Check convergence
        if np.linalg.norm(new_mean - mean_cov, 'fro') < tol:
            break
        mean_cov = new_mean
    
    return mean_cov

def riemann_distance(C1, C2):
    """Compute Riemannian distance between two covariance matrices."""
    try:
        # Eigenvalue-based distance
        eigs = np.linalg.eigvals(C1 @ inv(C2))
        eigs = np.real(eigs)  # Take real part to handle numerical errors
        eigs = np.maximum(eigs, 1e-12)  # Avoid log(0)
        return np.sqrt(np.sum(np.log(eigs)**2))
    except:
        # Fallback to Frobenius norm
        return np.linalg.norm(logm(C1) - logm(C2), 'fro')

def tangent_space_mapping(cov_matrices, reference_matrix):
    """Map covariance matrices to tangent space."""
    n_matrices, n_channels, _ = cov_matrices.shape
    
    # Compute reference matrix square root inverse
    ref_sqrt_inv = inv(sqrtm(reference_matrix))
    
    # Map to tangent space
    tangent_vectors = []
    for i in range(n_matrices):
        # Transform to tangent space
        temp = ref_sqrt_inv @ cov_matrices[i] @ ref_sqrt_inv
        log_temp = logm(temp)
        
        # Vectorize upper triangular part (symmetric matrix)
        triu_indices = np.triu_indices(n_channels)
        vector = log_temp[triu_indices]
        
        # Weight diagonal elements
        diag_indices = np.diag_indices(n_channels)
        diag_mask = (triu_indices[0] == triu_indices[1])
        vector[diag_mask] *= np.sqrt(2)  # Standard Riemannian normalization
        
        tangent_vectors.append(vector)
    
    return np.array(tangent_vectors)

class MinimumDistanceClassifier:
    """Minimum Distance to Mean classifier in Riemannian space."""
    
    def __init__(self):
        self.class_means_ = {}
        self.classes_ = None
    
    def fit(self, cov_matrices, y):
        self.classes_ = np.unique(y)
        
        for class_label in self.classes_:
            class_matrices = cov_matrices[y == class_label]
            self.class_means_[class_label] = riemann_mean(class_matrices)
        
        return self
    
    def predict(self, cov_matrices):
        predictions = []
        
        for cov_matrix in cov_matrices:
            distances = {}
            for class_label in self.classes_:
                distances[class_label] = riemann_distance(
                    cov_matrix, self.class_means_[class_label]
                )
            
            # Predict class with minimum distance
            predicted_class = min(distances, key=distances.get)
            predictions.append(predicted_class)
        
        return np.array(predictions)

def run_riemann_optimization(data_root, runs, fixed_len=2.5, channels=None):
    """Run comprehensive Riemannian optimization."""
    if channels is None:
        channels = list(range(7))
    
    # print("Loading data...")
    all_epochs = []
    all_labels = []
    
    for run in runs:
        # print(f"Loading run {run}...")
        epochs, labels, _ = build_epochs(
            data_root=data_root,
            runs=[run],
            channels=channels,
            fs=125,
            use_cue_window=False,
            fixed_len=fixed_len,
            slack_pre=0.5,
            slack_post=3.0,
            notch_50=True,
            notch_60=False,
            bp_low=1.0,
            bp_high=40.0,
            bp_order=5
        )
        all_epochs.append(epochs)
        all_labels.append(labels)
    
    # Test different configurations
    cov_methods = ['scm', 'ledoit_wolf', 'oas', 'regularized']
    shrinkage_values = [None, 0.01, 0.05, 0.1, 0.2]
    pca_components = [None, 10, 15, 20]
    
    results = []
    best_score = 0
    best_config = {}
    
    total_configs = len(cov_methods) * len(shrinkage_values) * len(pca_components) * 3  # 3 classifiers
    current = 0
    
    for cov_method in cov_methods:
        for shrinkage in shrinkage_values:
            if cov_method != 'regularized' and shrinkage is not None:
                continue  # Skip shrinkage for non-regularized methods
                
            for pca_comp in pca_components:
                # Test 3 classifiers: MDM, TangentSpace+LDA, TangentSpace+SVM
                classifiers = [
                    ('MDM', None),
                    ('TangentSpace_LDA', LinearDiscriminantAnalysis()),
                    ('TangentSpace_SVM', SVC(kernel='rbf', C=1.0, gamma='scale'))
                ]
                
                for clf_name, clf in classifiers:
                    current += 1
                    # print(f"\n[{current}/{total_configs}] Testing {cov_method} + {clf_name}")
                    if shrinkage:
                        # print(f"  Shrinkage: {shrinkage}")
                    if pca_comp:
                        # print(f"  PCA components: {pca_comp}")
                    
                    try:
                        # Run LOSO cross-validation
                        all_true = []
                        all_pred = []
                        
                        for test_run in range(len(runs)):
                            # Prepare training data
                            train_epochs = []
                            train_labels = []
                            for i in range(len(runs)):
                                if i != test_run:
                                    train_epochs.append(all_epochs[i])
                                    train_labels.extend(all_labels[i])
                            
                            X_train = np.vstack(train_epochs)
                            y_train = np.array(train_labels)
                            X_test = all_epochs[test_run]
                            y_test = np.array(all_labels[test_run])
                            
                            # Estimate covariance matrices
                            train_cov = estimate_covariance(X_train, cov_method, shrinkage)
                            test_cov = estimate_covariance(X_test, cov_method, shrinkage)
                            
                            if clf_name == 'MDM':
                                # Use MDM classifier
                                mdm = MinimumDistanceClassifier()
                                mdm.fit(train_cov, y_train)
                                y_pred = mdm.predict(test_cov)
                            else:
                                # Use tangent space mapping
                                reference = riemann_mean(train_cov)
                                train_features = tangent_space_mapping(train_cov, reference)
                                test_features = tangent_space_mapping(test_cov, reference)
                                
                                # Optional PCA
                                if pca_comp:
                                    pca = PCA(n_components=pca_comp)
                                    train_features = pca.fit_transform(train_features)
                                    test_features = pca.transform(test_features)
                                
                                # Standardize features
                                scaler = StandardScaler()
                                train_features = scaler.fit_transform(train_features)
                                test_features = scaler.transform(test_features)
                                
                                # Train classifier
                                clf.fit(train_features, y_train)
                                y_pred = clf.predict(test_features)
                            
                            all_true.extend(y_test)
                            all_pred.extend(y_pred)
                        
                        # Calculate metrics
                        accuracy = accuracy_score(all_true, all_pred)
                        precision = precision_score(all_true, all_pred, average='weighted', zero_division=0)
                        recall = recall_score(all_true, all_pred, average='weighted', zero_division=0)
                        f1 = f1_score(all_true, all_pred, average='weighted', zero_division=0)
                        
                        result = {
                            'cov_method': cov_method,
                            'shrinkage': shrinkage,
                            'pca_components': pca_comp,
                            'classifier': clf_name,
                            'accuracy': accuracy,
                            'precision': precision,
                            'recall': recall,
                            'f1': f1
                        }
                        results.append(result)
                        
                        # print(f"  F1: {f1:.3f}, Acc: {accuracy:.3f}")
                        
                        if f1 > best_score:
                            best_score = f1
                            best_config = result.copy()
                            # print(f"  NEW BEST: F1={f1:.3f}")
                        
                    except Exception as e:
                        # print(f"  Error: {e}")
                        continue
    
    # Save results
    cache_dir = Path("models/mi_v3/cache")
    cache_dir.mkdir(exist_ok=True)
    
    results_file = cache_dir / "riemann_optimization_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'best_config': best_config,
            'best_score': best_score,
            'all_results': results
        }, f, indent=2)
    
    # print(f"\n{'='*60}")
    # print(f"RIEMANNIAN OPTIMIZATION COMPLETE")
    # print(f"{'='*60}")
    # print(f"Best F1 Score: {best_score:.3f}")
    # print(f"Best Configuration:")
    for key, value in best_config.items():
        # print(f"  {key}: {value}")
    # print(f"Results saved to: {results_file}")
    
    # Show top 5 results
    # print(f"\nTop 5 Results:")
    sorted_results = sorted(results, key=lambda x: x['f1'], reverse=True)
    for i, result in enumerate(sorted_results[:5]):
        # print(f"{i+1}. F1={result['f1']:.3f} | {result['cov_method']} + {result['classifier']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Optimize Riemannian geometry parameters')
    parser.add_argument('--data-root', type=str, required=True,
                        help='Root directory containing the data')
    parser.add_argument('--runs', type=int, nargs='+', default=[1, 2, 3],
                        help='Run numbers to include')
    parser.add_argument('--channels', type=int, nargs='+', default=list(range(7)),
                        help='Channel indices to use')
    parser.add_argument('--fixed-len', type=float, default=2.5,
                        help='Fixed length for epochs in seconds')
    
    args = parser.parse_args()
    run_riemann_optimization(args.data_root, args.runs, args.fixed_len, args.channels)
