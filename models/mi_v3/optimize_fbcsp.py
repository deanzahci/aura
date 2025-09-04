"""
Systematic FBCSP optimization for maximum performance.
"""
import argparse
import numpy as np
import itertools
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from .dataset import build_epochs
from .features import extract_features_simple
from .models import MODELS

def load_all_data(data_root, runs, channels, use_cue=False):
    """Load data from all runs."""
    all_data = []
    for run in runs:
        # print(f"Loading run {run}...")
        epochs, labels = build_epochs(
            data_root=data_root,
            runs=[run],
            channels=channels,
            use_cue=use_cue,
            fixed_len=2.5  # Will be overridden in extract_features_simple
        )
        all_data.append((epochs, labels))
    return all_data

def run_loso(all_features, all_labels, model_name='LogReg'):
    """Run Leave-One-Subject-Out cross-validation."""
    n_runs = len(all_features)
    all_true = []
    all_pred = []
    
    for test_run in range(n_runs):
        # Split into train and test
        train_features = []
        train_labels = []
        for i in range(n_runs):
            if i != test_run:
                train_features.append(all_features[i])
                train_labels.extend(all_labels[i])
        
        # Combine training data
        X_train = np.vstack(train_features)
        y_train = np.array(train_labels)
        X_test = all_features[test_run]
        y_test = all_labels[test_run]
        
        # Train model
        model = MODELS[model_name]()
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        all_true.extend(y_test)
        all_pred.extend(y_pred)
    
    # Calculate metrics
    accuracy = accuracy_score(all_true, all_pred)
    precision = precision_score(all_true, all_pred, average='weighted', zero_division=0)
    recall = recall_score(all_true, all_pred, average='weighted', zero_division=0)
    f1 = f1_score(all_true, all_pred, average='weighted', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def optimize_fbcsp(data_root, runs, fixed_len=2.5, channels=None):
    """Systematically optimize FBCSP parameters."""
    if channels is None:
        channels = list(range(7))
    
    # Parameter grid
    csp_components = [4, 6, 8, 10, 12]
    top_k_values = [32, 64, 96, 128]
    freq_bands = [
        # Standard motor imagery bands
        [(8, 12), (16, 24)],  # Mu + Beta
        [(8, 12), (12, 16), (16, 24)],  # Mu + SMR + Beta
        [(8, 12), (12, 18), (18, 26)],  # Alternative bands
        [(8, 14), (14, 22), (22, 30)],  # Wider bands
        [(7, 13), (13, 20), (20, 30)],  # Extended range
    ]
    
    # print("Loading data...")
    all_data = load_all_data(data_root, runs, channels, use_cue=False)
    
    best_score = 0
    best_params = {}
    results = []
    
    total_combinations = len(csp_components) * len(top_k_values) * len(freq_bands)
    current = 0
    
    for csp_comp, top_k, bands in itertools.product(csp_components, top_k_values, freq_bands):
        current += 1
        # print(f"\n[{current}/{total_combinations}] Testing CSP={csp_comp}, top_k={top_k}, bands={bands}")
        
        try:
            # Extract features for all runs
            all_features = []
            all_labels = []
            
            for run_idx, (epochs, labels) in enumerate(all_data):
                # print(f"  Extracting features for run {runs[run_idx]}...")
                features = extract_features_simple(
                    epochs, fixed_len=fixed_len, use_csp=True,
                    csp_components=csp_comp, freq_bands=bands,
                    top_k=top_k, robust_scale=True
                )
                all_features.append(features)
                all_labels.append(labels)
            
            # Run LOSO evaluation
            results_dict = run_loso(all_features, all_labels, 'LogReg')
            f1_score = results_dict['f1']
            
            result = {
                'csp_components': csp_comp,
                'top_k': top_k,
                'freq_bands': bands,
                'f1': f1_score,
                'accuracy': results_dict['accuracy'],
                'precision': results_dict['precision'],
                'recall': results_dict['recall']
            }
            results.append(result)
            
            # print(f"  F1: {f1_score:.3f}, Acc: {results_dict['accuracy']:.3f}")
            
            if f1_score > best_score:
                best_score = f1_score
                best_params = {
                    'csp_components': csp_comp,
                    'top_k': top_k,
                    'freq_bands': bands
                }
                # print(f"  NEW BEST: F1={f1_score:.3f}")
                
        except Exception as e:
            # print(f"  Error: {e}")
            continue
    
    # Save results
    cache_dir = Path("models/mi_v3/cache")
    cache_dir.mkdir(exist_ok=True)
    
    results_file = cache_dir / "fbcsp_optimization_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }, f, indent=2)
    
    # print(f"\n{'='*60}")
    # print(f"FBCSP OPTIMIZATION COMPLETE")
    # print(f"{'='*60}")
    # print(f"Best F1 Score: {best_score:.3f}")
    # print(f"Best Parameters:")
    # print(f"  CSP Components: {best_params['csp_components']}")
    # print(f"  Top K Features: {best_params['top_k']}")
    # print(f"  Frequency Bands: {best_params['freq_bands']}")
    # print(f"Results saved to: {results_file}")
    
    # Show top 5 results
    # print(f"\nTop 5 Results:")
    sorted_results = sorted(results, key=lambda x: x['f1'], reverse=True)
    for i, result in enumerate(sorted_results[:5]):
        # print(f"{i+1}. F1={result['f1']:.3f} | CSP={result['csp_components']} | "
              f"top_k={result['top_k']} | bands={result['freq_bands']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Optimize FBCSP parameters')
    parser.add_argument('--data-root', type=str, required=True,
                        help='Root directory containing the data')
    parser.add_argument('--runs', type=int, nargs='+', default=[1, 2, 3],
                        help='Run numbers to include')
    parser.add_argument('--channels', type=int, nargs='+', default=list(range(7)),
                        help='Channel indices to use')
    parser.add_argument('--fixed-len', type=float, default=2.5,
                        help='Fixed length for epochs in seconds')
    
    args = parser.parse_args()
    optimize_fbcsp(args.data_root, args.runs, args.fixed_len, args.channels)
