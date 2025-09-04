import argparse
import json
import os
from typing import List
import gc
import sys

# Add the current directory to the path so we can import from the same folder
current_dir = os.path.dirname(__file__)
sys.path.append(current_dir)

import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from .data_loader import load_mat_subjects, split_trials
from .preprocessing import basic_clean
from .features import epoch_to_feature
from .models import make_baseline_logreg, make_lda, make_svm, make_random_forest, make_hist_gradient_boosting, make_svm_balanced


def extract_features_simple(X_list, fs_list):
    """Simple feature extraction without the complex pipeline"""
    features = []
    for trial, fs in zip(X_list, fs_list):
        # Apply preprocessing and feature extraction
        trial_clean = basic_clean(trial, fs)
        feat = epoch_to_feature(trial_clean, fs)
        features.append(feat)
    return np.vstack(features)


def simple_cross_validate(X_list, y_list, groups_list, fs_list, model_type='lda', loso=False, n_splits=5):
    """Simplified cross-validation without pipeline complexity

    Parameters
    - loso: if True use LeaveOneGroupOut, else use GroupKFold(n_splits=n_splits)
    """
    
    if loso:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)
    
    y_true_all, y_pred_all = [], []
    per_fold = []
    
    fold_num = 0
    for train_idx, test_idx in splitter.split(X_list, y_list, groups_list):
        fold_num += 1
        # print(f"Processing fold {fold_num}/{len(set(groups_list))}")
        
        # Split data
        X_train = [X_list[i] for i in train_idx]
        y_train = [y_list[i] for i in train_idx]
        fs_train = [fs_list[i] for i in train_idx]
        
        X_test = [X_list[i] for i in test_idx]
        y_test = [y_list[i] for i in test_idx]
        fs_test = [fs_list[i] for i in test_idx]
        
        # Extract features
        # print("  Extracting training features...")
        X_train_feats = extract_features_simple(X_train, fs_train)
        # print("  Extracting test features...")
        X_test_feats = extract_features_simple(X_test, fs_test)
        
        # Create and train model
        if model_type == 'lda':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', LinearDiscriminantAnalysis())
            ])
        elif model_type == 'logreg':
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(max_iter=1000))
            ])
        elif model_type == 'svm_balanced':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', SVC(C=1.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=0))
            ])
        elif model_type == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, class_weight='balanced', random_state=0))
            ])
        elif model_type == 'hgb':
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0))
            ])
        elif model_type == 'svm_calibrated':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.pipeline import Pipeline
            base_svm = SVC(C=1.0, kernel='rbf', class_weight='balanced', gamma='scale', random_state=0, probability=False)
            calibrated_svm = CalibratedClassifierCV(base_svm, method='isotonic', cv=3)
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', calibrated_svm)
            ])
        elif model_type == 'svm_pca':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            from sklearn.pipeline import Pipeline
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=0.90, random_state=0)),
                ('clf', SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, gamma='scale', random_state=0))
            ])
        elif model_type == 'svm_enhanced':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.pipeline import Pipeline
            base_svm = SVC(C=1.0, kernel='rbf', class_weight='balanced', gamma='scale', random_state=0, probability=False)
            calibrated_svm = CalibratedClassifierCV(base_svm, method='isotonic', cv=3)
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=0.85, random_state=0)),
                ('clf', calibrated_svm)
            ])
        elif model_type == 'svm_tuned':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import GridSearchCV
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.pipeline import Pipeline
            
            param_grid = {
                'C': [0.01, 0.1, 1.0, 10.0, 100.0],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            base_svm = SVC(class_weight='balanced', random_state=0, probability=False)
            grid_svm = GridSearchCV(base_svm, param_grid, cv=3, scoring='f1_macro', n_jobs=-1)
            calibrated_grid = CalibratedClassifierCV(grid_svm, method='isotonic', cv=3)
            
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', calibrated_grid)
            ])
        elif model_type == 'svm_ultimate':
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            from sklearn.model_selection import GridSearchCV
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.pipeline import Pipeline
            
            param_grid = {
                'C': [0.1, 1.0, 10.0, 100.0],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            base_svm = SVC(class_weight='balanced', random_state=0, probability=False)
            grid_svm = GridSearchCV(base_svm, param_grid, cv=3, scoring='f1_macro', n_jobs=-1)
            calibrated_grid = CalibratedClassifierCV(grid_svm, method='isotonic', cv=3)
            
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=0.85, random_state=0)),
                ('clf', calibrated_grid)
            ])
        else:  # svm default
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('clf', SVC(C=1.0, kernel='rbf', gamma='scale'))
            ])
        
        # print("  Training model...")
        model.fit(X_train_feats, y_train)
        
        # print("  Making predictions...")
        y_pred = model.predict(X_test_feats)
        
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        
        # Calculate fold metrics
        fold_metrics = {
            'acc': accuracy_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred, average='binary'),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'confusion': confusion_matrix(y_test, y_pred).tolist(),
        }
        per_fold.append(fold_metrics)
        # print(f"  Fold {fold_num} accuracy: {fold_metrics['acc']:.3f}")
        
        # Clean up memory
        del X_train_feats, X_test_feats, model
        gc.collect()
    
    # Calculate overall metrics
    overall = {
        'acc': accuracy_score(y_true_all, y_pred_all),
        'f1': f1_score(y_true_all, y_pred_all, average='binary'),
        'precision': precision_score(y_true_all, y_pred_all, zero_division=0),
        'recall': recall_score(y_true_all, y_pred_all, zero_division=0),
        'confusion': confusion_matrix(y_true_all, y_pred_all).tolist(),
    }
    
    return {
        'overall': overall,
        'per_fold': per_fold,
        'n_samples': len(y_true_all),
    }


def main():
    parser = argparse.ArgumentParser(description='mi-v2 training/eval (simplified)')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory with .mat files')
    parser.add_argument('--model', type=str, default='lda', 
                       choices=['lda', 'logreg', 'svm', 'svm_balanced', 'rf', 'hgb',
                               'svm_calibrated', 'svm_pca', 'svm_enhanced', 'svm_tuned', 'svm_ultimate'])
    parser.add_argument('--max-subjects', type=int, default=0, help='Limit number of subjects (0 for all)')
    parser.add_argument('--out', type=str, default='mi_v2_results_simple.json')
    parser.add_argument('--loso', action='store_true', help='Use Leave-One-Subject-Out CV instead of GroupKFold')
    parser.add_argument('--folds', type=int, default=5, help='Number of folds for GroupKFold when not using LOSO')
    args = parser.parse_args()

    # print(f"Loading subjects from {args.data_dir}...")
    subjects = load_mat_subjects(args.data_dir)
    
    # Limit to max_subjects for testing
    if args.max_subjects > 0:
        subject_keys = list(subjects.keys())[:args.max_subjects]
        subjects = {k: subjects[k] for k in subject_keys}
        # print(f"Limited to {len(subjects)} subjects for testing")
    
    # print("Splitting trials...")
    X, y, groups, fs_list = split_trials(subjects)
    
    # print(f"Total trials: {len(X)}, unique subjects: {len(set(groups))}")
    
    # print(f"Starting cross-validation with {args.model}... (loso={args.loso}, folds={args.folds})")
    results = simple_cross_validate(X, y, groups, fs_list, args.model, loso=args.loso, n_splits=args.folds)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    # print(f"Saved metrics to {args.out}")
    
    # Print summary
    overall = results['overall']
    # print(f"\nResults Summary:")
    # print(f"Overall Accuracy: {overall['acc']:.3f}")
    # print(f"Overall F1-Score: {overall['f1']:.3f}")
    # print(f"Overall Precision: {overall['precision']:.3f}")
    # print(f"Overall Recall: {overall['recall']:.3f}")


if __name__ == '__main__':
    main()
