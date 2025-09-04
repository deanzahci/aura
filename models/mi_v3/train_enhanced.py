"""
Enhanced training script with advanced features and models.
"""
import os
import argparse
import joblib
import numpy as np
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFECV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline

from .config import V3Config
from .dataset import build_epochs
from .features import extract_features_per_channel, feature_names
from .models import get_classifiers, get_param_grids
from .enhanced_models import get_enhanced_classifiers, get_enhanced_param_grids, create_enhanced_ensemble, create_stacked_ensemble
from .advanced_features import extract_advanced_features
from .fbcsp import FilterBankCSP, extract_fbcsp_features
from .csp import compute_csp_filters, csp_transform


class EnhancedMITrainer:
    """Enhanced MI trainer with advanced features and models."""
    
    def __init__(self, config):
        self.config = config
        self.cache_dir = config.cache_dir
        self.use_advanced_features = True
        self.use_fbcsp = True
        self.use_enhanced_models = True
        
    def extract_all_features(self, X_epochs, fs, include_advanced=True, include_fbcsp=True):
        """Extract comprehensive feature set."""
        features_list = []
        feature_names_list = []
        
        # Basic features
        basic_features = []
        for epoch in X_epochs:
            basic_feat = extract_features_per_channel(epoch, fs)
            basic_features.append(basic_feat)
        basic_features = np.vstack(basic_features)
        features_list.append(basic_features)
        basic_names = feature_names(basic_features.shape[1] // len(self.config.channels))
        feature_names_list.extend(basic_names)
        
        # Advanced features
        if include_advanced:
            try:
                advanced_features = []
                for epoch in X_epochs:
                    adv_feat = extract_advanced_features(epoch, fs)
                    advanced_features.append(adv_feat)
                advanced_features = np.vstack(advanced_features)
                features_list.append(advanced_features)
                
                # Generate names for advanced features
                n_connectivity = len(self.config.channels) * (len(self.config.channels) - 1) // 2 * 3
                n_wavelet = len(self.config.channels) * 6  # 5 levels + 1 approx
                n_riemannian = len(self.config.channels) * (len(self.config.channels) + 1) // 2
                n_nonlinear = len(self.config.channels) * 2  # HFD + SampEn
                
                adv_names = []
                adv_names.extend([f"conn_{i}" for i in range(n_connectivity)])
                adv_names.extend([f"wav_{i}" for i in range(n_wavelet)])
                adv_names.extend([f"riem_{i}" for i in range(n_riemannian)])
                adv_names.extend([f"nonlin_{i}" for i in range(n_nonlinear)])
                feature_names_list.extend(adv_names)
                
            except Exception as e:
                # print(f"Warning: Advanced features failed: {e}")
                include_advanced = False
        
        # Combine all features
        if len(features_list) > 1:
            combined_features = np.hstack(features_list)
        else:
            combined_features = features_list[0]
            
        return combined_features, feature_names_list
    
    def train_with_loso(self, X_epochs, y, run_ids, use_fbcsp=False):
        """Train with Leave-One-Subject-Out cross-validation."""
        unique_runs = np.unique(run_ids)
        fold_results = []
        
        for test_run in unique_runs:
            # print(f"\nLOSO Fold: Test run {test_run}")
            
            # Split data
            train_mask = run_ids != test_run
            test_mask = run_ids == test_run
            
            X_train_epochs = X_epochs[train_mask]
            y_train = y[train_mask]
            X_test_epochs = X_epochs[test_mask]
            y_test = y[test_mask]
            
            # Extract features
            if use_fbcsp:
                # Use FBCSP features
                train_features, test_features = extract_fbcsp_features(
                    X_train_epochs, y_train, test_epochs=X_test_epochs, n_components=3
                )
                feature_names_list = [f"fbcsp_{i}" for i in range(train_features.shape[1])]
            else:
                # Extract comprehensive features
                train_features, feature_names_list = self.extract_all_features(
                    X_train_epochs, self.config.fs
                )
                test_features, _ = self.extract_all_features(
                    X_test_epochs, self.config.fs
                )
            
            # Feature selection
            if train_features.shape[1] > 50:  # Only if we have many features
                selector = SelectKBest(mutual_info_classif, k=min(50, train_features.shape[1]//2))
                train_features = selector.fit_transform(train_features, y_train)
                test_features = selector.transform(test_features)
            
            # Scaling
            scaler = RobustScaler()
            train_features = scaler.fit_transform(train_features)
            test_features = scaler.transform(test_features)
            
            # Model selection and training
            if self.use_enhanced_models:
                classifiers = get_enhanced_classifiers()
                param_grids = get_enhanced_param_grids()
            else:
                classifiers = get_classifiers()
                param_grids = get_param_grids()
            
            best_model = None
            best_score = 0
            
            # Try multiple models
            for name, clf in classifiers.items():
                try:
                    if name in param_grids:
                        # Grid search with cross-validation
                        grid = GridSearchCV(
                            clf, param_grids[name], 
                            cv=3, scoring='f1', n_jobs=-1
                        )
                        grid.fit(train_features, y_train)
                        model = grid.best_estimator_
                    else:
                        model = clf
                        model.fit(train_features, y_train)
                    
                    # Evaluate on validation set (part of training)
                    X_val, X_tr, y_val, y_tr = train_test_split(
                        train_features, y_train, test_size=0.2, random_state=42, stratify=y_train
                    )
                    model.fit(X_tr, y_tr)
                    val_score = f1_score(y_val, model.predict(X_val))
                    
                    if val_score > best_score:
                        best_score = val_score
                        best_model = model
                        
                except Exception as e:
                    # print(f"Model {name} failed: {e}")
                    continue
            
            # Final training on all training data
            if best_model is not None:
                best_model.fit(train_features, y_train)
                
                # Evaluate on test set
                y_pred = best_model.predict(test_features)
                
                fold_metrics = {
                    'run': test_run,
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred, zero_division=0),
                    'recall': recall_score(y_test, y_pred, zero_division=0),
                    'f1': f1_score(y_test, y_pred, zero_division=0)
                }
                
                fold_results.append(fold_metrics)
                
                # print(f"Test run {test_run}: F1={fold_metrics['f1']:.3f}, "
                      f"Acc={fold_metrics['accuracy']:.3f}")
        
        # Compute mean metrics
        if fold_results:
            mean_metrics = {}
            for metric in ['accuracy', 'precision', 'recall', 'f1']:
                values = [fold[metric] for fold in fold_results]
                mean_metrics[metric] = np.mean(values)
            
            # print(f"\nLOSO Results:")
            # print(f"Mean F1: {mean_metrics['f1']:.3f}")
            # print(f"Mean Accuracy: {mean_metrics['accuracy']:.3f}")
            
            return fold_results, mean_metrics
        else:
            return [], {}
    
    def train_enhanced_pipeline(self, X_epochs, y, run_ids=None):
        """Train with enhanced pipeline including all improvements."""
        # print("Training Enhanced MI Pipeline...")
        
        # Method 1: Standard train/test split with comprehensive features
        # print("\n=== Method 1: Comprehensive Features ===")
        features, feature_names_list = self.extract_all_features(X_epochs, self.config.fs)
        
        X_train, X_test, y_train, y_test = train_test_split(
            features, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Feature selection
        selector = SelectKBest(mutual_info_classif, k=min(100, features.shape[1]//2))
        X_train_sel = selector.fit_transform(X_train, y_train)
        X_test_sel = selector.transform(X_test)
        
        # Scaling
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_sel)
        X_test_scaled = scaler.transform(X_test_sel)
        
        # Enhanced ensemble
        ensemble = create_enhanced_ensemble()
        ensemble.fit(X_train_scaled, y_train)
        
        y_pred = ensemble.predict(X_test_scaled)
        method1_f1 = f1_score(y_test, y_pred)
        # print(f"Method 1 F1: {method1_f1:.3f}")
        
        # Method 2: FBCSP features
        # print("\n=== Method 2: FBCSP Features ===")
        fbcsp_features, _ = extract_fbcsp_features(X_epochs, y, n_components=4)
        
        X_train_fb, X_test_fb, y_train_fb, y_test_fb = train_test_split(
            fbcsp_features, y, test_size=0.3, random_state=42, stratify=y
        )
        
        scaler_fb = RobustScaler()
        X_train_fb_scaled = scaler_fb.fit_transform(X_train_fb)
        X_test_fb_scaled = scaler_fb.transform(X_test_fb)
        
        ensemble_fb = create_stacked_ensemble()
        ensemble_fb.fit(X_train_fb_scaled, y_train_fb)
        
        y_pred_fb = ensemble_fb.predict(X_test_fb_scaled)
        method2_f1 = f1_score(y_test_fb, y_pred_fb)
        # print(f"Method 2 F1: {method2_f1:.3f}")
        
        # Method 3: LOSO with best approach
        if run_ids is not None:
            # print("\n=== Method 3: LOSO Validation ===")
            loso_results, loso_mean = self.train_with_loso(
                X_epochs, y, run_ids, use_fbcsp=(method2_f1 > method1_f1)
            )
            
            # print(f"LOSO Mean F1: {loso_mean.get('f1', 0):.3f}")
            
            return {
                'method1_f1': method1_f1,
                'method2_f1': method2_f1,
                'loso_mean_f1': loso_mean.get('f1', 0),
                'loso_results': loso_results,
                'best_model': ensemble if method1_f1 > method2_f1 else ensemble_fb,
                'best_scaler': scaler if method1_f1 > method2_f1 else scaler_fb,
                'best_selector': selector if method1_f1 > method2_f1 else None
            }
        else:
            return {
                'method1_f1': method1_f1,
                'method2_f1': method2_f1,
                'best_model': ensemble if method1_f1 > method2_f1 else ensemble_fb,
                'best_scaler': scaler if method1_f1 > method2_f1 else scaler_fb,
                'best_selector': selector if method1_f1 > method2_f1 else None
            }


def main():
    """Enhanced main function."""
    default_config = V3Config()
    
    ap = argparse.ArgumentParser(description="Enhanced MI Classification Training")
    ap.add_argument("--data-root", default=default_config.data_root, type=str)
    ap.add_argument("--runs", nargs="+", type=int, default=default_config.runs)
    ap.add_argument("--channels", nargs="+", type=int, default=default_config.channels)
    ap.add_argument("--enhanced", action="store_true", help="Use enhanced pipeline")
    ap.add_argument("--fbcsp-only", action="store_true", help="Use only FBCSP features")
    ap.add_argument("--loso", action="store_true", help="Use LOSO validation")
    ap.add_argument("--cache-dir", default=default_config.cache_dir, type=str)
    
    args = ap.parse_args()
    
    # Update config
    config = V3Config()
    config.data_root = args.data_root
    config.runs = args.runs
    config.channels = args.channels
    config.cache_dir = args.cache_dir
    
    # Build epochs
    # print("Building epochs...")
    X_epochs, y, run_ids = build_epochs(
        config.data_root, config.runs, config.channels,
        config.fs, config.use_cue_window, fixed_len=2.5,
        slack_pre=config.slack_pre, slack_post=config.slack_post,
        notch_50=config.notch_50, notch_60=config.notch_60,
        bp_low=config.bp_low, bp_high=config.bp_high, bp_order=config.bp_order
    )
    
    # print(f"Built {len(X_epochs)} epochs from runs {config.runs}")
    
    # Initialize trainer
    trainer = EnhancedMITrainer(config)
    
    if args.enhanced:
        # Use enhanced pipeline
        results = trainer.train_enhanced_pipeline(X_epochs, y, run_ids)
        
        # Save results
        os.makedirs(config.cache_dir, exist_ok=True)
        joblib.dump(results, os.path.join(config.cache_dir, "enhanced_results.joblib"))
        
        # print(f"\nFinal Results:")
        # print(f"Comprehensive Features F1: {results['method1_f1']:.3f}")
        # print(f"FBCSP Features F1: {results['method2_f1']:.3f}")
        if 'loso_mean_f1' in results:
            # print(f"LOSO Mean F1: {results['loso_mean_f1']:.3f}")
            
    elif args.fbcsp_only:
        # FBCSP only
        fbcsp_features, _ = extract_fbcsp_features(X_epochs, y, n_components=4)
        X_train, X_test, y_train, y_test = train_test_split(
            fbcsp_features, y, test_size=0.3, random_state=42, stratify=y
        )
        
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        ensemble = create_enhanced_ensemble()
        ensemble.fit(X_train_scaled, y_train)
        
        y_pred = ensemble.predict(X_test_scaled)
        f1 = f1_score(y_test, y_pred)
        # print(f"FBCSP F1: {f1:.3f}")
        
    elif args.loso:
        # LOSO only
        loso_results, loso_mean = trainer.train_with_loso(X_epochs, y, run_ids)
        # print(f"LOSO Mean F1: {loso_mean.get('f1', 0):.3f}")
        
    else:
        # Standard pipeline
        # print("Use --enhanced, --fbcsp-only, or --loso for specific training modes")


if __name__ == "__main__":
    main()
