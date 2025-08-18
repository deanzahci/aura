"""
Enhanced models with modern architectures and ensemble methods.
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    GradientBoostingClassifier, VotingClassifier,
    ExtraTreesClassifier, HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
import lightgbm as lgb


def get_enhanced_classifiers():
    """Enhanced classifier set with modern algorithms."""
    return {
        # Linear methods
        "LDA": LDA(),
        "LDA_Shrink": LDA(solver="lsqr", shrinkage="auto"),
        "Ridge": RidgeClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
        "LogReg_Elastic": LogisticRegression(
            max_iter=5000, random_state=42, solver="saga", penalty="elasticnet"
        ),
        
        # Kernel methods
        "SVM_RBF": SVC(kernel="rbf", probability=True, random_state=42),
        "SVM_Linear": SVC(kernel="linear", probability=True, random_state=42),
        "GaussianProcess": GaussianProcessClassifier(random_state=42),
        
        # Tree-based methods
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, 
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric='logloss'
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            verbose=-1
        ),
        
        # Neural networks
        "MLP_Small": MLPClassifier(
            hidden_layer_sizes=(100,), max_iter=2000, random_state=42,
            early_stopping=True, validation_fraction=0.1
        ),
        "MLP_Deep": MLPClassifier(
            hidden_layer_sizes=(100, 50, 25), max_iter=2000, random_state=42,
            early_stopping=True, validation_fraction=0.1
        ),
        
        # Instance-based
        "KNN": KNeighborsClassifier(),
        
        # Probabilistic
        "GaussianNB": GaussianNB(),
        
        # Boosting
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }


def get_enhanced_param_grids():
    """Enhanced parameter grids for hyperparameter optimization."""
    return {
        "LDA_Shrink": {"shrinkage": [None, "auto", 0.1, 0.5, 0.9]},
        
        "Ridge": {"alpha": [0.1, 1.0, 10.0, 100.0], "class_weight": [None, "balanced"]},
        
        "LogisticRegression": {
            "C": [0.01, 0.1, 1, 10, 100], 
            "solver": ["liblinear", "lbfgs"],
            "class_weight": [None, "balanced"]
        },
        
        "LogReg_Elastic": {
            "C": [0.1, 0.5, 1, 2, 5], 
            "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            "class_weight": [None, "balanced"]
        },
        
        "SVM_RBF": {
            "C": [0.1, 1, 10, 100], 
            "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
            "class_weight": [None, "balanced"]
        },
        
        "SVM_Linear": {
            "C": [0.01, 0.1, 1, 10, 100],
            "class_weight": [None, "balanced"]
        },
        
        "RandomForest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"]
        },
        
        "ExtraTrees": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "class_weight": [None, "balanced"]
        },
        
        "HistGradientBoosting": {
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 6, 10],
            "min_samples_leaf": [10, 20, 50],
            "class_weight": [None, "balanced"]
        },
        
        "XGBoost": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 6, 9],
            "learning_rate": [0.01, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0]
        },
        
        "LightGBM": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 6, 9],
            "learning_rate": [0.01, 0.1, 0.2],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0]
        },
        
        "MLP_Small": {
            "hidden_layer_sizes": [(50,), (100,), (200,)],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate_init": [0.001, 0.01, 0.1]
        },
        
        "MLP_Deep": {
            "hidden_layer_sizes": [(50, 25), (100, 50), (100, 50, 25)],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate_init": [0.001, 0.01]
        },
        
        "KNN": {
            "n_neighbors": [3, 5, 7, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"]
        },
        
        "AdaBoost": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 1.0, 2.0]
        },
        
        "GradientBoosting": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 6, 9],
            "min_samples_split": [2, 5, 10]
        }
    }


def create_enhanced_ensemble():
    """Create a sophisticated ensemble of diverse models."""
    base_classifiers = [
        ("lda_shrink", LDA(solver="lsqr", shrinkage="auto")),
        ("svm_rbf", SVC(probability=True, C=1.0, gamma="scale", random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)),
        ("xgb", xgb.XGBClassifier(n_estimators=100, max_depth=6, random_state=42, eval_metric='logloss')),
        ("mlp", MLPClassifier(hidden_layer_sizes=(100,), max_iter=2000, random_state=42))
    ]
    
    # Soft voting for probability averaging
    ensemble = VotingClassifier(
        estimators=base_classifiers,
        voting='soft'
    )
    
    return ensemble


def create_stacked_ensemble():
    """Create a stacked ensemble with meta-learner."""
    from sklearn.ensemble import StackingClassifier
    
    base_classifiers = [
        ("lda", LDA(solver="lsqr", shrinkage="auto")),
        ("svm", SVC(probability=True, C=1.0, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("xgb", xgb.XGBClassifier(n_estimators=50, random_state=42, eval_metric='logloss')),
    ]
    
    # Use logistic regression as meta-learner
    meta_learner = LogisticRegression(random_state=42)
    
    stacked = StackingClassifier(
        estimators=base_classifiers,
        final_estimator=meta_learner,
        cv=3,  # 3-fold CV for meta-features
        stack_method='predict_proba'
    )
    
    return stacked
