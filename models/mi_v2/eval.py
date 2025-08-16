from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix


def cross_validate_model(model, X: List[np.ndarray], y: List[int], groups: List[str],
                         scoring: str = 'accuracy', n_splits: int = 5, loso: bool = False) -> Dict:
    if loso:
        splitter = LeaveOneGroupOut()
    else:
        splitter = GroupKFold(n_splits=n_splits)

    y_true_all, y_pred_all = [], []
    per_fold = []
    for train_idx, test_idx in splitter.split(X, y, groups):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]

        # For feature extractor that may need fs per trial, carry parallel list
        fs_train = None
        fs_test = None
        if hasattr(model.named_steps.get('fe', None), 'fs_list'):
            fe = model.named_steps['fe']
            fs_train = [fe.fs_list[i] for i in train_idx]
            fs_test = [fe.fs_list[i] for i in test_idx]
            fe.fs_list = fs_train

        model.fit(X_train, y_train)

        # restore test fs_list for transform
        if hasattr(model.named_steps.get('fe', None), 'fs_list'):
            model.named_steps['fe'].fs_list = fs_test

        y_pred = model.predict(X_test)
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)

        fold_metrics = {
            'acc': accuracy_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred, average='binary'),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'confusion': confusion_matrix(y_test, y_pred).tolist(),
        }
        per_fold.append(fold_metrics)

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
