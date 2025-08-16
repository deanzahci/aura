import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Optional CSP via mne
try:
    from mne.decoding import CSP
except Exception:  # pragma: no cover
    CSP = None


class FeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, feature_func, fs_list):
        self.feature_func = feature_func
        self.fs_list = fs_list

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X is a list of trials (samples x channels)
        feats = [self.feature_func(tr, fs) for tr, fs in zip(X, self.fs_list)]
        return np.vstack(feats)


def make_baseline_logreg(feature_extractor) -> Pipeline:
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000))
    ])


def make_lda(feature_extractor) -> Pipeline:
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', LinearDiscriminantAnalysis())
    ])


def make_svm(feature_extractor, C=1.0, kernel='rbf') -> Pipeline:
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', SVC(C=C, kernel=kernel))
    ])


def make_svm_balanced(feature_extractor, C=1.0, kernel='rbf') -> Pipeline:
    """SVM with class weighting and probability output enabled."""
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', SVC(C=C, kernel=kernel, class_weight='balanced', probability=True, gamma='scale', random_state=0))
    ])


def make_random_forest(feature_extractor,
                       n_estimators: int = 200,
                       max_depth=None,
                       random_state: int = 0) -> Pipeline:
    """RandomForest baseline. Trees don't require scaling but we keep it for uniformity."""
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=n_estimators,
                                       max_depth=max_depth,
                                       n_jobs=-1,
                                       class_weight='balanced',
                                       random_state=random_state))
    ])


def make_hist_gradient_boosting(feature_extractor,
                                max_iter: int = 200,
                                learning_rate: float = 0.1,
                                max_leaf_nodes: int = 31,
                                random_state: int = 0) -> Pipeline:
    """Histogram-based Gradient Boosting (sklearn)."""
    return Pipeline([
        ('fe', feature_extractor),
        ('scaler', StandardScaler()),
        ('clf', HistGradientBoostingClassifier(max_iter=max_iter,
                                               learning_rate=learning_rate,
                                               max_leaf_nodes=max_leaf_nodes,
                                               random_state=random_state))
    ])


def make_csp_lda(n_components=4) -> Pipeline:
    if CSP is None:
        raise RuntimeError('mne is required for CSP')
    return Pipeline([
        ('csp', CSP(n_components=n_components, reg=None, log=True)),
        ('clf', LinearDiscriminantAnalysis())
    ])
