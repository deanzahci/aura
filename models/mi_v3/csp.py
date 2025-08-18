import numpy as np
from typing import Tuple


def _cov(epoch: np.ndarray) -> np.ndarray:
    """Return normalized covariance matrix of shape (C, C).
    epoch: (T, C)
    """
    # zero-mean per channel
    X = epoch - epoch.mean(axis=0, keepdims=True)
    C = X.T @ X / max(X.shape[0] - 1, 1)
    C = C / (np.trace(C) + 1e-12)
    return C


def _average_covariances(epochs: np.ndarray) -> np.ndarray:
    covs = [_cov(ep) for ep in epochs]
    return np.mean(covs, axis=0)


def compute_csp_filters(X_epochs: np.ndarray, y: np.ndarray, n_components: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute CSP spatial filters.
    X_epochs: array of object, each (T, C)
    y: binary labels (0/1)
    n_components: number of spatial components to select (even preferred)

    Returns (W, eigvals) where W has shape (C, n_components)
    """
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("CSP requires exactly 2 classes")

    C1 = _average_covariances([X_epochs[i] for i in range(len(y)) if y[i] == classes[0]])
    C2 = _average_covariances([X_epochs[i] for i in range(len(y)) if y[i] == classes[1]])
    # composite covariance
    Cc = C1 + C2
    # Generalized eigenvalue problem: C1 w = lambda Cc w
    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(Cc) @ C1)
    # Sort eigenvectors by eigenvalues descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.real(eigvals[idx])
    eigvecs = np.real(eigvecs[:, idx])
    # pick top/bottom pairs
    m = n_components // 2
    if m == 0:
        m = 1
    select_idx = list(range(m)) + list(range(-m, 0))
    W = eigvecs[:, select_idx]
    return W, eigvals[select_idx]


def csp_transform(epoch: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Project epoch (T, C) with W (C, k) and return log-variance features (k,).
    """
    Z = epoch @ W
    var = Z.var(axis=0)
    var = var / (var.sum() + 1e-12)
    return np.log(var + 1e-12)
