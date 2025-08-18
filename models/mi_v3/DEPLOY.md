# Deploying the FBCSP demo model

This document explains how to load the cached FBCSP model artifacts and use the lightweight deployer `models.mi_v3.infer.FBcspDeployer` in an application.

Artifacts expected in a cache directory (e.g., `models/mi_v3/cache/demo_fbcsp`):
- `model.joblib` or `best_model.joblib` : trained sklearn estimator
- `scaler.joblib` : fitted StandardScaler/RobustScaler used at train time
- `features.joblib` : optional, precomputed full feature matrix (n_epochs x n_full_features)
- `selected_names.joblib` : list of feature names selected at train time
- `manifest.json` : recommended. Contains `selected_indices` and `feature_order` so deployers can reliably slice features.
- `csp_W.joblib` : optional. If training used CSP components and you want to compute CSP features at inference from raw epochs, include this.

Manifest fields (important):
- `n_channels`: integer, number of EEG channels used
- `csp_components`: integer, number of CSP components appended
- `feature_order`: list of strings, canonical order of full feature vector produced by `features.extract_features_per_channel` plus CSP names
- `selected_names`: list of strings, names selected by SelectKBest
- `selected_indices`: list of ints, explicit column indices to slice from the full feature vector
- `scaler_n_features_in`: expected number of features the scaler was trained on
- `sklearn_version`: the scikit-learn version used when the model/scaler were serialized

Usage notes
- Preferred runtime path: call `FBcspDeployer.predict_from_features(X_full)` where `X_full` is the full feature matrix. This avoids needing CSP weights on the runtime device.
- If you must pass raw epochs, ensure `csp_W.joblib` is present if `csp_components > 0`.
- The deployer will raise clear errors on mismatch (feature counts, missing manifest, missing CSP weights).

Example (python):

```python
from models.mi_v3.infer import FBcspDeployer
import joblib

cache = 'models/mi_v3/cache/demo_fbcsp'
deploy = FBcspDeployer(cache)
fullX = joblib.load(cache + '/features.joblib')
preds = deploy.predict_from_features(fullX[:10])
```

If scikit-learn version mismatches occur when unpickling, recreate the training environment with the recorded `sklearn_version` in the manifest for best compatibility.
