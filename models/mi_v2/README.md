# mi-v2 (Motor Imagery, leakage-safe baseline)

mi-v2 is a simple, reproducible MI pipeline meant as a clean baseline:

- Proper subject-grouped CV (GroupKFold/LOSO)
- No information leakage (feature extraction inside the Pipeline, fit only on train)
- Lightweight, CPU-friendly features (alpha/beta bandpower) and classic models (LDA/SVM/LogReg)

## Expected data

- Directory with one .mat file per subject. Each file should contain a MATLAB struct `eeg` with fields:
  - `srate` (scalar): sampling rate in Hz
  - `imagery_left` (cell array): trials, each shaped (samples x channels) or (channels x samples)
  - `imagery_right` (cell array): same as above

This matches common public MI datasets (e.g., GigaDB 52-subject) after a light conversion.

## Quick start

- Install deps listed in `requirements.txt`.
- Run training/eval:

```bash
python -m models.mi_v2.train --data-dir /path/to/mat --model lda --loso --out results.json
```

Options:

- `--model {lda,logreg,svm,svm_balanced,rf,hgb}`
- `--loso` use Leave-One-Subject-Out (recommended)
- `--folds K` for GroupKFold when not using LOSO

## Notes

- Preprocessing: 50/60 Hz notch + 8–30 Hz bandpass, applied inside CV.
- To add CSP+LDA or pyriemann, wire them in `models.py` and call from `train.py` (CSP requires mne).

## Reproducibility

- Grouping by subject prevents train/test leakage across subjects.

### Export a deployable model

Train on all available subjects and save a single pipeline for app use:

- Export: run `python -m models.mi_v2.export_model --data-dir ../../data/mi/gigadb/data --model svm --out artifacts/mi_v2_svm.joblib --meta artifacts/mi_v2_meta.json`
- Models: `svm`, `lda`, `logreg`, `svm_balanced`, `rf` (RandomForest), `hgb` (HistGradientBoosting)
- Quick build on a subset: add `--max-subjects 5`

The exported file is a sklearn Pipeline (StandardScaler + classifier) expecting bandpower features computed after notch (50/60 Hz) and 8–30 Hz bandpass.

### Inference in your app

Minimal usage example:

```python
from models.mi_v2.inference import MIClassifier
import numpy as np

clf = MIClassifier('artifacts/mi_v2_svm.joblib')
# Provide a single trial as (samples x channels), fs in Hz
trial = np.random.randn(3584, 68)
label, conf = clf.predict(trial, fs=512)
# print(label, conf)
```

This performs the same preprocessing and feature extraction as training and returns a class label and confidence.

- All transforms live in the scikit-learn Pipeline and are fit only on the training folds.
