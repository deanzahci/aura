# mi_v3 — Subject-specific MI classification (OpenBCI, 7ch)

This module builds a subject-specific Motor Imagery (MI) classifier from your OpenBCI recordings, aligned by UNIX timestamps to the cue/exec windows you logged with the CLI script.

## Model summary (Selected model and representative score)

- **Selected model**: Filter-Bank CSP (FBCSP) + SelectKBest + LDA
- **Representative score**: Mean F1 ≈ 0.61 (LOSO evaluation, per-run F1 typically 0.52–0.67)
- **Rationale**: Most stable and practical performance in our experiments, easy to implement, and consistently outperformed other pipelines

For more details and comparisons, see the "Full model list, measured performance, and rationale" section below.

Key points
- Data source: `data/mi/koichi_v2/data/<run>/`
  - EEG: `eeg-<run>.csv` (OpenBCI raw, 16 EXG channels + extra columns)
  - Events: `record-<run>.csv` and `record-<run>.json` (contains per-trial timestamps)
- Alignment: UNIX timestamps from EEG are matched to `ts_exec_start_unix` and `ts_exec_end_unix` with configurable slack to account for delayed reaction/execution.
- Channels: configurable 7-channel subset from EXG 0..15 (default: [0..6]).
- Preprocessing: notch 50/60 Hz + bandpass 8–30 Hz (configurable).
- Features: mi_v1-style traditional features + STFT alpha/beta power, computed per channel and concatenated; SelectKBest chooses top-k.
- Models: Same family as mi_v1 (LDA, SVM, RF, KNN, LR, AdaBoost, GBoost, optional XGBoost) + hard/soft voting.
- Goal: F1 >= 0.70 on your subject data.

## Quick start

1) Adjust `config.py` as needed (channels, slack, filters).
2) Run training:

```bash
python -m models.mi_v3.train \
  --data-root data/mi/koichi_v2/data \
  --runs 1 2 3 \
  --channels 0 1 2 3 4 5 6 \
  --use-cue false \
  --slack-pre 0.25 --slack-post 0.75 \
  --top-k 24 --test-size 0.3
```

Notes
- You can pass `--debug-max-trials 40` for a quick smoke test.
- Artifacts are cached under `models/mi_v3/cache/` (features, model, scaler, selected feature names).

## Files
- `config.py`: Defaults for channels, filter bands, slack, and training.
- `io_openbci.py`: Robust parser for OpenBCI `eeg-*.csv` (line-wise, whitespace/commas supported).
- `preprocessing.py`: Notch 50/60 + bandpass utilities.
- `features.py`: Per-channel feature extraction (mi_v1 parity + TF alpha/beta).
- `dataset.py`: Build trial epochs from UNIX-timestamp alignment with slack and filtering.
- `models.py`: Classifier registry and grids.
- `train.py`: End-to-end training, selection, evaluation, and caching.

## Tips for performance
- Ensure channel selection places electrodes near sensorimotor cortex (e.g., C3/C4/Cz region equivalents).
- Try `--use-cue true` and a small positive `--slack-pre` to capture early MI onset.
- Tuning `--top-k` in [12, 64] can help; more features + SelectKBest may improve F1.

## Other pipelines we tried (summary)

During development we benchmarked several alternative pipelines beyond the FBCSP+SelectKBest+LDA baseline. Below is a concise summary of what was tried, observed strengths/weaknesses, and when to prefer each approach for an application integration.

- Riemannian geometry pipelines (MDM, TangentSpace + SVM/LDA)
  - What: Estimate epoch covariance (SCM / Ledoit-Wolf / OAS), compute Riemannian mean or map to tangent space, then classify with MDM or conventional classifiers on tangent-space features.
  - Result: Showed high per-run peaks (some runs reached F1 ≈ 0.67), but lower overall mean F1 across LOSO folds (~0.54). Sensitive to covariance estimator and small-sample noise.
  - When to use: Good if you can collect more calibration trials per session or apply strong covariance regularization (Ledoit-Wolf/OAS). Less robust for small-sample, high-variance runs.

- Filter-Bank CSP (FBCSP) + SelectKBest + LDA (current baseline)
  - What: Bandwise filtering into narrow filter-bank bands, compute CSP per-band, extract log-variance features, then SelectKBest + linear classifier.
  - Result: Best practical/robust pipeline in our quick sweeps. Mean F1 ≈ 0.61 (best sweep ≈ 0.614). Consistent and simple to integrate into apps.
  - When to use: Default demo model. Fast inference, simple artifact handling, and interpretable features.

- Plain CSP / CSP + ensemble
  - What: Single-band CSP with LDA or small ensembles (voting of LDA/SVM/Logistic).
  - Result: Comparable to FBCSP in some runs but generally slightly lower mean performance; ensembles occasionally improved robustness but increased inference complexity.
  - When to use: If computational budget allows and you want to hedge single-model variance with a voting ensemble.

- Feature-engineering heavy (Welch/STFT/Hjorth/statistics)
  - What: Rich per-channel features (bandpower, STFT power, Hjorth, entropy, RMS, median, etc.) with SelectKBest.
  - Result: Gave many candidate features and useful inputs for linear classifiers; selection stability matters. In practice we combined these with CSP-derived features for best effect.
  - When to use: Useful if you want fully channel-local explainability and to avoid CSP; pairs well with top-k feature selection.

- Practical notes on calibration
  - FBCSP pipeline does not strictly require per-run calibration, but a small calibration set (5–20 trials) used for run-specific CSP or selector tuning often helps performance.
  - Riemannian pipelines benefit most from calibration because covariance estimation is sensitive to channel noise and small sample sizes.

Recommendation for app integration
- Use the FBCSP+SelectKBest+LDA pipeline as the default demo model (we already added a manifest and deployer to make this reproducible).
- Provide a calibration mode in the app to optionally recompute CSP weights and selector indices for a target run if users can supply a small number of labeled calibration trials.
- If you want to experiment beyond the default, add a toggle to the app to switch to Riemannian pipelines, but warn users that this may need calibration and can be more brittle across runs.

If you want, I can also add small example notebooks that show how to run the Riemannian pipeline, tune covariance estimator, and compare results run-by-run.

## Full model list, measured performance, and rationale

Below are the concrete pipelines we implemented and benchmarked during development and their representative performance on the subject dataset using LOSO (leave-one-run-out) evaluation. These are the actual results obtained during the quick sweeps and debugging runs in this repo.

- FBCSP (Filter-Bank CSP) + SelectKBest + LDA (chosen baseline)
  - What: Narrow filter-bank bands, CSP per-band, log-variance features, SelectKBest, StandardScaler, LDA classifier.
  - Representative performance (LOSO, quick sweep): mean F1 ≈ 0.6143 (best sweep value). Representative per-run results from a LOSO run: run1 f1 ≈ 0.527, run2 f1 ≈ 0.621, run3 f1 ≈ 0.678. Overall mean F1 across several quick runs ≈ 0.61.
  - Notes: Fast inference, stable across folds, and the best practical mean performance in our quick experiments. This is why it was selected as the default mi_v3 final model for the demo.

- Riemannian pipelines (MDM, TangentSpace + SVM/LDA)
  - What: Covariance estimation per-epoch (SCM / Ledoit-Wolf / OAS), Riemannian mean / tangent-space mapping, MDM or tangent-space + classifier.
  - Representative performance (LOSO): mean F1 ≈ 0.5485 in a representative run where tangent-space + SVM was often the per-run best; individual run peaks reached f1 ≈ 0.674 on some runs.
  - Notes: High potential on some runs, but lower mean F1 and higher sensitivity to covariance estimator and small sample noise. Requires careful regularization or per-run calibration to be robust.

- Plain CSP (single-band) and small ensembles
  - What: Single-band CSP + LDA and optional VotingClassifier ensembles (hard/soft) combining LDA/SVM/Logistic/etc.
  - Representative performance: Comparable on some folds but generally slightly below the FBCSP mean; ensembles occasionally improved robustness at the cost of inference complexity.

- Feature-engineering heavy (Welch/STFT/Hjorth/statistics) + SelectKBest
  - What: Extensive per-channel features (band powers, STFT power, Hjorth mobility/complexity, entropy, RMS, median, etc.) and SelectKBest selection.
  - Representative performance: Provided many informative features; these combined with CSP features produced the best overall inputs for linear classifiers in our experiments.

Why the FBCSP pipeline was chosen as the mi_v3 final model
- Best practical mean performance in our quick sweeps (mean F1 ≈ 0.61). It was also the most stable across LOSO folds and had the simplest inference path.
- It integrates naturally with feature selection (SelectKBest) and a lightweight classifier (LDA), making it easy to ship and use in an application.
- Riemannian approaches showed promise on some runs but were less consistent across runs and require more calibration and estimator tuning.

Notes on variability and calibration
- Per-run variance is substantial: some runs reached f1 ≈ 0.67 while others fell in the 0.43–0.53 range. This motivates offering an optional calibration step in the app.
- A small calibration set (5–20 labeled trials) per session often improves CSP and selector stability and can increase deployed performance.

How to use the chosen model in an application

1) Preferred (robust) path — precompute features and call deployer
   - From the training cache (e.g., `models/mi_v3/cache/demo_fbcsp`) use the full feature matrix `features.joblib` or compute features with `features.extract_features_per_channel` on raw epochs.
   - Load the deployer and call `predict_from_features` with the full feature matrix. This route requires the `manifest.json` to be present so the deployer knows `selected_indices`.

```python
from models.mi_v3.infer import FBcspDeployer
import joblib

cache = 'models/mi_v3/cache/demo_fbcsp'
deployer = FBcspDeployer(cache)
fullX = joblib.load(cache + '/features.joblib')  # or compute with features.extract_features_per_channel
preds = deployer.predict_from_features(fullX[:10])
```

2) Raw-epoch path (only if CSP weights are available)
   - If `csp_W.joblib` is saved in the cache, the deployer can compute CSP features from raw epochs and then slice selected indices according to the manifest. Use `predict_epochs(epochs, fs)`.

3) Manifest and compatibility
   - The manifest (`manifest.json`) contains `feature_order`, `selected_indices`, `n_channels`, `csp_components`, and recorded `sklearn_version`. Ensure runtime uses compatible scikit-learn versions if possible; otherwise recreate the model environment with the recorded version.

4) Calibration mode (recommended for best results)
   - Provide a small UI mode to collect 5–20 labeled calibration trials for a session and run the CSP recomputation and selector fitting on that calibration set (the repository contains scripts to perform per-run CSP/selector computation).
