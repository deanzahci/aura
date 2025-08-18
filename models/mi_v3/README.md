# mi_v3 — Subject-specific MI classification (OpenBCI, 7ch)

This module builds a subject-specific Motor Imagery (MI) classifier from your OpenBCI recordings, aligned by UNIX timestamps to the cue/exec windows you logged with the CLI script.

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
