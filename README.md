# AURA P300 Brain-Computer Interface

A P300 brain-computer interface model for the AURA (Agentic Unified Robotics Architecture) project.

## Installation

1. **Install required libraries:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the P300 model:**
   ```bash
   python3 p300_model.py
   ```

## Features

- **P300 Detection**: EEG signal processing for P300 event detection
- **Multiple Models**: LDA, SVM, RandomForest, and Voting classifiers
- **Real-time Ready**: Optimized for AURA BCI applications
- **Comprehensive Metrics**: Accuracy, F1-score, sensitivity, specificity

## Data Format

- EEG files: `data/openbci-*.csv` (OpenBCI Cyton + Daisy, 125Hz)
- Event markers: `data/stim-*.csv` (P300 stimulus timing)
- Channels: Pz, Cz, POz, PO3, PO4, O1, O2

## Model Performance

- **Best Model**: RandomForest (82.8% test accuracy)
- **Cross-validation**: 87.6% ± 5.2%
- **Ready for real-time BCI applications**

## Output

- Trained model saved as `p300_model_aura.pkl`
- Comprehensive performance metrics
- Model comparison results 