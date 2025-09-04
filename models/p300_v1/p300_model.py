"""
P300 Classification Pipeline for AURA BCI

- Files:
  • data/openbci-<n>.csv: raw EEG from OpenBCI Cyton+Daisy, comma-separated with no header.
    - Columns 0..(n_chan-1): channel voltages (all EEG channels)
    - Column n_chan: sample marker (e.g., zeros or flags)
    - Column n_chan+1: UNIX timestamps per sample
  • data/stim-<n>.csv: P300 event markers, with 'timestamp' (UNIX) and 'event' labels (e.g., 'stim_start').

- Sampling rate: 125 Hz (OpenBCI Cyton + Daisy)
- Epoch window: 0–0.8 s post-stimulus → 100 samples per epoch
- Channels used (P300 electrodes): Pz, Cz, POz, PO3, PO4, O1, O2 (indices [9, 2, 10, 11, 12, 13, 14])

- Model: Linear Discriminant Analysis (LDA) within a sklearn Pipeline (StandardScaler + LDA)
- Train/Test split: 80% train / 20% test (stratified)
- Cross-Validation: 5-fold StratifiedKFold on training set

- Feature Extraction (per epoch, across all channels):
  • Peak amplitude in P300 window (250–500 ms)
  • Peak-to-peak amplitude (P300 peak minus N200 minimum)
  • Peak latency (time of maximum) in ms
  • Mean amplitude in P300 window
  • Area under the curve (AUC) in P300 window

Usage:
    python p300_model.py
"""

import pandas as pd
import numpy as np
from scipy import signal
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import joblib
import os
import json

class P300Classifier:
    def __init__(self, fs=125, epoch_tmin=0.0, epoch_tmax=0.8):
        # Sampling rate for OpenBCI Cyton + Daisy (Hz)
        self.fs = fs
        # Epoch start/end (seconds relative to stimulus)
        self.epoch_tmin = epoch_tmin
        self.epoch_tmax = epoch_tmax
        # Number of samples per epoch window
        self.epoch_samples = int((epoch_tmax - epoch_tmin) * fs)
        # Default P300 electrode column indices (Pz, Cz, POz, PO3, PO4, O1, O2)
        self.p300_channels = [9, 2, 10, 11, 12, 13, 14]
        # Initialize multiple classifier pipelines for comparison
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.svm import SVC
        from sklearn.ensemble import RandomForestClassifier
        
        from sklearn.ensemble import VotingClassifier
        
        self.models = {
            'LDA': Pipeline([
                ('scaler', StandardScaler()),
                ('lda', LinearDiscriminantAnalysis())
            ]),
            'SVM': Pipeline([
                ('scaler', StandardScaler()),
                ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True))
            ]),
            'RandomForest': Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
            ])
        }
        
        # Create voting classifiers
        self.voting_models = {
            'Hard Voting': VotingClassifier(
                estimators=[
                    ('lda', self.models['LDA']),
                    ('svm', self.models['SVM']),
                    ('rf', self.models['RandomForest'])
                ],
                voting='hard'
            ),
            'Soft Voting': VotingClassifier(
                estimators=[
                    ('lda', self.models['LDA']),
                    ('svm', self.models['SVM']),
                    ('rf', self.models['RandomForest'])
                ],
                voting='soft'
            )
        }
        
        # Default to LDA
        self.pipeline = self.models['LDA']

    def load_data(self, eeg_file, events_file):
        """Load raw EEG sample data and P300 event markers."""
        # Load EEG data (tab-separated)
        eeg_data = pd.read_csv(eeg_file, sep='\t', header=None)
        # Load event markers (comma-separated)
        events_data = pd.read_csv(events_file)
        
        # print(f"EEG data shape: {eeg_data.shape}")
        # print(f"Events data shape: {events_data.shape}")
        # print(f"EEG columns: {eeg_data.columns.tolist()}")
        # print(f"Events columns: {events_data.columns.tolist()}")
        
        # Add column names for EEG data (second-to-last column is timestamp, last is zeros)
        n_cols = eeg_data.shape[1]
        eeg_data.columns = [f'ch_{i}' for i in range(n_cols-2)] + ['timestamp', 'zeros']
        
        # Remove the zeros column and handle any NaN values
        eeg_data = eeg_data.drop('zeros', axis=1)
        eeg_data = eeg_data.fillna(0)  # Replace NaN with 0
        
        return eeg_data, events_data

    def synchronize_timestamps(self, eeg_data, events_data):
        """Synchronize EEG and event timestamps"""
        # Get timestamps from EEG data (last column)
        eeg_timestamps = eeg_data['timestamp'].values
        
        # Get event timestamps from stim CSV
        event_timestamps = events_data['timestamp'].values
        
        # Find stimulus start events
        stim_events = events_data[events_data['event'] == 'stim_start']
        stim_timestamps = stim_events['timestamp'].values
        
        # print(f"Found {len(stim_timestamps)} stimulus events")
        
        # Convert event timestamps to EEG sample indices
        event_samples = []
        for event_ts in stim_timestamps:
            # Find closest EEG sample
            sample_idx = np.argmin(np.abs(eeg_timestamps - event_ts))
            event_samples.append(sample_idx)
            
        return np.array(event_samples)

    def preprocess_eeg(self, eeg_df):
        """Filter EEG: bandpass 0.1-30 Hz, notch 50 Hz for P300 detection."""
        # Extract P300 channels using column names
        channel_cols = [f'ch_{i}' for i in self.p300_channels]
        data = eeg_df[channel_cols].values
        
        nyq = self.fs / 2.
        
        # 0.1-30 Hz bandpass filter (P300 frequency range)
        b, a = signal.butter(4, [0.1/nyq, 30/nyq], btype='band')
        filt = signal.filtfilt(b, a, data, axis=0)
        
        # 50 Hz notch filter to remove power-line noise
        b_notch, a_notch = signal.iirnotch(50/nyq, 30)
        filt = signal.filtfilt(b_notch, a_notch, filt, axis=0)
        
        # Remove DC offset
        filt = filt - np.mean(filt, axis=0, keepdims=True)
        
        return filt

    def extract_epochs(self, eeg_array, event_samples):
        """Extract P300 epochs around each stimulus with baseline correction and artifact rejection."""
        epochs = []
        valid_indices = []
        
        for i, idx in enumerate(event_samples):
            start = int(idx + self.epoch_tmin * self.fs)
            end   = int(idx + self.epoch_tmax * self.fs)
            if 0 <= start and end <= eeg_array.shape[0]:
                epoch = eeg_array[start:end].T  # shape = channels x timepoints
                
                # Artifact rejection: remove epochs with excessive amplitude
                max_amp = np.max(np.abs(epoch))
                if max_amp > 1000:  # Much more lenient threshold for artifact rejection (microvolts)
                    continue
                
                # Baseline correction per epoch (first 100ms)
                baseline_samples = int(0.1 * self.fs)
                if epoch.shape[1] > baseline_samples:
                    baseline = np.mean(epoch[:, :baseline_samples], axis=1, keepdims=True)
                    epoch = epoch - baseline
                
                epochs.append(epoch)
                valid_indices.append(i)
        
        # print(f"Extracted {len(epochs)} valid epochs (removed {len(event_samples) - len(epochs)} artifacts)")
        return np.array(epochs)

    def extract_baseline_epochs(self, eeg_array, event_samples):
        """Extract baseline epochs (between stimuli)."""
        baselines = []
        for curr, nxt in zip(event_samples[:-1], event_samples[1:]):
            if (nxt - curr) > 2*self.epoch_samples:
                start = curr + int(1.5*self.epoch_samples)
                end   = start + self.epoch_samples
                if end <= eeg_array.shape[0]:
                    baselines.append(eeg_array[start:end].T)
        return np.array(baselines)

    def create_labels(self, n_target, n_baseline):
        # 1 = P300 present, 0 = baseline
        return np.concatenate([np.ones(n_target), np.zeros(n_baseline)])

    def extract_features(self, epochs):
        """Compute P300 features: peak amp, peak-to-peak, latency, mean, AUC."""
        win      = slice(int(0.25*self.fs), int(0.5*self.fs))
        n200_win = slice(int(0.15*self.fs), int(0.25*self.fs))
        peak_amp = np.max(epochs[:, :, win], axis=2)
        n200_min = np.min(epochs[:, :, n200_win], axis=2)
        p2p      = peak_amp - n200_min
        lat      = (np.argmax(epochs[:, :, win], axis=2) / self.fs) * 1000
        mean_amp = np.mean(epochs[:, :, win], axis=2)
        auc      = np.sum(epochs[:, :, win], axis=2)
        return np.hstack([peak_amp, p2p, lat, mean_amp, auc])

    def train_test_split(self, X, y, test_size=0.2):
        return train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)

    def evaluate(self, X_test, y_test):
        y_pred = self.pipeline.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
        cm    = confusion_matrix(y_test, y_pred)
        return acc, prec, rec, f1, cm
    
    def compare_models(self, X_train, X_test, y_train, y_test):
        """Compare performance of all models including voting"""
        results = {}
        
        # Test individual models
        for name, model in self.models.items():
            # print(f"\n=== Training {name} ===")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Training accuracy
            y_train_pred = model.predict(X_train)
            train_acc = accuracy_score(y_train, y_train_pred)
            
            # Test accuracy
            y_test_pred = model.predict(X_test)
            test_acc = accuracy_score(y_test, y_test_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, 
                                      cv=StratifiedKFold(5, shuffle=True, random_state=42))
            
            # Detailed metrics
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average='binary')
            cm = confusion_matrix(y_test, y_test_pred)
            
            # Calculate sensitivity/specificity
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
            
            # Additional metrics
            balanced_accuracy = (sensitivity + specificity) / 2
            mcc = ((tp * tn) - (fp * fn)) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
            
            results[name] = {
                'train_acc': train_acc,
                'test_acc': test_acc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'balanced_accuracy': balanced_accuracy,
                'mcc': mcc,
                'confusion_matrix': cm
            }
            
            # print(f"Training Accuracy: {train_acc:.3f}")
            # print(f"Test Accuracy: {test_acc:.3f}")
            # print(f"Cross-validation: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            # print(f"Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")
            # print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}")
            # print(f"Balanced Accuracy: {balanced_accuracy:.3f}")
            # print(f"Matthews Correlation Coefficient: {mcc:.3f}")
            # print(f"Confusion Matrix:")
            # print(cm)
        
        # Test voting models
        for name, model in self.voting_models.items():
            # print(f"\n=== Training {name} ===")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Training accuracy
            y_train_pred = model.predict(X_train)
            train_acc = accuracy_score(y_train, y_train_pred)
            
            # Test accuracy
            y_test_pred = model.predict(X_test)
            test_acc = accuracy_score(y_test, y_test_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, 
                                      cv=StratifiedKFold(5, shuffle=True, random_state=42))
            
            # Detailed metrics
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average='binary')
            cm = confusion_matrix(y_test, y_test_pred)
            
            # Calculate sensitivity/specificity
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            balanced_accuracy = (sensitivity + specificity) / 2
            mcc = ((tp * tn) - (fp * fn)) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
            
            results[name] = {
                'train_acc': train_acc,
                'test_acc': test_acc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'balanced_accuracy': balanced_accuracy,
                'mcc': mcc,
                'confusion_matrix': cm
            }
            
            # print(f"Training Accuracy: {train_acc:.3f}")
            # print(f"Test Accuracy: {test_acc:.3f}")
            # print(f"Cross-validation: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            # print(f"Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")
            # print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}")
            # print(f"Balanced Accuracy: {balanced_accuracy:.3f}")
            # print(f"Matthews Correlation Coefficient: {mcc:.3f}")
            # print(f"Confusion Matrix:")
            # print(cm)
        
        return results

    def process_subject(self, eeg_file, events_file):
        eeg_data, events_data = self.load_data(eeg_file, events_file)
        samples  = self.synchronize_timestamps(eeg_data, events_data)
        filt     = self.preprocess_eeg(eeg_data)
        target   = self.extract_epochs(filt, samples)
        baseline = self.extract_baseline_epochs(filt, samples)
        epochs   = np.vstack([target, baseline])
        labels   = self.create_labels(len(target), len(baseline))
        feats    = self.extract_features(epochs)
        X_tr, X_te, y_tr, y_te = self.train_test_split(feats, labels)
        self.pipeline.fit(X_tr, y_tr)
        cv_scores = cross_val_score(self.pipeline, X_tr, y_tr,
                                    cv=StratifiedKFold(5, shuffle=True, random_state=42))
        acc, prec, rec, f1, cm = self.evaluate(X_te, y_te)
        return cv_scores, (acc, prec, rec, f1)

if __name__ == '__main__':
    p300 = P300Classifier()
    
    # print("=== Loading ALL Data from All Files ===")
    # print("Combining data from:")
    # print("  EEG data: data/openbci-1.csv through data/openbci-10.csv (10 files)")
    # print("  Event markers: data/stim-1.csv through data/stim-10.csv (10 files)")
    # print("  Channels: Pz, Cz, POz, PO3, PO4, O1, O2 (indices: 9, 2, 10, 11, 12, 13, 14)")
    # print("  Sampling rate: 125 Hz")
    # print("  P300 window: 250-500ms post-stimulus")
    # print()
    
    all_epochs = []
    all_features = []
    all_labels = []
    
    # Process all files and combine data
    available_files = []
    # prefer repo layout data/p300/data, fallback to data/
    repo_data_candidate = os.path.join('data', 'p300', 'data')
    base = 'data'
    if os.path.isdir(repo_data_candidate):
        base = repo_data_candidate

    # Support both `openbci-1.csv` and `openbci-01.csv` naming
    for i in range(1, 11):
        candidates = [
            (os.path.join(base, f'openbci-{i}.csv'), os.path.join(base, f'stim-{i}.csv')),
            (os.path.join(base, f'openbci-{i:02}.csv'), os.path.join(base, f'stim-{i:02}.csv')),
        ]
        found = False
        for eeg_path, stim_path in candidates:
            if os.path.exists(eeg_path) and os.path.exists(stim_path):
                available_files.append((i, eeg_path, stim_path))
                found = True
                break
        if not found:
            # not added
            pass
    
    # print(f"Found {len(available_files)} available data files: {[f[0] for f in available_files]}")
    
    for file_id, eeg_file, events_file in available_files:
        # print(f"Loading data from file {file_id}...")
        
        try:
            # Load and process this file
            eeg_data, events_data = p300.load_data(eeg_file, events_file)
            event_samples = p300.synchronize_timestamps(eeg_data, events_data)
            filtered_eeg = p300.preprocess_eeg(eeg_data)
            
            # Extract epochs from this file
            target_epochs = p300.extract_epochs(filtered_eeg, event_samples)
            baseline_epochs = p300.extract_baseline_epochs(filtered_eeg, event_samples)
            
            # Combine epochs and create labels
            if len(target_epochs) > 0 and len(baseline_epochs) > 0:
                all_epochs_file = np.concatenate([target_epochs, baseline_epochs], axis=0)
                labels_file = p300.create_labels(len(target_epochs), len(baseline_epochs))
                
                # Extract features
                features_file = p300.extract_features(all_epochs_file)
                
                # Add to combined dataset
                all_epochs.append(all_epochs_file)
                all_features.append(features_file)
                all_labels.append(labels_file)
            else:
                # print(f"File {file_id}: No valid epochs extracted")
            
            # print(f"File {file_id}: {len(target_epochs)} target epochs, {len(baseline_epochs)} baseline epochs")
            
            # Quick accuracy check for this file
            if len(target_epochs) > 0 and len(baseline_epochs) > 0:
                # Train a quick model on this file's data
                temp_features = p300.extract_features(all_epochs_file)
                temp_labels = labels_file
                temp_X_train, temp_X_test, temp_y_train, temp_y_test = p300.train_test_split(temp_features, temp_labels, test_size=0.3)
                p300.pipeline.fit(temp_X_train, temp_y_train)
                temp_acc, temp_prec, temp_rec, temp_f1, temp_cm = p300.evaluate(temp_X_test, temp_y_test)
                # print(f"  File {file_id} accuracy: {temp_acc:.3f} (P300: {temp_prec:.3f}, Baseline: {temp_rec:.3f})")
            
        except Exception as e:
            # print(f"Error processing file {file_id}: {e}")
            continue
    
    # Combine ALL data for training
    if all_features:
        # print(f"\n=== Training Model on ALL Combined Data ===")
        
        combined_features = np.vstack(all_features)
        combined_labels = np.hstack(all_labels)
        
        # print(f"Total dataset: {combined_features.shape[0]} epochs")
        # print(f"Feature dimensionality: {combined_features.shape[1]}")
        # print(f"P300 epochs: {np.sum(combined_labels)}")
        # print(f"Baseline epochs: {np.sum(1 - combined_labels)}")
        # print(f"Training on: {combined_features.shape[0]} EEG epochs (time windows around stimuli)")
        
        # Train/test split on ALL data (80% train, 20% test)
        X_train, X_test, y_train, y_test = p300.train_test_split(combined_features, combined_labels, test_size=0.2)
        
        # print(f"\n=== DATA SPLIT VALIDATION ===")
        # print(f"Total samples: {combined_features.shape[0]}")
        # print(f"Training samples: {X_train.shape[0]} ({X_train.shape[0]/combined_features.shape[0]*100:.1f}%)")
        # print(f"Test samples: {X_test.shape[0]} ({X_test.shape[0]/combined_features.shape[0]*100:.1f}%)")
        # print(f"P300 ratio in training: {np.sum(y_train)/len(y_train):.3f}")
        # print(f"P300 ratio in test: {np.sum(y_test)/len(y_test):.3f}")
        # print(f"Stratified split: {'YES' if abs(np.sum(y_train)/len(y_train) - np.sum(y_test)/len(y_test)) < 0.1 else 'NO'}")
        
        # Compare all models
        # print("\nCOMPARING LDA, SVM, AND RANDOM FOREST MODELS")
        
        model_results = p300.compare_models(X_train, X_test, y_train, y_test)
        
        # Find best model
        best_model = max(model_results.keys(), key=lambda x: model_results[x]['test_acc'])
        best_accuracy = model_results[best_model]['test_acc']
        
        # print(f"\nMODEL COMPARISON SUMMARY")
        # print(f"{'Model':<15} {'Test Acc':<8} {'F1':<6} {'Sens':<6} {'Spec':<6} {'Bal Acc':<8} {'MCC':<6}")
        # print("-" * 80)
        
        for name, results in model_results.items():
            # print(f"{name:<15} {results['test_acc']:<8.3f} {results['f1']:<6.3f} {results['sensitivity']:<6.3f} {results['specificity']:<6.3f} {results['balanced_accuracy']:<8.3f} {results['mcc']:<6.3f}")
        
        # print(f"\nBEST MODEL: {best_model} (Test Accuracy: {best_accuracy:.3f})")
        
        # Use best model as final pipeline
        p300.pipeline = p300.models[best_model]
        final_accuracy = best_accuracy
        precision = model_results[best_model]['precision']
        recall = model_results[best_model]['recall']
        f1 = model_results[best_model]['f1']
        cm = model_results[best_model]['confusion_matrix']
        
        # print(f"\n=== OVERALL RESULTS (All Data) ===")
        # print(f"Test Accuracy: {final_accuracy:.3f}")
        # print(f"Precision: {precision:.3f}")
        # print(f"Recall: {recall:.3f}")
        # print(f"F1-score: {f1:.3f}")
        # print(f"Confusion Matrix:")
        # print(cm)
        
        # Print detailed accuracy breakdown
        # print(f"\n=== DETAILED ACCURACY BREAKDOWN ===")
        # print(f"Training set size: {X_train.shape[0]} samples")
        # print(f"Test set size: {X_test.shape[0]} samples")
        # print(f"P300 trials in training: {np.sum(y_train)}")
        # print(f"P300 trials in test: {np.sum(y_test)}")
        # print(f"Baseline trials in training: {np.sum(1-y_train)}")
        # print(f"Baseline trials in test: {np.sum(1-y_test)}")
        
        # Print per-class accuracy
        y_pred = p300.pipeline.predict(X_test)
        p300_correct = np.sum((y_test == 1) & (y_pred == 1))
        baseline_correct = np.sum((y_test == 0) & (y_pred == 0))
        p300_total = np.sum(y_test == 1)
        baseline_total = np.sum(y_test == 0)
        
        # print(f"P300 detection accuracy: {p300_correct}/{p300_total} = {p300_correct/p300_total:.3f}")
        # print(f"Baseline detection accuracy: {baseline_correct}/{baseline_total} = {baseline_correct/baseline_total:.3f}")
        
        # print(f"\n=== FINAL MODEL SUMMARY ===")
        # print(f"Best Model: {best_model}")
        # print(f"Test Accuracy: {final_accuracy:.3f}")
        # print(f"Cross-validation Accuracy: {model_results[best_model]['cv_mean']:.3f} ± {model_results[best_model]['cv_std']:.3f}")
        # print(f"Model Performance: {'GOOD' if final_accuracy > 0.7 else 'FAIR' if final_accuracy > 0.5 else 'NEEDS IMPROVEMENT'}")
        # print(f"\nThis model is ready for real-time AURA BCI!")
        
        # Save the trained model (legacy filename)
        joblib.dump(p300.pipeline, 'p300_model_aura.pkl')
        # print("Model saved as 'p300_model_aura.pkl'")

        # Also save model and a small manifest into a cache directory that
        # `P300Deployer` expects (models/p300_v1/cache/default)
        cache_dir = os.path.join(os.path.dirname(__file__), 'cache', 'default')
        os.makedirs(cache_dir, exist_ok=True)
        try:
            model_path = os.path.join(cache_dir, 'model.joblib')
            joblib.dump(p300.pipeline, model_path)
            # print(f"Model saved as '{model_path}' for deployer compatibility")

            # Create a simple feature-order manifest so deployers can validate
            metrics = ['peak', 'p2p', 'lat', 'mean', 'auc']
            feature_order = []
            for ch in p300.p300_channels:
                for m in metrics:
                    feature_order.append(f"ch{ch}_{m}")

            manifest = {
                'fs': p300.fs,
                'p300_channels': p300.p300_channels,
                'epoch_tmin': p300.epoch_tmin,
                'epoch_tmax': p300.epoch_tmax,
                'feature_order': feature_order,
            }
            manifest_path = os.path.join(cache_dir, 'manifest.json')
            with open(manifest_path, 'w') as mf:
                json.dump(manifest, mf, indent=2)
            # print(f"Wrote manifest to '{manifest_path}'")
        except Exception as e:
            # print(f"Warning: failed to write deploy artifacts to {cache_dir}: {e}")
        
    else:
        # print("No data was successfully processed. Check your file paths and formats.")
        # print("Expected files in current directory:")
        for i in range(1, 11):
            # print(f"  - openbci-{i}.csv")
            # print(f"  - stim-{i}.csv")
