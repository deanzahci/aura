import time
import logging
import os
import json
from pathlib import Path
from multiprocessing import Queue
from typing import Optional, Tuple, List
import numpy as np
import joblib
from .eeg_manager import EEGDataManager

try:
    # Add models directory to path for import
    import sys
    from pathlib import Path
    models_dir = Path(__file__).parent.parent.parent / "models"
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    
    from p300_v1.p300_model import P300Classifier  # type: ignore
    # logging.info("Successfully imported P300Classifier")
except Exception as e:
    P300Classifier = None  # noqa
    # logging.warning(f"Could not import P300Classifier from models/p300_v1: {e}")

class P300V1RandomForestModel:
    def __init__(self, model_path: Optional[str] = None, eeg_data_manager: Optional[EEGDataManager] = None):
        self.model_path = model_path or self._get_default_model_path()
        self.model = None
        self.is_running = False
        self.input_queue: Optional[Queue] = None
        self.output_queue: Optional[Queue] = None
        # Defaults; will be overridden by manifest if available
        self.fs = 125
        self.p300_channels: List[int] = [9, 2, 10, 11, 12, 13, 14]  # 1-indexed expected training channels
        self.epoch_tmin = 0.0
        self.epoch_tmax = 0.8
        self.epoch_samples = int((self.epoch_tmax - self.epoch_tmin) * self.fs)
        self._manifest_loaded = False
        self.eeg_data_manager = eeg_data_manager
        self.prediction_counter = 0
        # logging.info(f"P300 model initialized with path: {self.model_path}")

    def _get_default_model_path(self) -> str:
        current_dir = Path(__file__).parent.parent
        candidates = [
            current_dir.parent / "models" / "p300_v1" / "cache" / "default" / "model.joblib",
            current_dir.parent / "models" / "p300_v1" / "p300_model_aura.pkl",
        ]
        for p in candidates:
            if p.exists():
                return str(p)
        return str(candidates[0])

    def _load_manifest(self):
        """Attempt to load manifest.json next to the model for channel & timing metadata."""
        try:
            model_path = Path(self.model_path)
            manifest_path = model_path.parent / 'manifest.json'
            if manifest_path.exists():
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
                # Update internal parameters if present
                if 'fs' in manifest:
                    self.fs = manifest['fs']
                if 'p300_channels' in manifest and isinstance(manifest['p300_channels'], list):
                    self.p300_channels = manifest['p300_channels']
                if 'epoch_tmin' in manifest:
                    self.epoch_tmin = manifest['epoch_tmin']
                if 'epoch_tmax' in manifest:
                    self.epoch_tmax = manifest['epoch_tmax']
                self.epoch_samples = int((self.epoch_tmax - self.epoch_tmin) * self.fs)
                self._manifest_loaded = True
                # logging.info(f"P300 manifest loaded: fs={self.fs}, channels={self.p300_channels}, epoch_samples={self.epoch_samples}")
            else:
                pass
                # logging.warning(f"P300 manifest.json not found at {manifest_path}; using defaults")
        except Exception as e:
            pass
            # logging.warning(f"Failed to load P300 manifest: {e}")

    def load_model(self) -> bool:
        try:
            # logging.info(f"P300 load_model: Attempting to load from {self.model_path}")
            if os.path.exists(self.model_path):
                # logging.info(f"P300 load_model: File exists, loading with joblib...")
                self.model = joblib.load(self.model_path)
                # logging.info(f"P300 load_model: Successfully loaded model type {type(self.model)}")
                if hasattr(self.model, 'predict'):
                    pass
                    # logging.info("P300 load_model: Model has predict method")
                if hasattr(self.model, 'predict_proba'):
                    pass
                    # logging.info("P300 load_model: Model has predict_proba method")
                # Load manifest metadata (channels, fs, epoch length)
                self._load_manifest()
                return True
            else:
                # logging.warning(f"P300 model file not found: {self.model_path}")
                return False
        except Exception as e:
            # logging.error(f"Failed to load P300 model: {e}")
            import traceback
            # logging.error(f"P300 load_model traceback: {traceback.format_exc()}")
            return False

    def get_eeg_data(self):
        if self.eeg_data_manager:
            eeg = self.eeg_data_manager.get_latest_epoch_for_p300()
            if eeg is None:
                pass
                # logging.warning("No fresh EEG data for P300")
            return eeg
        # logging.error("No EEG data manager for P300 model")
        return None

    def extract_features_from_epoch(self, epoch: np.ndarray) -> np.ndarray:
        """Select the trained channels, enforce epoch length, and compute features.

        Args:
            epoch: ndarray shape (channels, samples) – may include more channels than needed.
        Returns:
            1D feature vector.
        """
        total_channels, total_samples = epoch.shape

        # Map training channel IDs (1-indexed) to zero-based indices available in epoch
        zero_indices = [ch - 1 for ch in self.p300_channels]
        available_indices = [i for i in zero_indices if i < total_channels]
        if len(available_indices) != len(zero_indices):
            missing = set(zero_indices) - set(available_indices)
            # logging.warning(f"P300 missing channels (zero-based indices) {missing}; padding with zeros")
        # Build selected_epoch with required order
        selected_epoch = np.zeros((len(zero_indices), total_samples))
        for out_i, ch_idx in enumerate(zero_indices):
            if ch_idx < total_channels:
                selected_epoch[out_i, :] = epoch[ch_idx, :]
        epoch = selected_epoch

        # Enforce epoch length (expected samples from manifest)
        expected_samples = self.epoch_samples
        if total_samples < expected_samples:
            # logging.warning(f"P300 epoch too short ({total_samples} < {expected_samples}); padding")
            padded = np.zeros((epoch.shape[0], expected_samples))
            padded[:, :total_samples] = epoch
            epoch = padded
        elif total_samples > expected_samples:
            # Take the last expected_samples (recent ~P300 window) assuming epoch may be longer
            epoch = epoch[:, -expected_samples:]

        # Baseline correction: subtract mean of first 0.1 s
        baseline_len = max(1, int(0.1 * self.fs))
        baseline = epoch[:, :baseline_len].mean(axis=1, keepdims=True)
        epoch = epoch - baseline

        # Feature windows (based on typical P300 latency ranges)
        win = slice(int(0.25 * self.fs), int(0.5 * self.fs))  # 250–500 ms
        n200_win = slice(int(0.15 * self.fs), int(0.25 * self.fs))  # 150–250 ms

        def safe_slice(arr, sl):
            return arr[:, sl] if sl.stop <= arr.shape[1] else arr

        epoch_win = safe_slice(epoch, win)
        n200_seg = safe_slice(epoch, n200_win)

        peak_amp = np.max(epoch_win, axis=1)
        n200_min = np.min(n200_seg, axis=1)
        p2p = peak_amp - n200_min
        lat = (np.argmax(epoch_win, axis=1) + win.start) / self.fs * 1000  # ms
        mean_amp = np.mean(epoch_win, axis=1)
        auc = np.sum(epoch_win, axis=1)
        features = np.concatenate([peak_amp, p2p, lat, mean_amp, auc])
        # logging.info(f"P300 Extracted {len(features)} features from {len(self.p300_channels)} channels (raw_channels={total_channels}, raw_samples={total_samples}, used_samples={epoch.shape[1]})")
        return features

    def predict(self, eeg_data: np.ndarray = None) -> Tuple[float, float]:
        self.prediction_counter += 1
        if eeg_data is None:
            eeg_data = self.get_eeg_data()
        if eeg_data is None:
            # logging.warning("P300 predict: No EEG data available")
            return 0.0, 0.0
        try:
            if self.model is not None:
                # logging.info(f"P300 predict: Input EEG shape {eeg_data.shape}")
                feats = self.extract_features_from_epoch(eeg_data).reshape(1, -1)
                # logging.info(f"P300 predict: Feature vector shape {feats.shape}")
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(feats)[0]
                    p300_prob = proba[1] if len(proba) > 1 else proba[0]
                    # logging.info(f"P300 predict: Model probability {p300_prob:.3f} (proba={proba})")
                else:
                    pred = self.model.predict(feats)[0]
                    p300_prob = float(pred)
                    # logging.info(f"P300 predict: Model prediction {p300_prob}")
                pred_class = 1.0 if p300_prob > 0.5 else 0.0
                return p300_prob, pred_class
            else:
                # logging.warning("P300 predict: Model is None, returning fallback 0.5")
                return 0.5, 0.0
        except Exception as e:
            # logging.error(f"P300 prediction error: {e}")
            return 0.0, 0.0

    def process_loop(self, input_queue: Queue, output_queue: Queue):
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_running = True
        # logging.info("P300 process_loop: About to call load_model()")
        model_loaded = self.load_model()
        # logging.info(f"P300 process_loop: load_model() returned {model_loaded}, self.model={self.model is not None}")
        output_queue.put({'type': 'initial_status', 'is_running': True, 'model_loaded': model_loaded, 'model_path': self.model_path})
        continuous_mode = self.eeg_data_manager is not None
        last_pred = time.time()
        interval = 0.5
        while self.is_running:
            try:
                msg = None
                try:
                    msg = input_queue.get(timeout=0.1)
                except Exception:
                    pass
                if msg:
                    cmd = msg.get('command')
                    if cmd == 'stop':
                        break
                    if cmd == 'predict':
                        eeg = msg.get('eeg_data')
                        ts = msg.get('timestamp', time.time())
                        stimulus_rect = msg.get('stimulus_rect')  # Get current stimulus information
                        prob, pred = self.predict(eeg)
                        
                        # Include stimulus information in the prediction result
                        result = {
                            'type': 'prediction', 
                            'timestamp': ts, 
                            'probability': prob, 
                            'prediction': pred, 
                            'data_source': 'command'
                        }
                        
                        # Add stimulus information if available
                        if stimulus_rect is not None:
                            result['detected_rect'] = stimulus_rect
                            result['stimulus_name'] = stimulus_rect
                            result['stimulus'] = stimulus_rect
                        
                        output_queue.put(result)
                    if cmd == 'status':
                        output_queue.put({'type': 'status', 'is_running': self.is_running, 'model_loaded': self.model is not None, 'prediction_counter': self.prediction_counter})
                if continuous_mode and (time.time() - last_pred) >= interval:
                    prob, pred = self.predict()
                    if prob > 0.0 or pred > 0.0:
                        output_queue.put({'type': 'prediction', 'timestamp': time.time(), 'probability': prob, 'prediction': pred, 'data_source': 'continuous_eeg'})
                    last_pred = time.time()
            except Exception as e:
                output_queue.put({'type': 'error', 'error': str(e), 'timestamp': time.time()})
        self.is_running = False

    def start(self, input_queue: Queue, output_queue: Queue):
        self.process_loop(input_queue, output_queue)

    def stop(self):
        self.is_running = False
        if self.input_queue:
            self.input_queue.put({'command': 'stop'})
