import time
import logging
import os
from pathlib import Path
from multiprocessing import Queue
from typing import Optional, Tuple
import numpy as np
import joblib
from .eeg_manager import EEGDataManager

try:
    # Try multiple import paths
    try:
        from p300_v1.p300_model import P300Classifier  # type: ignore
    except ImportError:
        try:
            import sys
            sys.path.append(str(Path(__file__).parent.parent.parent / "models"))
            from p300_v1.p300_model import P300Classifier  # type: ignore
        except ImportError:
            P300Classifier = None  # noqa
            # logging.warning("Could not import P300Classifier from models/p300_v1")
except Exception:
    P300Classifier = None  # noqa
    # logging.warning("Could not import P300Classifier from models/p300_v1")

class P300V1RandomForestModel:
    def __init__(self, model_path: Optional[str] = None, eeg_data_manager: Optional[EEGDataManager] = None):
        self.model_path = model_path or self._get_default_model_path()
        self.model = None
        self.is_running = False
        self.input_queue: Optional[Queue] = None
        self.output_queue: Optional[Queue] = None
        self.fs = 125
        self.p300_channels = [9, 2, 10, 11, 12, 13, 14]
        self.epoch_tmin = 0.0
        self.epoch_tmax = 0.8
        self.epoch_samples = int((self.epoch_tmax - self.epoch_tmin) * self.fs)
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

    def load_model(self) -> bool:
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                # logging.info(f"Loaded P300 model from {self.model_path}")
                return True
            # logging.warning(f"P300 model file not found: {self.model_path}")
            return False
        except Exception as e:
            # logging.error(f"Failed to load P300 model: {e}")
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
        if epoch.shape[0] != len(self.p300_channels) or epoch.shape[1] != self.epoch_samples:
            pass
            # logging.debug(f"Epoch shape {epoch.shape} expected ({len(self.p300_channels)}, {self.epoch_samples})")
        win = slice(int(0.25 * self.fs), int(0.5 * self.fs))
        n200_win = slice(int(0.15 * self.fs), int(0.25 * self.fs))
        peak_amp = np.max(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.max(epoch, axis=1)
        n200_min = np.min(epoch[:, n200_win], axis=1) if n200_win.stop <= epoch.shape[1] else np.min(epoch, axis=1)
        p2p = peak_amp - n200_min
        if win.stop <= epoch.shape[1]:
            lat = (np.argmax(epoch[:, win], axis=1) / self.fs) * 1000
        else:
            lat = (np.argmax(epoch, axis=1) / self.fs) * 1000
        mean_amp = np.mean(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.mean(epoch, axis=1)
        auc = np.sum(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.sum(epoch, axis=1)
        return np.concatenate([peak_amp, p2p, lat, mean_amp, auc])

    def predict(self, eeg_data: np.ndarray = None) -> Tuple[float, float]:
        self.prediction_counter += 1
        if eeg_data is None:
            eeg_data = self.get_eeg_data()
        if eeg_data is None:
            return 0.0, 0.0
        try:
            if self.model is not None:
                feats = self.extract_features_from_epoch(eeg_data).reshape(1, -1)
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(feats)[0]
                    p300_prob = proba[1] if len(proba) > 1 else proba[0]
                else:
                    pred = self.model.predict(feats)[0]
                    p300_prob = float(pred)
                pred_class = 1.0 if p300_prob > 0.5 else 0.0
                return p300_prob, pred_class
            return 0.5, 0.0
        except Exception as e:
            # logging.error(f"P300 prediction error: {e}")
            return 0.0, 0.0

    def process_loop(self, input_queue: Queue, output_queue: Queue):
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_running = True
        model_loaded = self.load_model()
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
                        prob, pred = self.predict(eeg)
                        output_queue.put({'type': 'prediction', 'timestamp': ts, 'probability': prob, 'prediction': pred, 'data_source': 'command'})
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
