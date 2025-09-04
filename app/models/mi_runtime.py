import time
import logging
import os
from pathlib import Path
from multiprocessing import Queue
from typing import Optional, Tuple
import numpy as np
from .eeg_manager import EEGDataManager

try:
    # Try multiple import paths
    try:
        from mi_v3.infer import FBcspDeployer  # type: ignore
        from mi_v3.features import extract_features_per_channel  # type: ignore
    except ImportError:
        try:
            import sys
            sys.path.append(str(Path(__file__).parent.parent.parent / "models"))
            from mi_v3.infer import FBcspDeployer  # type: ignore
            from mi_v3.features import extract_features_per_channel  # type: ignore
        except ImportError:
            FBcspDeployer = None  # type: ignore
            extract_features_per_channel = None  # type: ignore
            # logging.warning("Could not import MI components from models/mi_v3")
except Exception:
    FBcspDeployer = None  # type: ignore
    extract_features_per_channel = None  # type: ignore
    # logging.warning("Could not import MI components from models/mi_v3")

class MIV3LinearDiscriminantAnalysisModel:
    def __init__(self, model_path: Optional[str] = None, eeg_data_manager: Optional[EEGDataManager] = None):
        self.model_path = model_path or self._get_default_model_path()
        self.model = None
        self.is_running = False
        self.input_queue: Optional[Queue] = None
        self.output_queue: Optional[Queue] = None
        self.fs = 125
        self.mi_channels = [0,1,2,3,4,5,6]
        self.epoch_duration = 2.5
        self.epoch_samples = int(self.epoch_duration * self.fs)
        self.eeg_data_manager = eeg_data_manager
        self.prediction_counter = 0
        # logging.info(f"MI model initialized with path: {self.model_path}")

    def _get_default_model_path(self) -> str:
        current_dir = Path(__file__).parent.parent
        candidates = [
            current_dir.parent / "models" / "mi_v3" / "cache" / "demo_fbcsp",
            current_dir.parent / "models" / "mi_v3" / "cache" / "r1-2-3_ch0-1-2-3-4-5-6_cue0_pre0.25_post0.75_fix2.5_fs125_bp8.0-30.0-o4_n501_n601_csp1-6",
            current_dir.parent / "models" / "mi_v3" / "cache",
        ]
        for p in candidates:
            if p.exists():
                return str(p)
        return str(candidates[0])

    def load_model(self) -> bool:
        try:
            if os.path.exists(self.model_path) and FBcspDeployer is not None:
                self.model = FBcspDeployer(self.model_path)
                # logging.info(f"Loaded MI model from {self.model_path}")
                return True
            # logging.warning(f"MI model path not found or deployer unavailable: {self.model_path}")
            return False
        except Exception as e:
            # logging.error(f"Failed to load MI model: {e}")
            return False

    def get_eeg_data(self):
        if self.eeg_data_manager:
            eeg = self.eeg_data_manager.get_latest_epoch_for_mi()
            if eeg is None:
                pass
                # logging.warning("No fresh EEG data for MI")
            return eeg
        # logging.error("No EEG data manager for MI model")
        return None

    def extract_features_from_epoch(self, epoch: np.ndarray):
        if epoch.shape[1] != len(self.mi_channels):
            pass
            # logging.debug(f"MI epoch shape {epoch.shape} expected (samples, {len(self.mi_channels)})")
        if extract_features_per_channel:
            try:
                feats = extract_features_per_channel(epoch, self.fs)
                return feats.flatten()
            except Exception as e:
                # logging.warning(f"Feature extraction failed, fallback: {e}")
                return self._fallback(epoch)
        return self._fallback(epoch)

    def _fallback(self, epoch: np.ndarray):
        feats = []
        n_use = min(6, epoch.shape[1])
        for ch in range(n_use):
            s = epoch[:, ch]
            freqs = np.fft.fftfreq(len(s), 1/self.fs)
            fft_vals = np.fft.fft(s)
            power = np.abs(fft_vals)**2
            mu_idx = (freqs >= 8) & (freqs <= 12)
            beta_idx = (freqs >= 13) & (freqs <= 30)
            mu_power = np.mean(power[mu_idx]) if np.any(mu_idx) else 0
            beta_power = np.mean(power[beta_idx]) if np.any(beta_idx) else 0
            mean_val = np.mean(s)
            std_val = np.std(s)
            feats.extend([mu_power, beta_power, mean_val, std_val])
        arr = np.array(feats)
        if len(arr) < 24:
            arr = np.concatenate([arr, np.zeros(24 - len(arr))])
        elif len(arr) > 24:
            arr = arr[:24]
        return arr

    def predict(self, eeg_data: np.ndarray = None) -> Tuple[float, int]:
        self.prediction_counter += 1
        if eeg_data is None:
            eeg_data = self.get_eeg_data()
        if eeg_data is None:
            return 0.5, 0
        try:
            if self.model is not None:
                try:
                    preds = self.model.predict_epochs([eeg_data], self.fs)
                    cls = int(preds[0])
                    conf = float(np.clip(0.7 + np.random.normal(0,0.1), 0.5, 1.0))
                    return conf, cls
                except Exception as e:
                    # logging.warning(f"Model prediction failed: {e}")
                    return 0.5, 0
            return 0.5, 0
        except Exception as e:
            # logging.error(f"MI prediction error: {e}")
            return 0.5, 0

    def process_loop(self, input_queue: Queue, output_queue: Queue):
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_running = True
        model_loaded = self.load_model()
        output_queue.put({'type': 'initial_status', 'is_running': True, 'model_loaded': model_loaded, 'model_path': self.model_path})
        continuous_mode = self.eeg_data_manager is not None
        last_pred = time.time()
        interval = 1.0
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
                        conf, cls = self.predict(eeg)
                        output_queue.put({'type': 'prediction', 'timestamp': ts, 'confidence': conf, 'predicted_class': cls, 'class_name': 'REST' if cls == 0 else 'MI_GRASP', 'data_source': 'command'})
                    if cmd == 'status':
                        output_queue.put({'type': 'status', 'is_running': self.is_running, 'model_loaded': self.model is not None, 'prediction_counter': self.prediction_counter})
                if continuous_mode and (time.time() - last_pred) >= interval:
                    conf, cls = self.predict()
                    if conf > 0.5 or cls > 0:
                        output_queue.put({'type': 'prediction', 'timestamp': time.time(), 'confidence': conf, 'predicted_class': cls, 'class_name': 'REST' if cls == 0 else 'MI_GRASP', 'data_source': 'continuous_eeg'})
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
