import time
import logging
import numpy as np
import joblib
import os
import sys
from pathlib import Path
from multiprocessing import Queue
import json
from typing import Optional, Dict, Any, Tuple

# Add the models directory to path for imports
current_dir = Path(__file__).parent
models_dir = current_dir.parent / "models"
sys.path.append(str(models_dir))

# Import P300 classifier from the models/p300_v1 directory
try:
    from p300_v1.p300_model import P300Classifier
except ImportError:
    logging.warning("Could not import P300Classifier from models/p300_v1")
    P300Classifier = None

# Import MI classifier from the models/mi_v3 directory
try:
    from mi_v3.infer import FBcspDeployer
    from mi_v3.features import extract_features_per_channel
except ImportError:
    logging.warning("Could not import MI components from models/mi_v3")
    FBcspDeployer = None
    extract_features_per_channel = None

class P300V1RandomForestModel:
    """
    P300 Random Forest Model for multiprocessing with dummy data generation.
    Designed to run in a separate process and communicate via queues.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self._get_default_model_path()
        self.model = None
        self.is_running = False
        self.input_queue = None
        self.output_queue = None
        self.fs = 125  # Sampling rate
        self.p300_channels = [9, 2, 10, 11, 12, 13, 14]  # Pz, Cz, POz, PO3, PO4, O1, O2
        self.epoch_tmin = 0.0
        self.epoch_tmax = 0.8
        self.epoch_samples = int((self.epoch_tmax - self.epoch_tmin) * self.fs)
        
        # For dummy data generation
        self.dummy_data_enabled = True
        self.prediction_counter = 0
        
        logging.info(f"P300V1RandomForestModel initialized with model path: {self.model_path}")
    
    def _get_default_model_path(self) -> str:
        """Get the default path to the trained P300 model."""
        current_dir = Path(__file__).parent
        model_paths = [
            current_dir.parent / "models" / "p300_v1" / "cache" / "default" / "model.joblib",
            current_dir.parent / "models" / "p300_v1" / "p300_model_aura.pkl",
        ]
        
        for path in model_paths:
            if path.exists():
                return str(path)
        
        # Return the expected path even if it doesn't exist yet
        return str(model_paths[0])
    
    def load_model(self) -> bool:
        """Load the trained P300 model."""
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                logging.info(f"Successfully loaded P300 model from {self.model_path}")
                return True
            else:
                logging.warning(f"Model file not found at {self.model_path}, will use dummy predictions")
                return False
        except Exception as e:
            logging.error(f"Failed to load P300 model: {e}")
            return False
    
    def generate_dummy_eeg_data(self, n_samples: int = 100, n_channels: int = 7) -> np.ndarray:
        """Generate dummy EEG data for testing purposes."""
        # Generate realistic EEG-like data with some noise and artifacts
        np.random.seed(self.prediction_counter)  # For reproducible dummy data
        
        # Base EEG signal with typical frequency components
        t = np.linspace(0, n_samples/self.fs, n_samples)
        dummy_data = np.zeros((n_samples, n_channels))
        
        for ch in range(n_channels):
            # Alpha waves (8-12 Hz) - dominant in posterior regions
            alpha = 10 * np.sin(2 * np.pi * 10 * t + np.random.random() * 2 * np.pi)
            
            # Beta waves (13-30 Hz) - frontal activity
            beta = 5 * np.sin(2 * np.pi * 20 * t + np.random.random() * 2 * np.pi)
            
            # Random noise
            noise = np.random.normal(0, 2, n_samples)
            
            # Combine components
            dummy_data[:, ch] = alpha + beta + noise
            
            # Add occasional P300-like component (simulate target stimuli)
            if self.prediction_counter % 3 == 0:  # Every 3rd prediction has P300
                p300_peak = int(0.3 * self.fs)  # 300ms peak
                if p300_peak < n_samples:
                    # Gaussian-like P300 component
                    p300_window = np.arange(max(0, p300_peak-20), min(n_samples, p300_peak+30))
                    if len(p300_window) > 0:
                        p300_component = 15 * np.exp(-0.5 * ((p300_window - p300_peak) / 10) ** 2)
                        dummy_data[p300_window, ch] += p300_component
        
        return dummy_data
    
    def extract_features_from_epoch(self, epoch: np.ndarray) -> np.ndarray:
        """Extract P300 features from a single epoch."""
        if epoch.shape[0] != len(self.p300_channels) or epoch.shape[1] != self.epoch_samples:
            logging.warning(f"Unexpected epoch shape: {epoch.shape}, expected: ({len(self.p300_channels)}, {self.epoch_samples})")
        
        # P300 window (250-500ms post-stimulus)
        win = slice(int(0.25 * self.fs), int(0.5 * self.fs))
        n200_win = slice(int(0.15 * self.fs), int(0.25 * self.fs))
        
        # Feature extraction
        peak_amp = np.max(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.max(epoch, axis=1)
        n200_min = np.min(epoch[:, n200_win], axis=1) if n200_win.stop <= epoch.shape[1] else np.min(epoch, axis=1)
        p2p = peak_amp - n200_min
        
        # Latency (in milliseconds)
        if win.stop <= epoch.shape[1]:
            lat = (np.argmax(epoch[:, win], axis=1) / self.fs) * 1000
        else:
            lat = (np.argmax(epoch, axis=1) / self.fs) * 1000
        
        # Mean amplitude and area under curve
        mean_amp = np.mean(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.mean(epoch, axis=1)
        auc = np.sum(epoch[:, win], axis=1) if win.stop <= epoch.shape[1] else np.sum(epoch, axis=1)
        
        # Combine all features
        features = np.concatenate([peak_amp, p2p, lat, mean_amp, auc])
        return features
    
    def predict(self, eeg_data: np.ndarray) -> Tuple[float, float]:
        """
        Predict P300 presence from EEG data.
        
        Args:
            eeg_data: EEG epoch data (channels x time_samples)
            
        Returns:
            Tuple of (prediction_probability, prediction_class)
        """
        self.prediction_counter += 1
        
        try:
            if self.model is not None:
                # Extract features and predict using the real model
                features = self.extract_features_from_epoch(eeg_data)
                features = features.reshape(1, -1)  # Reshape for single prediction
                
                # Get prediction probability
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(features)[0]
                    p300_probability = proba[1] if len(proba) > 1 else proba[0]
                else:
                    # Fallback to binary prediction
                    prediction = self.model.predict(features)[0]
                    p300_probability = float(prediction)
                
                # Get binary prediction
                prediction_class = 1.0 if p300_probability > 0.5 else 0.0
                
                logging.debug(f"P300 prediction: {p300_probability:.3f}, class: {prediction_class}")
                return p300_probability, prediction_class
                
            else:
                # Use dummy predictions when model is not available
                return self._generate_dummy_prediction()
                
        except Exception as e:
            logging.error(f"Error during P300 prediction: {e}")
            return self._generate_dummy_prediction()
    
    def _generate_dummy_prediction(self) -> Tuple[float, float]:
        """Generate dummy predictions for testing."""
        # Create semi-realistic dummy predictions
        np.random.seed(self.prediction_counter)
        
        # Simulate P300 detection every 3rd stimulus with some randomness
        if self.prediction_counter % 3 == 0:
            # High probability P300
            base_prob = 0.75 + np.random.normal(0, 0.15)
        else:
            # Low probability P300 (baseline)
            base_prob = 0.25 + np.random.normal(0, 0.15)
        
        # Clamp probability to valid range
        p300_probability = np.clip(base_prob, 0.0, 1.0)
        prediction_class = 1.0 if p300_probability > 0.5 else 0.0
        
        logging.debug(f"Dummy P300 prediction: {p300_probability:.3f}, class: {prediction_class}")
        return p300_probability, prediction_class
    
    def process_loop(self, input_queue: Queue, output_queue: Queue):
        """
        Main processing loop for multiprocessing.
        Continuously processes EEG data from input_queue and sends predictions to output_queue.
        """
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_running = True
        
        # Load the model in this process
        model_loaded = self.load_model()
        
        logging.info(f"P300V1 process started (model_loaded: {model_loaded})")
        
        # Send initial status
        try:
            initial_status = {
                'is_running': self.is_running,
                'model_loaded': self.model is not None,
                'prediction_counter': self.prediction_counter,
                'model_path': self.model_path,
                'type': 'initial_status'
            }
            output_queue.put(initial_status)
        except Exception as e:
            logging.error(f"Failed to send initial status: {e}")
        
        try:
            while self.is_running:
                try:
                    # Get data from input queue (with timeout)
                    data = input_queue.get(timeout=1.0)
                    
                    if data is None or data.get('command') == 'stop':
                        logging.info("Received stop command")
                        break
                    
                    if data.get('command') == 'predict':
                        # Process EEG data
                        eeg_data = data.get('eeg_data')
                        timestamp = data.get('timestamp', time.time())
                        
                        if eeg_data is None:
                            # Generate dummy data if none provided
                            eeg_data = self.generate_dummy_eeg_data()
                            # Reshape to (channels, time_samples)
                            eeg_data = eeg_data.T
                        
                        # Make prediction
                        probability, prediction = self.predict(eeg_data)
                        
                        # Send result to output queue
                        result = {
                            'timestamp': timestamp,
                            'probability': probability,
                            'prediction': prediction,
                            'stimulus_id': data.get('stimulus_id', self.prediction_counter),
                            'stimulus_name': data.get('stimulus_name', 'unknown'),
                            'counter': self.prediction_counter,
                            'type': 'prediction'
                        }
                        output_queue.put(result)
                        
                    elif data.get('command') == 'status':
                        # Send status information
                        status = {
                            'is_running': self.is_running,
                            'model_loaded': self.model is not None,
                            'prediction_counter': self.prediction_counter,
                            'model_path': self.model_path,
                            'type': 'status'
                        }
                        output_queue.put(status)
                
                except Exception as e:
                    if "timeout" not in str(e).lower():  # Don't log timeout errors
                        logging.error(f"Error in P300 process loop: {e}")
                        error_result = {
                            'error': str(e),
                            'timestamp': time.time(),
                            'type': 'error'
                        }
                        try:
                            output_queue.put(error_result)
                        except:
                            pass  # Queue might be closed
                    
        except KeyboardInterrupt:
            logging.info("P300V1 process interrupted")
        except Exception as e:
            logging.error(f"Fatal error in P300 process: {e}")
        finally:
            self.is_running = False
            logging.info("P300V1 process loop ended")
    
    def start(self, input_queue: Queue, output_queue: Queue):
        """Start the P300 model in multiprocessing mode."""
        self.process_loop(input_queue, output_queue)
    
    def stop(self):
        """Stop the processing loop."""
        self.is_running = False
        if self.input_queue:
            self.input_queue.put({'command': 'stop'})

class MIV3LinearDiscriminantAnalysisModel:
    """
    Motor Imagery LDA Model for multiprocessing with dummy data generation.
    Designed to run in a separate process and communicate via queues.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self._get_default_model_path()
        self.model = None
        self.is_running = False
        self.input_queue = None
        self.output_queue = None
        self.fs = 125  # Sampling rate
        self.mi_channels = [0, 1, 2, 3, 4, 5, 6]  # Standard MI channels
        self.epoch_duration = 2.5  # seconds
        self.epoch_samples = int(self.epoch_duration * self.fs)
        
        # For dummy data generation
        self.dummy_data_enabled = True
        self.prediction_counter = 0
        
        logging.info(f"MIV3LinearDiscriminantAnalysisModel initialized with model path: {self.model_path}")
    
    def _get_default_model_path(self) -> str:
        """Get the default path to the trained MI model."""
        current_dir = Path(__file__).parent
        model_paths = [
            # Use demo_fbcsp which has a proper manifest.json
            current_dir.parent / "models" / "mi_v3" / "cache" / "demo_fbcsp",
            current_dir.parent / "models" / "mi_v3" / "cache" / "r1-2-3_ch0-1-2-3-4-5-6_cue0_pre0.25_post0.75_fix2.5_fs125_bp8.0-30.0-o4_n501_n601_csp1-6",
            current_dir.parent / "models" / "mi_v3" / "cache",
        ]
        
        for path in model_paths:
            if path.exists():
                return str(path)
        
        # Return the expected path even if it doesn't exist yet
        return str(model_paths[0])
    
    def load_model(self) -> bool:
        """Load the trained MI model."""
        try:
            if os.path.exists(self.model_path) and FBcspDeployer is not None:
                self.model = FBcspDeployer(self.model_path)
                logging.info(f"Successfully loaded MI model from {self.model_path}")
                return True
            else:
                logging.warning(f"Model path not found or FBcspDeployer unavailable at {self.model_path}, will use dummy predictions")
                return False
        except Exception as e:
            logging.error(f"Failed to load MI model: {e}")
            return False
    
    def generate_dummy_eeg_data(self, n_samples: int = None, n_channels: int = 7) -> np.ndarray:
        """Generate dummy EEG data for motor imagery testing."""
        if n_samples is None:
            n_samples = self.epoch_samples
        
        # Generate realistic MI EEG-like data
        np.random.seed(self.prediction_counter)  # For reproducible dummy data
        
        # Base EEG signal with motor cortex activity patterns
        t = np.linspace(0, n_samples/self.fs, n_samples)
        dummy_data = np.zeros((n_samples, n_channels))
        
        for ch in range(n_channels):
            # Mu rhythm (8-12 Hz) - central for motor imagery
            mu = 8 * np.sin(2 * np.pi * 10 * t + np.random.random() * 2 * np.pi)
            
            # Beta rhythm (13-30 Hz) - motor cortex activity
            beta = 4 * np.sin(2 * np.pi * 20 * t + np.random.random() * 2 * np.pi)
            
            # Random noise
            noise = np.random.normal(0, 1.5, n_samples)
            
            # Combine components
            dummy_data[:, ch] = mu + beta + noise
            
            # Add motor imagery patterns (simulate right hand grasp vs rest)
            is_mi_trial = self.prediction_counter % 3 == 1  # Every 3rd trial is MI (33% MI, 67% rest)
            
            if is_mi_trial:  # Right hand motor imagery (grasp)
                # ERD (Event-Related Desynchronization) in mu/beta bands over motor cortex
                if ch in [2, 3, 4]:  # Central motor cortex channels (C3, Cz, C4 region)
                    # Simulate right-hand grasp: stronger ERD in contralateral (left) motor cortex
                    suppression_strength = -4 if ch == 2 else -2  # Stronger on left motor cortex (C3)
                    suppression = suppression_strength * np.exp(-0.5 * ((t - 1.0) / 0.5) ** 2)  # Peak at 1s
                    dummy_data[:, ch] += suppression
        
        return dummy_data
    
    def extract_features_from_epoch(self, epoch: np.ndarray) -> np.ndarray:
        """Extract MI features from a single epoch."""
        if epoch.shape[1] != len(self.mi_channels):
            logging.warning(f"Unexpected epoch shape: {epoch.shape}, expected: (samples, {len(self.mi_channels)})")
        
        try:
            if extract_features_per_channel is not None:
                # Use the actual MI feature extraction
                features = extract_features_per_channel(epoch, self.fs)
                return features.flatten()
            else:
                # Fallback feature extraction for MI
                return self._fallback_mi_features(epoch)
        except Exception as e:
            logging.warning(f"Feature extraction failed, using fallback: {e}")
            return self._fallback_mi_features(epoch)
    
    def _fallback_mi_features(self, epoch: np.ndarray) -> np.ndarray:
        """Fallback MI feature extraction when main extraction fails."""
        features = []
        
        # Extract features only from the first 6 channels to get exactly 24 features
        # (4 features × 6 channels = 24 features to match MI-V3 model expectation)
        n_channels_to_use = min(6, epoch.shape[1])
        
        for ch in range(n_channels_to_use):
            signal = epoch[:, ch]
            
            # Power spectral density features
            freqs = np.fft.fftfreq(len(signal), 1/self.fs)
            fft_vals = np.fft.fft(signal)
            power = np.abs(fft_vals) ** 2
            
            # Mu band power (8-12 Hz) - critical for motor imagery
            mu_idx = (freqs >= 8) & (freqs <= 12)
            mu_power = np.mean(power[mu_idx]) if np.any(mu_idx) else 0
            
            # Beta band power (13-30 Hz) - critical for motor imagery
            beta_idx = (freqs >= 13) & (freqs <= 30)
            beta_power = np.mean(power[beta_idx]) if np.any(beta_idx) else 0
            
            # Time domain features
            mean_val = np.mean(signal)
            std_val = np.std(signal)
            
            features.extend([mu_power, beta_power, mean_val, std_val])
        
        # Ensure exactly 24 features
        features_array = np.array(features)
        if len(features_array) < 24:
            # Pad with zeros if we have fewer features
            padding = np.zeros(24 - len(features_array))
            features_array = np.concatenate([features_array, padding])
        elif len(features_array) > 24:
            # Truncate if we have more features
            features_array = features_array[:24]
            
        return features_array
    
    def predict(self, eeg_data: np.ndarray) -> Tuple[float, int]:
        """
        Predict motor imagery class from EEG data.
        
        Args:
            eeg_data: EEG epoch data (samples x channels)
            
        Returns:
            Tuple of (confidence, predicted_class)
            predicted_class: 0 = left hand, 1 = right hand
        """
        self.prediction_counter += 1
        
        try:
            if self.model is not None:
                # Use the real MI model for prediction
                try:
                    predictions = self.model.predict_epochs([eeg_data], self.fs)
                    predicted_class = int(predictions[0])
                    
                    # Get confidence (simulate probability)
                    confidence = 0.7 + np.random.normal(0, 0.1)
                    confidence = np.clip(confidence, 0.5, 1.0)
                    
                    logging.debug(f"MI prediction: class={predicted_class}, confidence={confidence:.3f}")
                    return confidence, predicted_class
                    
                except Exception as e:
                    logging.warning(f"Model prediction failed, using dummy: {e}")
                    return self._generate_dummy_mi_prediction()
            else:
                # Use dummy predictions when model is not available
                return self._generate_dummy_mi_prediction()
                
        except Exception as e:
            logging.error(f"Error during MI prediction: {e}")
            return self._generate_dummy_mi_prediction()
    
    def _generate_dummy_mi_prediction(self) -> Tuple[float, int]:
        """Generate dummy MI predictions for testing."""
        # Create semi-realistic dummy predictions
        np.random.seed(self.prediction_counter)
        
        # Binary classification: REST (0) vs MI_GRASP (1) - right hand motor imagery only
        is_mi_trial = self.prediction_counter % 3 == 1  # Every 3rd trial is MI (33% MI, 67% rest)
        predicted_class = 1 if is_mi_trial else 0
        
        # Simulate varying confidence levels (rest is typically easier to classify)
        if predicted_class == 0:  # REST
            base_confidence = 0.75 + np.random.normal(0, 0.1)
        else:  # MI_GRASP (right hand)
            base_confidence = 0.65 + np.random.normal(0, 0.15)
        
        confidence = np.clip(base_confidence, 0.5, 0.95)
        
        class_name = "MI_GRASP" if predicted_class == 1 else "REST"
        logging.debug(f"Dummy MI prediction: class={predicted_class} ({class_name}), confidence={confidence:.3f}")
        return confidence, predicted_class
    
    def process_loop(self, input_queue: Queue, output_queue: Queue):
        """
        Main processing loop for multiprocessing.
        Continuously processes EEG data from input_queue and sends predictions to output_queue.
        """
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_running = True
        
        # Load the model in this process
        model_loaded = self.load_model()
        
        logging.info(f"MIV3 process started (model_loaded: {model_loaded})")
        
        # Send initial status
        try:
            initial_status = {
                'is_running': self.is_running,
                'model_loaded': self.model is not None,
                'prediction_counter': self.prediction_counter,
                'model_path': self.model_path,
                'type': 'initial_status'
            }
            output_queue.put(initial_status)
        except Exception as e:
            logging.error(f"Failed to send initial status: {e}")
        
        try:
            while self.is_running:
                try:
                    # Get data from input queue (with timeout)
                    data = input_queue.get(timeout=1.0)
                    
                    if data is None or data.get('command') == 'stop':
                        logging.info("Received stop command")
                        break
                    
                    if data.get('command') == 'predict':
                        # Process EEG data
                        eeg_data = data.get('eeg_data')
                        timestamp = data.get('timestamp', time.time())
                        
                        if eeg_data is None:
                            # Generate dummy data if none provided
                            eeg_data = self.generate_dummy_eeg_data()
                        
                        # Make prediction
                        confidence, predicted_class = self.predict(eeg_data)
                        
                        # Send result to output queue
                        result = {
                            'timestamp': timestamp,
                            'confidence': confidence,
                            'predicted_class': predicted_class,
                            'class_name': 'REST' if predicted_class == 0 else 'MI_GRASP',
                            'task_id': data.get('task_id', self.prediction_counter),
                            'counter': self.prediction_counter,
                            'type': 'prediction'
                        }
                        output_queue.put(result)
                        
                    elif data.get('command') == 'status':
                        # Send status information
                        status = {
                            'is_running': self.is_running,
                            'model_loaded': self.model is not None,
                            'prediction_counter': self.prediction_counter,
                            'model_path': self.model_path,
                            'type': 'status'
                        }
                        output_queue.put(status)
                
                except Exception as e:
                    if "timeout" not in str(e).lower():  # Don't log timeout errors
                        logging.error(f"Error in MI process loop: {e}")
                        error_result = {
                            'error': str(e),
                            'timestamp': time.time(),
                            'type': 'error'
                        }
                        try:
                            output_queue.put(error_result)
                        except:
                            pass  # Queue might be closed
                    
        except KeyboardInterrupt:
            logging.info("MIV3 process interrupted")
        except Exception as e:
            logging.error(f"Fatal error in MI process: {e}")
        finally:
            self.is_running = False
            logging.info("MIV3 process loop ended")
    
    def start(self, input_queue: Queue, output_queue: Queue):
        """Start the MI model in multiprocessing mode."""
        self.process_loop(input_queue, output_queue)
    
    def stop(self):
        """Stop the processing loop."""
        self.is_running = False
        if self.input_queue:
            self.input_queue.put({'command': 'stop'})