import time
import logging
import numpy as np
from multiprocessing import Process, Queue
from typing import Optional, Dict, Any
from pathlib import Path
import sys

try:
    from ..eeg.acquire_eeg import EEGDataAcquisition
    EEG_ACQUISITION_AVAILABLE = True
except Exception:
    try:
        import acquire_eeg  # type: ignore
        EEGDataAcquisition = acquire_eeg.EEGDataAcquisition  # type: ignore
        EEG_ACQUISITION_AVAILABLE = True
    except Exception:
        # logging.warning("Could not import EEGDataAcquisition")
        EEG_ACQUISITION_AVAILABLE = False

class EEGDataManager:
    """Manages EEG acquisition in its own process and provides latest epochs."""
    def __init__(self, eeg_config: Optional[Dict[str, Any]] = None):
        self.eeg_config = eeg_config or {
            'CHANNEL_COUNT': 16,  # Updated to 16 for full channel acquisition
            'SAMPLE_RATE': 125,
            'WINDOW_SIZE': 625,
            'OVERLAP': 0.5,
            'BUFFER_SIZE': 1000,
            'QUEUE_SIZE': 50,
            'USE_SYNTHETIC': True,
        }
        
        # Print data source intention
        if self.eeg_config.get('USE_SYNTHETIC', False):
            # print("⚙️  CONFIG: EEG Manager configured for SYNTHETIC data")
        else:
            # print("⚙️  CONFIG: EEG Manager configured to attempt OpenBCI connection")
            
        self.eeg_process: Optional[Process] = None
        self.eeg_input_queue: Optional[Queue] = None
        self.eeg_output_queue: Optional[Queue] = None
        self.latest_epoch = None
        self.is_running = False
        self.max_epoch_age = 5.0
        # logging.info("EEGDataManager initialized")

    def start_eeg_acquisition(self):
        from ..eeg.eeg_process_wrapper import run_eeg_acquisition_process
        try:
            # print("🚀 STARTING: EEG Data Manager initialization...")
            # print(f"📊 CONFIG: {self.eeg_config}")
            self.eeg_input_queue = Queue()
            self.eeg_output_queue = Queue()
            self.eeg_process = Process(
                target=run_eeg_acquisition_process,
                args=(self.eeg_config, self.eeg_input_queue, self.eeg_output_queue)
            )
            self.eeg_process.start()
            # Do not accept synthetic data: require the child to report acquisition_started
            # Wait for a short timeout for the acquisition to report success
            wait_deadline = time.time() + 12.0
            started = False
            reason = None
            while time.time() < wait_deadline:
                try:
                    if self.eeg_output_queue and not self.eeg_output_queue.empty():
                        msg = self.eeg_output_queue.get_nowait()
                        # Look for explicit acquisition_started or failed/status messages
                        try:
                            mtype = msg.get('type')
                        except Exception:
                            mtype = None
                        if mtype == 'status':
                            status = msg.get('status')
                            # Some wrappers send 'acquisition_started' with data
                            if status == 'acquisition_started' or status == 'initialized':
                                # If 'initialized' we still need to wait for 'acquisition_started'
                                if status == 'acquisition_started':
                                    started = True
                                    break
                            if status == 'failed' or status == 'error':
                                reason = msg.get('data') or msg.get('error') or status
                                break
                        # Some debug messages may include phase info
                        data = msg.get('data') if isinstance(msg, dict) else None
                        if data and isinstance(data, dict):
                            phase = data.get('phase')
                            if phase == 'acquisition_start_method':
                                # keep waiting for acquisition_started
                                pass
                except Exception:
                    pass
                time.sleep(0.1)

            if not started:
                # logging.error(f"EEG acquisition did not report started (reason={reason}); terminating EEG process")
                # Stop child process if still alive
                try:
                    if self.eeg_input_queue:
                        self.eeg_input_queue.put({'command': 'stop'})
                except Exception:
                    pass
                try:
                    if self.eeg_process and self.eeg_process.is_alive():
                        self.eeg_process.join(timeout=1.0)
                        if self.eeg_process.is_alive():
                            self.eeg_process.terminate()
                except Exception:
                    pass
                self.is_running = False
                return False

            # If we reach here, acquisition started successfully (real hardware)
            self.is_running = True
            # print("✅ SUCCESS: EEG acquisition process started and reported acquisition_started")
            # logging.info("EEG acquisition process started successfully (hardware confirmed)")
            return True
        except Exception as e:
            # print(f"❌ ERROR: Failed to start EEG acquisition - {e}")
            # logging.error(f"Failed to start EEG acquisition: {e}")
            return False

    def get_latest_data(self):
        if not self.eeg_output_queue:
            return None
        latest = None
        epoch_count = 0
        try:
            while not self.eeg_output_queue.empty():
                msg = self.eeg_output_queue.get_nowait()
                if msg.get('type') == 'epoch':
                    latest = msg.get('epoch')
                    epoch_count += 1
                    self.latest_epoch = {**latest, 'received_time': time.time()}
        except Exception:
            pass
        return latest

    def _ensure_fresh(self):
        self.get_latest_data()
        if not self.latest_epoch:
            return False
        age = time.time() - self.latest_epoch['received_time']
        return age < self.max_epoch_age

    def get_latest_epoch_for_p300(self):
        import numpy as np
        if not self._ensure_fresh():
            return None
        data = self.latest_epoch.get('data')
        if data is None:
            return None
        # Original data shape: (samples, channels); transpose to (channels, samples)
        eeg = data.T
        # Do not truncate channels here; let the P300 runtime select the manifest channels.
        # Light temporal downsample only if extremely long (keep last ~0.8s window at current sample_rate).
        sample_rate = self.latest_epoch.get('sample_rate', 250)
        desired_samples = int(0.8 * sample_rate)
        if eeg.shape[1] > desired_samples and desired_samples > 0:
            eeg = eeg[:, -desired_samples:]
        return eeg

    def get_latest_epoch_for_mi(self):
        import numpy as np
        if not self._ensure_fresh():
            return None
        data = self.latest_epoch.get('data')
        if data is None:
            return None
        eeg = data
        if eeg.shape[1] >= 7:
            eeg = eeg[:, :7]
        else:
            pad = np.zeros((eeg.shape[0], 7))
            pad[:, :eeg.shape[1]] = eeg
            eeg = pad
        target_samples = 312
        if eeg.shape[0] != target_samples:
            if eeg.shape[0] > target_samples:
                step = eeg.shape[0] // target_samples
                eeg = eeg[::step, :][:target_samples, :]
            else:
                padding = np.zeros((target_samples - eeg.shape[0], eeg.shape[1]))
                eeg = np.concatenate([eeg, padding], axis=0)
        return eeg

    def stop_eeg_acquisition(self):
        # logging.info("Stopping EEG data acquisition...")
        self.is_running = False
        if self.eeg_input_queue:
            try:
                self.eeg_input_queue.put({'command': 'stop'})
            except Exception:
                pass
        if self.eeg_process and self.eeg_process.is_alive():
            self.eeg_process.join(timeout=5.0)
            if self.eeg_process.is_alive():
                self.eeg_process.terminate()
                self.eeg_process.join()
        # logging.info("EEG data acquisition stopped")

    def get_status(self):
        age = None
        if self.latest_epoch:
            age = time.time() - self.latest_epoch['received_time']
        return {
            'is_running': self.is_running,
            'eeg_process_alive': self.eeg_process.is_alive() if self.eeg_process else False,
            'latest_epoch_age': age,
            'has_fresh_data': age is not None and age < self.max_epoch_age if age is not None else False,
        }
