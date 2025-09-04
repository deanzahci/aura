from .eeg_manager import EEGDataManager
from .p300_runtime import P300V1RandomForestModel
from .mi_runtime import MIV3LinearDiscriminantAnalysisModel

from multiprocessing import Process, Queue
import threading
import time
import logging
from typing import Optional, Dict, Any


class BCIMultiprocessingManager:
	"""Controller to run EEG acquisition and two models in separate processes."""

	def __init__(self, eeg_config: Optional[Dict[str, Any]] = None):
		self.eeg_config = eeg_config or {}
		self.eeg_data_manager: Optional[EEGDataManager] = None
		self.p300_process: Optional[Process] = None
		self.mi_process: Optional[Process] = None
		self.p300_input_queue: Optional[Queue] = None
		self.p300_output_queue: Optional[Queue] = None
		self.mi_input_queue: Optional[Queue] = None
		self.mi_output_queue: Optional[Queue] = None
		self.is_running = False
		self.result_callbacks = []
		self.monitoring_thread: Optional[threading.Thread] = None
		self.current_stimulus_rect = None  # Track current stimulus from P300Manager
		
		# Enhanced stimulus tracking for timestamp validation
		self.stimulus_history = []  # List of (timestamp, stimulus_rect) tuples
		self.max_stimulus_history = 100  # Keep last 100 stimulus changes
		
		# logging.info("BCIMultiprocessingManager initialized")

	def add_result_callback(self, callback):
		self.result_callbacks.append(callback)

	def set_current_stimulus(self, stimulus_rect: int):
		"""Called by P300Manager to notify about current stimulus."""
		timestamp = time.time()
		self.current_stimulus_rect = stimulus_rect
		
		# Enhanced stimulus tracking with timestamp
		self.stimulus_history.append((timestamp, stimulus_rect))
		if len(self.stimulus_history) > self.max_stimulus_history:
			self.stimulus_history = self.stimulus_history[-self.max_stimulus_history:]
		
		# logging.info(f"BCIManager: Stimulus changed to {stimulus_rect} at {timestamp:.6f}")
		# print(f"🔍 [BCIManager] set_current_stimulus: rect={stimulus_rect}, timestamp={timestamp:.6f}")
		# print(f"🔍 [BCIManager] Stimulus history size: {len(self.stimulus_history)}")
	
	def get_stimulus_at_timestamp(self, target_timestamp: float, tolerance: float = 2.0) -> Optional[int]:
		"""Get the stimulus that was active at a specific timestamp with tolerance."""
		if not self.stimulus_history:
			return None
		
		# Find the most recent stimulus change before or at the target timestamp
		best_match = None
		for timestamp, stimulus_rect in reversed(self.stimulus_history):
			if timestamp <= target_timestamp + tolerance:
				# Check if this stimulus was still active at target time
				# (find the next stimulus change after this one)
				next_stimulus_time = None
				for next_ts, _ in self.stimulus_history:
					if next_ts > timestamp:
						next_stimulus_time = next_ts
						break
				
				# If no next stimulus or target is before next stimulus change
				if next_stimulus_time is None or target_timestamp < next_stimulus_time:
					best_match = stimulus_rect
					break
		
		# logging.debug(f"get_stimulus_at_timestamp({target_timestamp:.6f}, tol={tolerance}) -> {best_match}")
		return best_match

	def start(self) -> bool:
		try:
			# logging.info("Starting BCI multiprocessing manager...")
			# Create queues for models
			self.p300_input_queue = Queue()
			self.p300_output_queue = Queue()
			self.mi_input_queue = Queue()
			self.mi_output_queue = Queue()

			# Import wrappers
			from .model_process_wrappers import run_p300_model_process, run_mi_model_process

			# Start model processes first (we'll start EEG after P300 reports ready)
			# Start model processes as daemonic so they exit when the main process exits
			self.p300_process = Process(target=run_p300_model_process, args=(None, self.p300_input_queue, self.p300_output_queue), daemon=True)
			self.mi_process = Process(target=run_mi_model_process, args=(None, self.mi_input_queue, self.mi_output_queue), daemon=True)
			self.p300_process.start()
			self.mi_process.start()

			# Start monitoring thread which will wait for model 'ready' and then start EEG
			self.is_running = True
			self.monitoring_thread = threading.Thread(target=self._monitor_results, daemon=True)
			self.monitoring_thread.start()

			# logging.info("BCI manager started")
			return True
		except Exception as e:
			# logging.error(f"Failed to start BCI manager: {e}")
			self.stop()
			return False

	def _monitor_results(self):
		# logging.info("BCI result monitoring thread started")
		last_p300 = 0
		last_mi = 0
		p300_interval = 0.5
		mi_interval = 1.0

		# Wait for P300 model to report ready, then start EEG acquisition
		p300_ready = False
		ready_wait_start = time.time()
		ready_timeout = 10.0  # seconds

		while self.is_running:
			try:
				# Check model output queue for status messages (non-blocking)
				try:
					if self.p300_output_queue and not self.p300_output_queue.empty():
						msg = self.p300_output_queue.get_nowait()
						# Forward model messages to handlers
						msg['model'] = 'P300'
						self._handle_result(msg)
						# Detect ready status
						if not p300_ready and msg.get('type') == 'status' and 'ready' in msg.get('message', '').lower():
							p300_ready = True
							# logging.info("Detected P300 model ready signal")
				except Exception:
					pass

				# If P300 ready and EEG not started, start EEG acquisition
				if p300_ready and (not self.eeg_data_manager or not self.eeg_data_manager.is_running):
					# logging.info("Starting EEG acquisition after P300 ready")
					self.eeg_data_manager = EEGDataManager(self.eeg_config)
					if not self.eeg_data_manager.start_eeg_acquisition():
						# logging.error("Failed to start EEG acquisition after P300 ready")
						# we continue running; EEG may be started later manually
						pass

				# Once P300 ready handling is done, enter the regular prediction loop
				if p300_ready:
					now = time.time()
					if now - last_p300 >= p300_interval:
						eeg_data_with_timestamp = self.eeg_data_manager.get_latest_epoch_for_p300() if self.eeg_data_manager else None
						if eeg_data_with_timestamp is not None and self.p300_input_queue:
							# Extract EEG data and its timestamp
							if isinstance(eeg_data_with_timestamp, dict):
								eeg_data = eeg_data_with_timestamp.get('data')
								data_timestamp = eeg_data_with_timestamp.get('timestamp', now)
							else:
								# Fallback for old format
								eeg_data = eeg_data_with_timestamp
								data_timestamp = now
								
							predict_cmd = {
								'command': 'predict', 
								'eeg_data': eeg_data,
								'data_timestamp': data_timestamp,    # When EEG data was recorded
								'timestamp': now,                    # When prediction was requested
								'stimulus_rect': self.current_stimulus_rect
							}
							self.p300_input_queue.put(predict_cmd)
							last_p300 = now

					if now - last_mi >= mi_interval:
						eeg = self.eeg_data_manager.get_latest_epoch_for_mi() if self.eeg_data_manager else None
						if eeg is not None and self.mi_input_queue:
							self.mi_input_queue.put({'command': 'predict', 'eeg_data': eeg, 'timestamp': now})
							last_mi = now

					# consume any MI outputs
					try:
						if self.mi_output_queue and not self.mi_output_queue.empty():
							res = self.mi_output_queue.get_nowait()
							res['model'] = 'MI'
							self._handle_result(res)
					except Exception:
						pass

					time.sleep(0.01)
				else:
					# Not ready yet: check timeout
					if time.time() - ready_wait_start > ready_timeout:
						# logging.warning("P300 model did not report ready within timeout; EEG not started")
						# Continue to loop but will not attempt to start EEG until a ready message appears
						time.sleep(0.1)
			except Exception as e:
				# logging.error(f"Error in BCI monitoring: {e}")
				time.sleep(0.1)

	def _handle_result(self, result: Dict[str, Any]):
		# enrich timestamp
		if 'timestamp' not in result:
			result['timestamp'] = time.time()
		
		# Enhanced P300 result validation and stimulus verification
		if result.get('model') == 'P300' and result.get('type') == 'prediction':
			result_timestamp = result.get('timestamp', time.time())
			data_timestamp = result.get('data_timestamp', result_timestamp)
			reported_stimulus = result.get('detected_rect', result.get('stimulus_name'))
			
			# Cross-validate stimulus using timestamp history
			expected_stimulus = self.get_stimulus_at_timestamp(data_timestamp)
			
			# print(f"🔍 [BCIManager] P300 result validation:")
			# print(f"🔍 [BCIManager]   result_timestamp={result_timestamp:.6f}")
			# print(f"🔍 [BCIManager]   data_timestamp={data_timestamp:.6f}")
			# print(f"🔍 [BCIManager]   reported_stimulus={reported_stimulus}")
			# print(f"🔍 [BCIManager]   expected_stimulus={expected_stimulus}")
			# print(f"🔍 [BCIManager]   current_stimulus_rect={self.current_stimulus_rect}")
			
			# Validation logic
			stimulus_valid = True
			validation_reason = "OK"
			
			if reported_stimulus is None:
				stimulus_valid = False
				validation_reason = "No stimulus reported"
			elif expected_stimulus is not None and reported_stimulus != expected_stimulus:
				# Allow some tolerance for timing mismatches
				time_diff = abs(result_timestamp - data_timestamp)
				if time_diff > 3.0:  # If time difference is large, be more lenient
					# logging.warning(f"Large timestamp difference ({time_diff:.3f}s), accepting stimulus mismatch")
					pass
				else:
					stimulus_valid = False
					validation_reason = f"Stimulus mismatch: reported={reported_stimulus}, expected={expected_stimulus}"
			
			# Add validation info to result
			result['stimulus_validation'] = {
				'valid': stimulus_valid,
				'reason': validation_reason,
				'reported_stimulus': reported_stimulus,
				'expected_stimulus': expected_stimulus,
				'timestamp_diff': result_timestamp - data_timestamp
			}
			
			if not stimulus_valid:
				pass
				# print(f"🚨 [BCIManager] ❌ Stimulus validation failed: {validation_reason}")
				# logging.warning(f"P300 stimulus validation failed: {validation_reason}")
			else:
				pass
				# print(f"✅ [BCIManager] Stimulus validation passed")
		
		for cb in self.result_callbacks:
			try:
				cb(result)
			except Exception as e:
				pass
				# logging.error(f"Result callback error: {e}")

	def stop(self):
		# logging.info("Stopping BCI manager...")
		self.is_running = False
		if self.p300_input_queue:
			try:
				self.p300_input_queue.put({'command': 'stop'})
			except Exception:
				pass
		if self.mi_input_queue:
			try:
				self.mi_input_queue.put({'command': 'stop'})
			except Exception:
				pass

		if self.p300_process and self.p300_process.is_alive():
			self.p300_process.join(timeout=5.0)
			if self.p300_process.is_alive():
				self.p300_process.terminate()

		if self.mi_process and self.mi_process.is_alive():
			self.mi_process.join(timeout=5.0)
			if self.mi_process.is_alive():
				self.mi_process.terminate()

		if self.eeg_data_manager:
			self.eeg_data_manager.stop_eeg_acquisition()

		if self.monitoring_thread and self.monitoring_thread.is_alive():
			self.monitoring_thread.join(timeout=2.0)

		# logging.info("BCI manager stopped")

	def get_system_status(self) -> Dict[str, Any]:
		return {
			'is_running': self.is_running,
			'p300_process_alive': self.p300_process.is_alive() if self.p300_process else False,
			'mi_process_alive': self.mi_process.is_alive() if self.mi_process else False,
			'monitoring_thread_alive': self.monitoring_thread.is_alive() if self.monitoring_thread else False,
			'eeg_status': self.eeg_data_manager.get_status() if self.eeg_data_manager else {},
		}


def example_result_callback(result: Dict[str, Any]):
	model = result.get('model', 'Unknown')
	if result.get('type') == 'prediction':
		if model == 'P300':
			prob = result.get('probability', 0)
			pred = result.get('prediction', 0)
			stimulus = result.get('stimulus_name', 'unknown')
			# print(f"🧠 P300: {stimulus} -> {prob:.3f} ({'TARGET' if pred else 'NON-TARGET'})")
		else:
			conf = result.get('confidence', 0)
			class_name = result.get('class_name', 'unknown')
			# print(f"✋ MI: {class_name} (confidence: {conf:.3f})")
	else:
		pass
		# print(f"STATUS/OTHER: {result}")


__all__ = ["EEGDataManager", "P300V1RandomForestModel", "MIV3LinearDiscriminantAnalysisModel", "BCIMultiprocessingManager", "example_result_callback"]
