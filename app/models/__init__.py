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
		logging.info("BCIMultiprocessingManager initialized")

	def add_result_callback(self, callback):
		self.result_callbacks.append(callback)

	def start(self) -> bool:
		try:
			print("🧠 STARTING: BCI Multiprocessing Manager...")
			logging.info("Starting BCI multiprocessing manager...")

			# Start EEG acquisition manager
			print("📡 INIT: Starting EEG Data Manager...")
			self.eeg_data_manager = EEGDataManager(self.eeg_config)
			if not self.eeg_data_manager.start_eeg_acquisition():
				print("❌ FAILED: Could not start EEG acquisition")
				logging.error("Failed to start EEG acquisition")
				return False

			# Create queues for models
			self.p300_input_queue = Queue()
			self.p300_output_queue = Queue()
			self.mi_input_queue = Queue()
			self.mi_output_queue = Queue()

			# Import wrappers
			from .model_process_wrappers import run_p300_model_process, run_mi_model_process

			# Start model processes
			print("🎯 STARTING: P300 and MI model processes...")
			self.p300_process = Process(target=run_p300_model_process, args=(None, self.p300_input_queue, self.p300_output_queue))
			self.mi_process = Process(target=run_mi_model_process, args=(None, self.mi_input_queue, self.mi_output_queue))
			self.p300_process.start()
			self.mi_process.start()

			# Start monitoring thread
			self.is_running = True
			self.monitoring_thread = threading.Thread(target=self._monitor_results, daemon=True)
			self.monitoring_thread.start()

			print("✅ SUCCESS: BCI manager fully operational")
			print("=" * 60)
			logging.info("BCI manager started")
			return True
		except Exception as e:
			print(f"❌ CRITICAL ERROR: Failed to start BCI manager - {e}")
			logging.error(f"Failed to start BCI manager: {e}")
			self.stop()
			return False

	def _monitor_results(self):
		logging.info("BCI result monitoring thread started")
		last_p300 = 0
		last_mi = 0
		p300_interval = 0.5
		mi_interval = 1.0

		while self.is_running:
			try:
				now = time.time()
				if now - last_p300 >= p300_interval:
					eeg = self.eeg_data_manager.get_latest_epoch_for_p300() if self.eeg_data_manager else None
					if eeg is not None and self.p300_input_queue:
						self.p300_input_queue.put({'command': 'predict', 'eeg_data': eeg, 'timestamp': now})
						last_p300 = now

				if now - last_mi >= mi_interval:
					eeg = self.eeg_data_manager.get_latest_epoch_for_mi() if self.eeg_data_manager else None
					if eeg is not None and self.mi_input_queue:
						self.mi_input_queue.put({'command': 'predict', 'eeg_data': eeg, 'timestamp': now})
						last_mi = now

				# consume outputs
				try:
					if self.p300_output_queue and not self.p300_output_queue.empty():
						res = self.p300_output_queue.get_nowait()
						res['model'] = 'P300'
						self._handle_result(res)
				except Exception:
					pass

				try:
					if self.mi_output_queue and not self.mi_output_queue.empty():
						res = self.mi_output_queue.get_nowait()
						res['model'] = 'MI'
						self._handle_result(res)
				except Exception:
					pass

				time.sleep(0.01)
			except Exception as e:
				logging.error(f"Error in BCI monitoring: {e}")
				time.sleep(0.1)

	def _handle_result(self, result: Dict[str, Any]):
		# enrich timestamp
		if 'timestamp' not in result:
			result['timestamp'] = time.time()
		for cb in self.result_callbacks:
			try:
				cb(result)
			except Exception as e:
				logging.error(f"Result callback error: {e}")

	def stop(self):
		logging.info("Stopping BCI manager...")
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

		logging.info("BCI manager stopped")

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
			data_source = "🔌 OpenBCI" if hasattr(result, '_from_openbci') else "🎲 SYNTHETIC"
			print(f"🧠 P300 [{data_source}]: {stimulus} -> {prob:.3f} ({'TARGET' if pred else 'NON-TARGET'})")
		else:
			conf = result.get('confidence', 0)
			class_name = result.get('class_name', 'unknown')
			data_source = "🔌 OpenBCI" if hasattr(result, '_from_openbci') else "🎲 SYNTHETIC"
			print(f"✋ MI [{data_source}]: {class_name} (confidence: {conf:.3f})")
	else:
		print(f"STATUS/OTHER: {result}")


__all__ = ["EEGDataManager", "P300V1RandomForestModel", "MIV3LinearDiscriminantAnalysisModel", "BCIMultiprocessingManager", "example_result_callback"]
