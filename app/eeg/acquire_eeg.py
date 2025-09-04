#!/usr/bin/env python3
"""
EEG Data Acquisition System for AURA Project

This module provides a multiprocessing-compatible EEG data acquisition class
that can interface with OpenBCI Cyton or generate synthetic EEG data for testing.
The class is designed to run in a separate process and communicate via multiprocessing Queues.
"""

import numpy as np
import threading
import queue
import time
import random
import logging
from typing import Optional, Dict, Any, Tuple
from multiprocessing import Queue, Process
from pathlib import Path
import sys
import os

# Add parent directory to Python path to import config if available
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

# Lightweight import debug (can be removed later)
# print("[EEG DEBUG] Module app.eeg.acquire_eeg imported", flush=True)

try:
	from pyOpenBCI import OpenBCICyton
	OPENBCI_AVAILABLE = True
except ImportError:
	# logging.warning("pyOpenBCI not available, will use synthetic data generation")
	OPENBCI_AVAILABLE = False

# Configuration constants

DEFAULT_CONFIG = {
	# NOTE: do not hardcode a single device path. Prefer auto-detection or
	# environment override (OPENBCI_PORT). If left as None the code will
	# attempt to auto-detect a suitable /dev/cu.* or /dev/tty.* device.
	'PORT': None,
	'CHANNEL_COUNT': 16,      # Number of EEG channels
	'SAMPLE_RATE': 125,      # Hz - OpenBCI Cyton default
	'WINDOW_SIZE': 625,      # Samples per epoch (2.5 seconds at 250 Hz)
	'OVERLAP': 0.5,          # 50% overlap between windows
	'BUFFER_SIZE': 1000,     # Maximum buffer size
	'QUEUE_SIZE': 50,        # Maximum queue size
}

# Scale factor for OpenBCI Cyton (µV/count)
SCALE_FACTOR = (4500000) / 24 / (2 ** 23 - 1)


def auto_detect_openbci_port(prefer_cu: bool = True) -> Optional[str]:
	"""Try to auto-detect an OpenBCI / serial port.

	Strategy:
	- honor the OPENBCI_PORT environment variable if set
	- use pyserial (serial.tools.list_ports) if available to enumerate ports
	- prefer /dev/cu.* on macOS where applicable
	- heuristics: match 'usbserial' in device name, 'OpenBCI'/'USB Serial' in description,
	  or common USB-serial chip identifiers in hwid (FTDI, CP210, CH340)

	Returns a device path string or None if detection failed.
	"""
	# 1) explicit environment override
	env_port = os.getenv('OPENBCI_PORT')
	if env_port:
		# logging.info(f"OPENBCI_PORT env var set, using {env_port}")
		return env_port

	# 2) try to enumerate with pyserial
	try:
		from serial.tools import list_ports
	except Exception:
		# logging.debug("pyserial not available for port auto-detection")
		return None

	ports = list(list_ports.comports())
	if not ports:
		# logging.debug("No serial ports found during auto-detection")
		return None

	candidates = []
	excluded_ports = ['/dev/cu.debug-console', '/dev/cu.Bluetooth-Incoming-Port']  # Exclude known non-OpenBCI ports
	
	for p in ports:
		device = p.device
		desc = (p.description or "")
		hwid = (p.hwid or "")

		# Skip obviously non-OpenBCI ports
		if device in excluded_ports:
			# logging.debug(f"Skipping excluded port: {device}")
			continue

		# prefer cu.* devices on macOS (less likely to be claimed by modem layer)
		if prefer_cu and device.startswith('/dev/tty.'):
			device_cu = device.replace('/dev/tty.', '/dev/cu.')
		else:
			device_cu = device

		# heuristics for likely OpenBCI / USB-serial devices
		if ('usbserial' in device.lower()) or ('openbci' in desc.lower()) or ('usb serial' in desc.lower()) or \
			('ftdi' in hwid.lower()) or ('cp210' in hwid.lower()) or ('ch340' in hwid.lower()):
			candidates.append(device_cu)

	# If we found heuristic matches, return the first
	if candidates:
		# logging.info(f"Auto-detected OpenBCI candidate ports: {candidates}")
		return candidates[0]

	# More restrictive fallback: only use ports that look like real USB serial devices
	for p in ports:
		if (p.device.startswith('/dev/cu.') and 
		    p.device not in excluded_ports and
		    ('usbserial' in p.device.lower() or 'usbmodem' in p.device.lower())):
			# logging.info(f"Falling back to USB serial port: {p.device}")
			return p.device

	# If no USB serial devices found, return None instead of debug-console
	# logging.warning("No suitable OpenBCI ports found. Please connect OpenBCI device.")
	return None


class EEGDataAcquisition:
	"""EEG Data Acquisition class designed for multiprocessing.
    
	This class handles:
	- Real-time EEG data acquisition from OpenBCI Cyton
	- Synthetic EEG data generation for testing
	- Data epoching and windowing
	- Communication via multiprocessing queues
	- Thread-safe buffer management
	"""
    
	def __init__(self, config: Optional[Dict[str, Any]] = None):
		"""
		Initialize the EEG Data Acquisition system.
        
		Args:
			config: Configuration dictionary with acquisition parameters
		"""
		# Load configuration
		self.config = {**DEFAULT_CONFIG}
		if config:
			self.config.update(config)
        
		# Extract frequently used config values
		# If PORT is None, attempt automatic detection or environment override
		configured_port = self.config.get('PORT')
		if not configured_port:
			auto_port = auto_detect_openbci_port()
			if auto_port:
				self.port = auto_port
				self.config['PORT'] = auto_port
				# logging.info(f"Auto-detected OpenBCI port: {self.port}")
			else:
				self.port = None
				# logging.error("No real OpenBCI device found. Please connect OpenBCI hardware and try again.")
		else:
			self.port = configured_port
		self.channel_count = self.config['CHANNEL_COUNT']
		self.sample_rate = self.config['SAMPLE_RATE']
		self.window_size = self.config['WINDOW_SIZE']
		self.overlap = self.config['OVERLAP']
		self.buffer_size = self.config['BUFFER_SIZE']
        
		# Internal state
		self.buffer = []  # Thread-safe buffer for (timestamp, data_array) tuples
		self.buffer_lock = threading.Lock()
		self.is_running = False
		self.board = None
        
		# Communication queues (will be set when starting process)
		self.input_queue = None
		self.output_queue = None
		self.epoch_queue = None  # Internal queue for epoched data
        
		# Threading components
		self.acquisition_thread = None
		self.epoching_thread = None
        
		# logging.info(f"EEGDataAcquisition initialized with config: {self.config}")
		# Debug counters
		self._debug_sample_count = 0
		self._debug_epoch_count = 0
		# print("[EEG DEBUG] EEGDataAcquisition __init__ called. Mode will be auto-detected (OpenBCI vs synthetic).")
    
	def start(self, input_queue: Queue, output_queue: Queue):
		"""
		Start the EEG data acquisition process.
        
		Args:
			input_queue: Queue for receiving commands
			output_queue: Queue for sending status and epoched data
		"""
		# print("[EEG DEBUG] start() called on EEGDataAcquisition", flush=True)
		self.input_queue = input_queue
		self.output_queue = output_queue
		self.epoch_queue = queue.Queue(maxsize=self.config['QUEUE_SIZE'])
		# Proactively notify parent via output queue (in case stdout suppressed)
		try:
			self.output_queue.put_nowait({'type':'status','status':'debug','timestamp':time.time(),'data':{'phase':'acquisition_start_method'}})
		except Exception:
			pass
        
		# logging.info("Starting EEG Data Acquisition process...")
        
		# Send initial status
		self._send_status("initialized", {"config": self.config})
        
		# Start data acquisition (this will attempt to connect to OpenBCI)
		self._start_acquisition()

		# If acquisition failed (no board / pyOpenBCI unavailable), do not start synthetic
		if not self.is_running or self.board is None:
			# _start_acquisition has already sent a 'failed' status when appropriate
			# print("[EEG DEBUG] Acquisition not started (OpenBCI unavailable or connection failed). Exiting start().", flush=True)
			return

		# Start epoching thread only when OpenBCI is connected
		self._start_epoching()

		# Main process loop
		self._process_loop()

	def _start_acquisition(self):
		"""Start the data acquisition thread."""
		# We require the OpenBCI SDK to be present. If it's not available, report failure and stop.
		self.is_running = False

		if not OPENBCI_AVAILABLE:
			# logging.error("pyOpenBCI SDK not available; cannot start OpenBCI acquisition")
			self._send_status("failed", {"reason": "pyOpenBCI_not_available"})
			# print("[EEG DEBUG] pyOpenBCI not available; acquisition failed.", flush=True)
			return

		# Attempt to connect to OpenBCI for up to N seconds before giving up
		connect_timeout = 10.0
		deadline = time.time() + connect_timeout
		while time.time() < deadline:
			self.board = self._try_connect_openbci()
			if self.board is not None:
				break
			# Sleep briefly before retrying
			time.sleep(0.5)

		if self.board is None:
			# logging.error(f"Failed to connect to OpenBCI within {connect_timeout} seconds")
			self._send_status("failed", {"reason": "openbci_connect_timeout"})
			# print(f"[EEG DEBUG] Failed to connect to OpenBCI within {connect_timeout}s. No synthetic fallback.", flush=True)
			self.is_running = False
			return

		# Real OpenBCI acquisition
		self.is_running = True
		# logging.info("Starting OpenBCI data acquisition thread")
		# print("[EEG DEBUG] Using OpenBCI hardware path (board connected). Starting acquisition thread.", flush=True)
		self.acquisition_thread = threading.Thread(
			target=self._openbci_acquisition_thread,
			daemon=True
		)
		self.acquisition_thread.start()
		self._send_status("acquisition_started", {"mode": "openbci"})
		# print("[EEG DEBUG] Acquisition thread launched.", flush=True)

	def _start_epoching(self):
		"""Start the epoching thread."""
		# logging.info("Starting epoching thread")
		self.epoching_thread = threading.Thread(
			target=self._epoching_thread, 
			daemon=True
		)
		self.epoching_thread.start()
		self._send_status("epoching_started", {})
		# print("[EEG DEBUG] Epoching thread launched.", flush=True)

	def _try_connect_openbci(self) -> Optional[Any]:
		"""
		Attempt to connect to OpenBCI Cyton.
        
		Returns:
			OpenBCI board object or None if connection failed
		"""
		try:
			# Enable Daisy module if more than 8 channels requested
			use_daisy = self.channel_count > 8
			# logging.info(f"Attempting to connect to OpenBCI on port {self.port} (daisy={use_daisy}, channels={self.channel_count})")
			board = OpenBCICyton(port=self.port, daisy=use_daisy)
			# logging.info(f"OpenBCI Cyton connected successfully! (16-channel mode: {use_daisy})")
			return board
		except Exception as e:
			# logging.warning(f"Failed to connect to OpenBCI: {e}")
			return None

	def _openbci_acquisition_thread(self):
		"""Thread function for real OpenBCI data acquisition."""
		try:
			# logging.info("Starting OpenBCI data stream...")
			# print("[EEG DEBUG] _openbci_acquisition_thread started: initiating board.start_stream().")
			self.board.start_stream(self._openbci_callback)
		except Exception as e:
			# logging.error(f"OpenBCI acquisition error: {e}")
			self._send_status("error", {"message": str(e)})

	def _openbci_callback(self, sample):
		"""Callback function for OpenBCI data samples."""
		if not self.is_running:
			return
        
		# Convert raw data to microvolts
		scaled_data = np.array(sample.channels_data[:self.channel_count]) * SCALE_FACTOR
		timestamp = time.time()
        
		# Add to buffer thread-safely
		with self.buffer_lock:
			self.buffer.append((timestamp, scaled_data))
			# Maintain buffer size
			if len(self.buffer) > self.buffer_size:
				self.buffer.pop(0)
		self._debug_sample_count += 1
		if self._debug_sample_count <= 3 or self._debug_sample_count % 250 == 0:
      pass
			# print(f"[EEG DEBUG] OpenBCI sample #{self._debug_sample_count} ts={timestamp:.3f} first3={scaled_data[:3]} ...")

	def _synthetic_acquisition_thread(self):
		"""Thread function for synthetic EEG data generation."""
		# logging.info("Generating synthetic EEG-like data...")
		# print("[EEG DEBUG] _synthetic_acquisition_thread started.")
        
		start_time = time.time()
		sample_count = 0
        
		while self.is_running:
			try:
				# Generate realistic EEG-like data
				synthetic_sample = self._generate_synthetic_sample(time.time())
				timestamp = time.time()
                
				# Add to buffer thread-safely
				with self.buffer_lock:
					self.buffer.append((timestamp, synthetic_sample))
					# Maintain buffer size
					if len(self.buffer) > self.buffer_size:
						self.buffer.pop(0)
				self._debug_sample_count += 1
				if self._debug_sample_count <= 3 or self._debug_sample_count % 250 == 0:
        pass
					# print(f"[EEG DEBUG] Synthetic sample #{self._debug_sample_count} ts={timestamp:.3f} first3={synthetic_sample[:3]} ...")
                
				sample_count += 1
                
				# Precise timing to maintain sample rate
				target_time = start_time + sample_count / self.sample_rate
				sleep_time = target_time - time.time()
				if sleep_time > 0:
					time.sleep(sleep_time)
                    
			except Exception as e:
				# logging.error(f"Synthetic data generation error: {e}")
				break

	def _generate_synthetic_sample(self, current_time: float) -> np.ndarray:
		"""
		Generate a single synthetic EEG sample.
        
		Args:
			current_time: Current timestamp
            
		Returns:
			Array of synthetic EEG values for all channels
		"""
		# Generate base random noise
		sample = np.random.normal(0, 20, self.channel_count)  # µV
        
		# Add realistic EEG components
		for i in range(self.channel_count):
			# Alpha waves (8-13 Hz)
			alpha_freq = 8 + i * 0.5
			sample[i] += 10 * np.sin(2 * np.pi * alpha_freq * current_time)
            
			# Beta waves (13-30 Hz) - lower amplitude
			beta_freq = 15 + i * 0.3
			sample[i] += 5 * np.sin(2 * np.pi * beta_freq * current_time)
            
			# Theta waves (4-8 Hz) - occasional
			if random.random() < 0.3:  # 30% chance
				theta_freq = 5 + i * 0.2
				sample[i] += 8 * np.sin(2 * np.pi * theta_freq * current_time)
        
		return sample

	def _epoching_thread(self):
		"""Thread function for creating epochs from buffered data."""
		# print("[EEG DEBUG] _epoching_thread started.")
		while self.is_running:
			try:
				# Check if we have enough data for an epoch
				with self.buffer_lock:
					buffer_len = len(self.buffer)
                
				if buffer_len >= self.window_size:
					# Extract epoch data
					with self.buffer_lock:
						window_buffer = self.buffer[-self.window_size:].copy()
                    
					# Create epoch
					epoch_data = self._create_epoch(window_buffer)
                    
					# Send epoch to internal queue
					try:
						self.epoch_queue.put_nowait(epoch_data)
						self._debug_epoch_count += 1
						if self._debug_epoch_count <= 2 or self._debug_epoch_count % 10 == 0:
          pass
							# print(f"[EEG DEBUG] Epoch #{self._debug_epoch_count} queued: id={epoch_data['epoch_id']} duration={epoch_data['duration']:.3f}s shape={epoch_data['data'].shape}")
					except queue.Full:
         pass
						# logging.warning("Epoch queue full, dropping epoch")
                    
					# Remove overlapping samples from buffer
					keep_samples = int(self.window_size * self.overlap)
					with self.buffer_lock:
						del self.buffer[:self.window_size - keep_samples]
                
				time.sleep(0.001)  # Small sleep to prevent busy waiting
                
			except Exception as e:
       pass
				# logging.error(f"Epoching thread error: {e}")

	def _create_epoch(self, window_buffer: list) -> Dict[str, Any]:
		"""
		Create an epoch dictionary from windowed buffer data.
        
		Args:
			window_buffer: List of (timestamp, data) tuples
            
		Returns:
			Dictionary containing epoch data and metadata
		"""
		timestamps = np.array([sample[0] for sample in window_buffer])
		data = np.array([sample[1] for sample in window_buffer])
        
		epoch = {
			'data': data,
			'timestamps': timestamps,
			'start_time': timestamps[0],
			'end_time': timestamps[-1],
			'duration': timestamps[-1] - timestamps[0],
			'sample_count': len(timestamps),
			'sample_rate': self.sample_rate,
			'channels': self.channel_count,
			'epoch_id': int(time.time() * 1000),  # Unique ID based on milliseconds
		}
        
		return epoch

	def _process_loop(self):
		"""Main process loop for handling commands and sending data."""
		# logging.info("EEG acquisition process loop started")
        
		while self.is_running:
			try:
				# Check for commands
				if not self.input_queue.empty():
					command = self.input_queue.get_nowait()
					self._handle_command(command)
                
				# Send epoched data if available
				if not self.epoch_queue.empty():
					try:
						epoch_data = self.epoch_queue.get_nowait()
						self._send_epoch_data(epoch_data)
					except queue.Empty:
						pass
                
				# Send periodic status updates
				if hasattr(self, '_last_status_time'):
					if time.time() - self._last_status_time > 5.0:  # Every 5 seconds
						self._send_periodic_status()
				else:
					self._last_status_time = time.time()
                
				time.sleep(0.01)  # 10ms sleep to prevent busy waiting
                
			except Exception as e:
				# logging.error(f"Process loop error: {e}")
				self._send_status("error", {"message": str(e)})

	def _handle_command(self, command: Dict[str, Any]):
		"""Handle incoming commands."""
		cmd_type = command.get('command', '')
        
		if cmd_type == 'stop':
			# logging.info("Received stop command")
			self._stop_acquisition()
		elif cmd_type == 'status':
			self._send_current_status()
		elif cmd_type == 'get_buffer_info':
			self._send_buffer_info()
		else:
      pass
			# logging.warning(f"Unknown command: {cmd_type}")

	def _stop_acquisition(self):
		"""Stop the data acquisition process."""
		# logging.info("Stopping EEG data acquisition...")
		self.is_running = False
        
		if self.board is not None:
			try:
				self.board.stop_stream()
				self.board.disconnect()
				# logging.info("OpenBCI disconnected")
			except Exception as e:
       pass
				# logging.error(f"Error disconnecting OpenBCI: {e}")
        
		self._send_status("stopped", {})

	def _send_status(self, status: str, data: Dict[str, Any]):
		"""Send status message to output queue."""
		if self.output_queue:
			message = {
				'type': 'status',
				'status': status,
				'timestamp': time.time(),
				'data': data
			}
			try:
				self.output_queue.put_nowait(message)
			except queue.Full:
       pass
				# logging.warning("Output queue full, dropping status message")

	def _send_epoch_data(self, epoch_data: Dict[str, Any]):
		"""Send epoch data to output queue."""
		if self.output_queue:
			message = {
				'type': 'epoch',
				'timestamp': time.time(),
				'epoch': epoch_data
			}
			try:
				self.output_queue.put_nowait(message)
			except queue.Full:
       pass
				# logging.warning("Output queue full, dropping epoch data")

	def _send_periodic_status(self):
		"""Send periodic status update."""
		with self.buffer_lock:
			buffer_size = len(self.buffer)
        
		status_data = {
			'buffer_size': buffer_size,
			'epoch_queue_size': self.epoch_queue.qsize(),
			'is_running': self.is_running,
			'acquisition_mode': 'openbci' if self.board else 'synthetic'
		}
        
		self._send_status("periodic_update", status_data)
		self._last_status_time = time.time()

	def _send_current_status(self):
		"""Send current status in response to status command."""
		with self.buffer_lock:
			buffer_size = len(self.buffer)
        
		status_data = {
			'is_running': self.is_running,
			'buffer_size': buffer_size,
			'epoch_queue_size': self.epoch_queue.qsize(),
			'sample_rate': self.sample_rate,
			'channel_count': self.channel_count,
			'window_size': self.window_size,
			'acquisition_mode': 'openbci' if self.board else 'synthetic'
		}
        
		self._send_status("current_status", status_data)

	def _send_buffer_info(self):
		"""Send detailed buffer information."""
		with self.buffer_lock:
			if self.buffer:
				latest_timestamp = self.buffer[-1][0]
				oldest_timestamp = self.buffer[0][0]
				buffer_duration = latest_timestamp - oldest_timestamp
			else:
				latest_timestamp = None
				oldest_timestamp = None
				buffer_duration = 0
        
		buffer_info = {
			'buffer_size': len(self.buffer),
			'latest_timestamp': latest_timestamp,
			'oldest_timestamp': oldest_timestamp,
			'buffer_duration': buffer_duration,
			'max_buffer_size': self.buffer_size
		}
        
		self._send_status("buffer_info", buffer_info)


# Utility functions for external access
def start_eeg_acquisition_process(config: Optional[Dict[str, Any]] = None) -> Tuple[Process, Queue, Queue]:
	"""
	Start EEG data acquisition in a separate process.
    
	Args:
		config: Configuration dictionary
        
	Returns:
		Tuple of (process, input_queue, output_queue)
	"""
	input_queue = Queue()
	output_queue = Queue()
    
	acquisition = EEGDataAcquisition(config)
	process = Process(target=acquisition.start, args=(input_queue, output_queue))
	process.start()
    
	return process, input_queue, output_queue


if __name__ == "__main__":
	# Test the acquisition system
	# logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
	# Example usage
	config = {
		'CHANNEL_COUNT': 8,
		'SAMPLE_RATE': 250,
		'WINDOW_SIZE': 625,  # 2.5 seconds
	}
    
	process, input_q, output_q = start_eeg_acquisition_process(config)
    
	try:
		# Run for a short time to test
		start_time = time.time()
		epoch_count = 0
        
		while time.time() - start_time < 10:  # Run for 10 seconds
			if not output_q.empty():
				message = output_q.get()
				if message['type'] == 'epoch':
					epoch_count += 1
					epoch = message['epoch']
					# print(f"Received epoch {epoch_count}: shape={epoch['data'].shape}, duration={epoch['duration']:.3f}s")
				elif message['type'] == 'status':
        pass
					# print(f"Status: {message['status']} - {message['data']}")
            
			time.sleep(0.1)
    
	except KeyboardInterrupt:
     pass
		# print("Test interrupted by user")
    
	finally:
		# Stop the process
		input_q.put({'command': 'stop'})
		process.join(timeout=5)
		if process.is_alive():
			process.terminate()
			process.join()
        
		# print(f"Test completed. Received {epoch_count} epochs.")
