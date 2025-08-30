#!/usr/bin/env python3
"""EEG acquisition process wrapper.

This module exposes a small function `run_eeg_acquisition_process` which can be
used as the target of a multiprocessing.Process. The heavy imports are done
inside the function to avoid pickling non-picklable objects.
"""

import logging
from typing import Dict, Any
from multiprocessing import Queue


def run_eeg_acquisition_process(eeg_config: Dict[str, Any], input_queue: Queue, output_queue: Queue):
	"""Start the EEG acquisition inside a subprocess.

	Args:
		eeg_config: configuration dict for EEG acquisition
		input_queue: multiprocessing.Queue for incoming commands
		output_queue: multiprocessing.Queue for status/epoch messages
	"""
	try:
		# Import inside the process to avoid pickling live objects
		from app.eeg.acquire_eeg import EEGDataAcquisition

		acquisition = EEGDataAcquisition(eeg_config)
		logging.info("Starting EEG acquisition process...")
		acquisition.start(input_queue, output_queue)

	except Exception as e:
		logging.error(f"Failed to start EEG acquisition process: {e}")
		# Notify the caller via output_queue if possible
		try:
			output_queue.put({'type': 'status', 'status': 'error', 'error': str(e), 'timestamp': __import__('time').time()})
		except Exception:
			pass


__all__ = ["run_eeg_acquisition_process"]

