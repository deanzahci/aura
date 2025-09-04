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
		# Ensure logging configured inside subprocess
		# logging.basicConfig(level=# logging.INFO, format='[EEG CHILD %(process)d] %(asctime)s - %(levelname)s - %(message)s')
		# print("[EEG DEBUG] run_eeg_acquisition_process invoked", flush=True)
		# Notify parent immediately that wrapper started
		try:
			output_queue.put({'type':'status','status':'debug','timestamp':__import__('time').time(),'data':{'phase':'wrapper_start'}})
		except Exception:
			pass
		# Import inside the process to avoid pickling live objects
		from app.eeg.acquire_eeg import EEGDataAcquisition
		try:
			output_queue.put({'type':'status','status':'debug','timestamp':__import__('time').time(),'data':{'phase':'import_complete'}})
		except Exception:
			pass

		acquisition = EEGDataAcquisition(eeg_config)
		try:
			output_queue.put({'type':'status','status':'debug','timestamp':__import__('time').time(),'data':{'phase':'instance_created'}})
		except Exception:
			pass
		# logging.info("Starting EEG acquisition process...")
		# print("[EEG DEBUG] About to call acquisition.start()", flush=True)
		acquisition.start(input_queue, output_queue)
		# If start returns (normally shouldn't until stop), notify parent
		try:
			output_queue.put({'type':'status','status':'debug','timestamp':__import__('time').time(),'data':{'phase':'start_returned'}})
		except Exception:
			pass

	except Exception as e:
		# logging.error(f"Failed to start EEG acquisition process: {e}")
		# Notify the caller via output_queue if possible
		try:
			output_queue.put({'type': 'status', 'status': 'error', 'error': str(e), 'timestamp': __import__('time').time()})
		except Exception:
			pass


__all__ = ["run_eeg_acquisition_process"]

