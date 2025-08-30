#!/usr/bin/env python3
"""
Model Process Wrappers for Multiprocessing (moved into models_runtime)

Simple wrapper functions that can be pickled for multiprocessing.
"""

import logging
import time
from multiprocessing import Queue
from typing import Dict, Any, Optional


def run_p300_model_process(eeg_data_manager: Optional[Any], input_queue: Queue, output_queue: Queue):
	"""
	Wrapper function to run P300 model in a separate process.
    
	Args:
		eeg_data_manager: EEG data manager instance (or None) 
		input_queue: Queue for receiving commands
		output_queue: Queue for sending predictions
	"""
	try:
		# Import model inside the process to avoid pickling issues
		import sys
		import os
        
		# Add the project root to Python path
		project_root = os.path.dirname(os.path.dirname(__file__))
		if project_root not in sys.path:
			sys.path.insert(0, project_root)

		from app.models_runtime import P300V1RandomForestModel
        
		# Create model instance without eeg_data_manager to avoid pickling
		model = P300V1RandomForestModel(eeg_data_manager=None)
        
		# Send ready signal
		output_queue.put({
			'type': 'status',
			'message': 'P300 model ready',
			'timestamp': time.time()
		})
        
		logging.info("P300 model process started and ready")
        
		# Process commands loop
		while True:
			try:
				command = input_queue.get(timeout=1.0)
                
				if command['command'] == 'predict':
					# Get EEG data from command
					eeg_data = command.get('eeg_data')
					timestamp = command.get('timestamp', time.time())
                    
					if eeg_data is not None:
						# Make prediction using the EEG data
						prediction, confidence = model.predict(eeg_data)
                        
						# Send result
						result = {
							'type': 'prediction',
							'prediction': prediction,
							'confidence': confidence,
							'timestamp': timestamp
						}
						output_queue.put(result)
						logging.debug(f"P300 prediction: {prediction}, confidence: {confidence}")
					else:
						logging.warning("P300 received predict command but no EEG data")
                
				elif command['command'] == 'stop':
					logging.info("P300 model stopping")
					break
                    
			except Exception as queue_error:
				if "Empty" in str(type(queue_error)):
					# Timeout waiting for command - continue running
					continue
				else:
					logging.error(f"P300 process error: {queue_error}")
					output_queue.put({
						'type': 'error',
						'message': str(queue_error),
						'timestamp': time.time()
					})
        
	except Exception as e:
		logging.error(f"Failed to start P300 model process: {e}")
		# Send error status
		try:
			output_queue.put({
				'type': 'error',
				'error': str(e),
				'timestamp': time.time()
			})
		except:
			pass


def run_mi_model_process(eeg_data_manager: Optional[Any], input_queue: Queue, output_queue: Queue):
	"""
	Wrapper function to run MI model in a separate process.
    
	Args:
		eeg_data_manager: EEG data manager instance (or None)
		input_queue: Queue for receiving commands
		output_queue: Queue for sending predictions
	"""
	try:
		# Import model inside the process to avoid pickling issues
		import sys
		import os
        
		# Add the project root to Python path
		project_root = os.path.dirname(os.path.dirname(__file__))
		if project_root not in sys.path:
			sys.path.insert(0, project_root)

		from app.models_runtime import MIV3LinearDiscriminantAnalysisModel
        
		# Create model instance without eeg_data_manager to avoid pickling
		model = MIV3LinearDiscriminantAnalysisModel(eeg_data_manager=None)
        
		# Send ready signal
		output_queue.put({
			'type': 'status',
			'message': 'MI model ready',
			'timestamp': time.time()
		})
        
		logging.info("MI model process started and ready")
        
		# Process commands loop
		while True:
			try:
				command = input_queue.get(timeout=1.0)
                
				if command['command'] == 'predict':
					# Get EEG data from command
					eeg_data = command.get('eeg_data')
					timestamp = command.get('timestamp', time.time())
                    
					if eeg_data is not None:
						# Make prediction using the EEG data
						prediction, confidence = model.predict(eeg_data)
                        
						# Send result
						result = {
							'type': 'prediction',
							'prediction': prediction,
							'confidence': confidence,
							'timestamp': timestamp
						}
						output_queue.put(result)
						logging.debug(f"MI prediction: {prediction}, confidence: {confidence}")
					else:
						logging.warning("MI received predict command but no EEG data")
                
				elif command['command'] == 'stop':
					logging.info("MI model stopping")
					break
                    
			except Exception as queue_error:
				if "Empty" in str(type(queue_error)):
					# Timeout waiting for command - continue running
					continue
				else:
					logging.error(f"MI process error: {queue_error}")
					output_queue.put({
						'type': 'error',
						'message': str(queue_error),
						'timestamp': time.time()
					})
        
	except Exception as e:
		logging.error(f"Failed to start MI model process: {e}")
		# Send error status
		try:
			output_queue.put({
				'type': 'error',
				'error': str(e),
				'timestamp': time.time()
			})
		except:
			pass

