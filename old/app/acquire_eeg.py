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
from .eeg_acquition.acquire_eeg import EEGDataAcquisition, start_eeg_acquisition_process

__all__ = ["EEGDataAcquisition", "start_eeg_acquisition_process"]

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
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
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
                    print(f"Received epoch {epoch_count}: shape={epoch['data'].shape}, duration={epoch['duration']:.3f}s")
                elif message['type'] == 'status':
                    print(f"Status: {message['status']} - {message['data']}")
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("Test interrupted by user")
    
    finally:
        # Stop the process
        input_q.put({'command': 'stop'})
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()
        
        print(f"Test completed. Received {epoch_count} epochs.")
