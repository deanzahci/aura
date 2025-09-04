#!/usr/bin/env python3
"""Manual flow test: inject synthetic EEG into P300 process and verify callbacks.

Starts BCIMultiprocessingManager, waits for p300 ready, sends a 'predict' command
with a synthetic epoch array, and checks that the manager's result callbacks are invoked.
"""
import time
import sys
import numpy as np
from threading import Event
from app.models import BCIMultiprocessingManager


def main():
    eeg_config = {
        'CHANNEL_COUNT': 7,  # match p300_channels length in p300_runtime
        'SAMPLE_RATE': 125,
        'WINDOW_SIZE': 125,  # simple
        'USE_SYNTHETIC': True,
        'OVERLAP': 0.5,
        'BUFFER_SIZE': 1000,
        'QUEUE_SIZE': 50,
    }

    mgr = BCIMultiprocessingManager(eeg_config)

    got = {'events': []}
    evt = Event()

    def cb(result):
        # print('CALLBACK RECEIVED:', result)
        got['events'].append(result)
        # signal when a prediction arrives
        if result.get('type') == 'prediction' or result.get('type') == 'initial_status':
            evt.set()

    mgr.add_result_callback(cb)
    started = mgr.start()
    # print('manager started ->', started)

    # Wait up to 10s for p300 process to be alive
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if mgr.p300_process and mgr.p300_process.is_alive():
            break
        time.sleep(0.1)

    if not mgr.p300_process or not mgr.p300_process.is_alive():
        # print('P300 process not alive; abort')
        mgr.stop()
        sys.exit(2)

    # print('P300 process alive; injecting predict command')

    # Create synthetic epoch matching p300 expected shape (channels x samples)
    channels = 7
    samples = 100
    synthetic_epoch = np.random.normal(0, 10, (channels, samples))

    # Send predict command directly to p300 input queue
    try:
        mgr.p300_input_queue.put({'command': 'predict', 'eeg_data': synthetic_epoch, 'timestamp': time.time()})
    except Exception as e:
        # print('Failed to put predict command:', e)

    # Wait up to 5s for callback
    if not evt.wait(5.0):
        # print('No callback received within timeout')
        mgr.stop()
        sys.exit(2)

    # print('Callback events:', got['events'])
    mgr.stop()
    sys.exit(0)


if __name__ == '__main__':
    main()
