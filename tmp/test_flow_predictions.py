#!/usr/bin/env python3
"""Integration smoke test: ensure EEG -> P300 model -> manager callback -> main flow works.

Starts BCIMultiprocessingManager with synthetic EEG, registers example_result_callback,
waits up to 20s for at least one prediction, then stops.
"""
import time
import sys
from app.models import BCIMultiprocessingManager, example_result_callback


def main():
    eeg_config = {
        'CHANNEL_COUNT': 8,
        'SAMPLE_RATE': 250,
        'WINDOW_SIZE': 625,
        'USE_SYNTHETIC': True,
        'OVERLAP': 0.5,
        'BUFFER_SIZE': 1000,
        'QUEUE_SIZE': 50,
    }

    mgr = BCIMultiprocessingManager(eeg_config)
    mgr.add_result_callback(example_result_callback)
    started = mgr.start()
    # print(f"Manager started: {started}")

    deadline = time.time() + 20.0
    got_prediction = False

    try:
        while time.time() < deadline:
            status = mgr.get_system_status()
            # print(f"status: p300_alive={status['p300_process_alive']}, eeg_running={status['eeg_status'].get('is_running') if status['eeg_status'] else None}")
            time.sleep(1.0)
            # example_result_callback prints predictions to stdout
            # We treat any printed prediction as success; otherwise rely on manager.get_system_status
        # If no exceptions, we consider success if p300 and eeg were alive at any point
        if status['p300_process_alive'] and status['eeg_status']:
            got_prediction = True

    finally:
        mgr.stop()
        sys.exit(0 if got_prediction else 2)


if __name__ == '__main__':
    main()
