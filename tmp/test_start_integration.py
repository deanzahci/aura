#!/usr/bin/env python3
"""Headless integration test: start BCIMultiprocessingManager (synthetic EEG)
and check that P300 model process and EEG acquisition process are started.
"""
import time
import sys
from app.models import BCIMultiprocessingManager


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
    started = mgr.start()
    # print(f"BCI manager start() returned: {started}")

    # Wait up to 10s for P300 process and EEG process to appear/runnable
    p300_alive = False
    eeg_alive = False
    p300_pid = None
    eeg_pid = None

    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            if mgr.p300_process is not None:
                p300_alive = mgr.p300_process.is_alive()
                try:
                    p300_pid = mgr.p300_process.pid
                except Exception:
                    p300_pid = None
            if mgr.eeg_data_manager is not None and mgr.eeg_data_manager.eeg_process is not None:
                eeg_alive = mgr.eeg_data_manager.eeg_process.is_alive()
                try:
                    eeg_pid = mgr.eeg_data_manager.eeg_process.pid
                except Exception:
                    eeg_pid = None
        except Exception as e:
            # print(f"Check loop error: {e}")

        # print(f"p300_alive={p300_alive} (pid={p300_pid}), eeg_alive={eeg_alive} (pid={eeg_pid})")
        if p300_alive and eeg_alive:
            break
        time.sleep(0.5)

    success = p300_alive and eeg_alive
    if success:
        # print("INTEGRATION OK: main, p300, eeg processes are running")
    else:
        # print("INTEGRATION FAIL: expected processes not all running")

    # cleanup
    # print("Stopping manager...")
    try:
        mgr.stop()
    except Exception as e:
        # print(f"Error stopping manager: {e}")

    sys.exit(0 if success else 2)


if __name__ == '__main__':
    main()
