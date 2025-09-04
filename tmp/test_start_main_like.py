#!/usr/bin/env python3
"""Headless runner that mimics App._setup_real_bci: starts BCIMultiprocessingManager
with USE_SYNTHETIC=False (requires real OpenBCI device). Verifies that
P300 model process and EEG acquisition process are started.
"""
import os
import time
import sys
from app.models import BCIMultiprocessingManager


def main():
    eeg_config = {
        'CHANNEL_COUNT': 8,
        'SAMPLE_RATE': 250,
        'WINDOW_SIZE': 625,
        'USE_SYNTHETIC': False,  # require real device
        'OVERLAP': 0.5,
        'BUFFER_SIZE': 1000,
        'QUEUE_SIZE': 50,
    }

    # print("Starting Main-like runner (headless) with USE_SYNTHETIC=False")
    mgr = BCIMultiprocessingManager(eeg_config)
    mgr.add_result_callback(lambda r: # print("[BCI CALLBACK]", r))
    started = mgr.start()
    # print(f"BCI manager start() returned: {started}")

    # Wait up to 15s for p300 and eeg alive
    deadline = time.time() + 15.0
    while time.time() < deadline:
        p300_alive = bool(mgr.p300_process and mgr.p300_process.is_alive())
        eeg_alive = bool(mgr.eeg_data_manager and mgr.eeg_data_manager.is_running and mgr.eeg_data_manager.eeg_process and mgr.eeg_data_manager.eeg_process.is_alive())
        # print(f"p300_alive={p300_alive}, eeg_alive={eeg_alive}")
        if p300_alive and eeg_alive:
            # print("SUCCESS: main-like startup produced p300 and eeg processes")
            break
        time.sleep(0.5)

    if not (p300_alive and eeg_alive):
        # print("FAIL: expected processes not running (device missing or startup failed)")

    # print("Stopping manager...")
    mgr.stop()
    # small delay to let children exit
    time.sleep(0.5)
    sys.exit(0 if (p300_alive and eeg_alive) else 2)

if __name__ == '__main__':
    main()
