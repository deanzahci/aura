#!/usr/bin/env python3
"""Verification script for `acquire_eeg.py`.

This script starts the EEG acquisition in a child process (spawn-safe) using
`app.eeg.eeg_process_wrapper.run_eeg_acquisition_process`, waits for a short
period for OpenBCI to connect, then listens for epochs.

Exit codes:
 0 - acquisition started and required number of epochs received
 1 - timeout waiting for acquisition or epochs
 2 - acquisition failed (reported by child)

Usage example (use your device port):
  uv run python -m app.eeg.verify_acquire_eeg --port /dev/ttyUSB0 --epochs 3 --timeout 30
"""

import argparse
import multiprocessing
import queue as _queue
import time
import sys
from typing import Any, Dict

from app.eeg.eeg_process_wrapper import run_eeg_acquisition_process


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', required=False, help='Serial port for OpenBCI (overrides config)')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs to wait for')
    parser.add_argument('--timeout', type=int, default=30, help='Maximum seconds to wait total')
    args = parser.parse_args()

    config = {}
    if args.port:
        config['PORT'] = args.port

    input_q = multiprocessing.Queue()
    output_q = multiprocessing.Queue()

    proc = multiprocessing.Process(target=run_eeg_acquisition_process, args=(config, input_q, output_q))
    proc.start()

    start_time = time.time()
    deadline = start_time + args.timeout

    acquisition_started = False
    epochs_received = 0

    try:
        while time.time() < deadline:
            remaining = max(0.1, deadline - time.time())
            try:
                msg = output_q.get(timeout=min(1.0, remaining))
            except _queue.Empty:
                # No message yet, continue waiting
                continue

            if not isinstance(msg, dict):
                # print(f"[verify] unexpected message: {msg}")
                continue

            mtype = msg.get('type')
            if mtype == 'status':
                status = msg.get('status')
                data = msg.get('data')
                # print(f"[child status] {status} - {data}")
                if status == 'acquisition_started':
                    acquisition_started = True
                if status == 'failed':
                    # print("[verify] child reported acquisition failure", file=sys.stderr)
                    return 2
            elif mtype == 'epoch':
                epochs_received += 1
                epoch = msg.get('epoch')
                channels = epoch.get('channels') if isinstance(epoch, dict) else None
                sample_count = epoch.get('sample_count') if isinstance(epoch, dict) else None
                # print(f"[verify] received epoch #{epochs_received}: samples={sample_count} channels={channels}")
                if epochs_received >= args.epochs and acquisition_started:
                    # print("[verify] success: required epochs received")
                    return 0
            else:
                pass
                # print(f"[child message] {msg}")

        # timeout
        if not acquisition_started:
            pass
            # print("[verify] timeout waiting for acquisition to start", file=sys.stderr)
        else:
            pass
            # print(f"[verify] timeout: received {epochs_received}/{args.epochs} epochs", file=sys.stderr)
        return 1

    finally:
        # Ask child to stop
        try:
            input_q.put({'command': 'stop'})
        except Exception:
            pass
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)


if __name__ == '__main__':
    rc = main()
    sys.exit(rc)
