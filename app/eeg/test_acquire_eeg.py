#!/usr/bin/env python3
"""Test script to run the EEG acquisition child process and save epochs to JSON.

Usage:
    python -m app.eeg.test_acquire_eeg --out epochs.jsonl --epochs 5 --timeout 30

This script uses `app.eeg.eeg_process_wrapper.run_eeg_acquisition_process` as the
Process target (spawn-safe). It collects epoch messages emitted on the child
process `output_queue` and appends each epoch as a JSON object (one per line)
into the output file specified by `--out`.

Notes:
- If `pyOpenBCI` is installed and the `PORT` in config points to your board,
  the child will attempt to use the real OpenBCI device. Otherwise it will
  fall back to synthetic data (this behaviour is implemented inside
  `EEGDataAcquisition`).
- The default `WINDOW_SIZE` in the main code is 625 (2.5s); for faster test
  runs you can override it with `--window-size`.
"""

import argparse
import json
import numpy as _np
import time
import multiprocessing
import queue as _queue
import os

from typing import Any, Dict

# Import the wrapper which creates/starts the acquisition inside the child
from app.eeg.eeg_process_wrapper import run_eeg_acquisition_process


def _make_serializable(obj: Any) -> Any:
    """Recursively convert numpy types and arrays into Python built-ins."""
    # Numpy arrays -> lists
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    # Numpy scalar -> native Python scalar
    if isinstance(obj, _np.generic):
        return obj.item()
    # Dict -> recurse
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    # List/tuple -> recurse
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    # Other types (int/float/str/bool/None) are left as-is
    return obj


def epoch_to_serializable(epoch: Dict[str, Any]) -> Dict[str, Any]:
    """Convert epoch content to JSON-serializable types."""
    return _make_serializable(epoch)


def main():
    parser = argparse.ArgumentParser(description="Run EEG acquisition and save epochs to JSONL")
    parser.add_argument('--out', '-o', default='acquired_epochs.jsonl', help='Output JSONL file')
    parser.add_argument('--epochs', '-n', type=int, default=5, help='Number of epochs to collect before stopping')
    parser.add_argument('--timeout', '-t', type=int, default=30, help='Maximum seconds to wait')
    parser.add_argument('--window-size', type=int, default=None, help='Override WINDOW_SIZE for faster test (optional)')
    parser.add_argument('--port', default=None, help='Override PORT for OpenBCI (optional)')
    args = parser.parse_args()

    # Prepare config; keep keys that `EEGDataAcquisition` expects
    config: Dict[str, Any] = {}
    if args.window_size:
        config['WINDOW_SIZE'] = args.window_size
    if args.port:
        config['PORT'] = args.port

    # Multiprocessing queues
    input_q = multiprocessing.Queue()
    output_q = multiprocessing.Queue()

    # Start child process using the wrapper (spawn-safe)
    process = multiprocessing.Process(target=run_eeg_acquisition_process, args=(config, input_q, output_q))
    process.start()

    # print(f"EEG acquisition process started (pid={process.pid}), collecting up to {args.epochs} epochs or {args.timeout}s")

    start_time = time.time()
    epochs_collected = 0

    # Ensure output file directory exists
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, 'a', encoding='utf-8') as fh:
        while epochs_collected < args.epochs and (time.time() - start_time) < args.timeout:
            try:
                # Wait up to 1s for a message
                msg = output_q.get(timeout=1.0)
            except _queue.Empty:
                # No message in the last second, loop again
                continue

            if not isinstance(msg, dict):
                continue

            mtype = msg.get('type')
            if mtype == 'epoch':
                epoch = msg.get('epoch')
                serial = epoch_to_serializable(epoch)
                record = {'type': 'epoch', 'timestamp': msg.get('timestamp', time.time()), 'epoch': serial}
                fh.write(json.dumps(record) + '\n')
                fh.flush()
                epochs_collected += 1
                # print(f"Saved epoch #{epochs_collected} id={serial.get('epoch_id')} shape={len(serial.get('data', []))}x{serial.get('channels')}")
            elif mtype == 'status':
                status = msg.get('status')
                # print(f"[child status] {status} - {msg.get('data')}")
            else:
                pass
                # print(f"[child message] {msg}")

    # Tell child to stop gracefully
    try:
        input_q.put({'command': 'stop'})
    except Exception:
        pass

    # Give child a short time to stop
    process.join(timeout=5.0)
    if process.is_alive():
        # print("Child process did not exit in time; terminating.")
        process.terminate()
        process.join(timeout=2.0)

    # print(f"Finished. Collected {epochs_collected} epochs -> {out_path}")


if __name__ == '__main__':
    main()
