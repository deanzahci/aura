#!/usr/bin/env python3
"""Headless smoke test for MI model multiprocessing flow.

Starts the MI model process wrapper, waits for ready, sends a synthetic epoch
via the input queue, and asserts that a prediction message is emitted by the
MI process on the output queue.

Run with: PYTHONPATH=. .venv/bin/python tmp/test_mi_smoke.py
"""

from multiprocessing import Process, Queue
import time
import numpy as np

try:
    from app.models_runtime.model_process_wrappers import run_mi_model_process
except Exception as e:
    # print('FAILED importing run_mi_model_process:', e)
    raise


def main():
    in_q = Queue()
    out_q = Queue()

    p = Process(target=run_mi_model_process, args=(None, in_q, out_q), daemon=True)
    p.start()

    # wait for ready (status message)
    ready = False
    start = time.time()
    while time.time() - start < 8:
        try:
            if not out_q.empty():
                msg = out_q.get()
                # print('OUT:', msg)
                # support either 'status' message from wrapper or 'initial_status' from runtime
                if msg.get('type') == 'status' and 'MI model ready' in str(msg.get('message', '')):
                    ready = True
                    break
                if msg.get('type') == 'initial_status':
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(0.1)

    if not ready:
        # print('MI model did not report ready within timeout')
        p.terminate()
        p.join()
        raise SystemExit(2)

    # create synthetic epoch compatible with MI runtime (samples, channels)
    # MIV3 expects ~2.5s @125Hz -> 312 samples; use 312x8 as safe shape
    epoch = np.random.normal(0, 1, (312, 8)).astype(float)

    in_q.put({'command': 'predict', 'eeg_data': epoch, 'timestamp': time.time()})

    got_pred = False
    start = time.time()
    while time.time() - start < 6:
        try:
            if not out_q.empty():
                msg = out_q.get()
                # print('OUT:', msg)
                if msg.get('type') == 'prediction':
                    # print('MI smoke test: prediction received ->', msg)
                    got_pred = True
                    break
        except Exception:
            pass
        time.sleep(0.05)

    # teardown
    try:
        in_q.put({'command': 'stop'})
    except Exception:
        pass
    p.terminate()
    p.join(timeout=2)

    if not got_pred:
        # print('MI smoke test FAILED: no prediction')
        raise SystemExit(3)

    # print('MI smoke test OK')


if __name__ == '__main__':
    main()
