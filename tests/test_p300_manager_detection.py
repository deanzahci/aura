#!/usr/bin/env python3
"""
Test script for P300Manager detection functionality
"""
import sys
import threading
import time
import queue
import tkinter as tk

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import P300Manager

# Minimal dummy config with required P300 attributes
class DummyConfig:
    class P300:
        rec_stim_color = 'yellow'
        rec_basic_color = 'gray'
        rec_stim_duration = 0.6  # seconds per stimulus block
        rec_stim_interval = 0.2  # pause between stimuli
        rec_blink_speed = 0.1    # on/off toggle speed


def run_test():
    cfg = DummyConfig()
    root = tk.Tk()
    root.withdraw()  # hide window during automated test
    canvas = tk.Canvas(root, width=200, height=200, bg='black')
    canvas.pack()
    # Two rectangles (index 0 and 1)
    rec0 = canvas.create_rectangle(10, 10, 90, 90, fill=cfg.P300.rec_basic_color)
    rec1 = canvas.create_rectangle(110, 110, 190, 190, fill=cfg.P300.rec_basic_color)
    rec_ids = [rec0, rec1]

    detection_q = queue.Queue()

    p300 = P300Manager(cfg)

    # Start P300Manager in a thread; override latency_offset=0 to simplify mapping
    t = threading.Thread(target=p300.start, args=(canvas, rec_ids, detection_q), kwargs={'latency_offset': 0.0, 'tolerance': 0.25, 'confidence_threshold': 0.5}, daemon=True)
    t.start()

    # Wait partway through first stimulus (rec_idx 0)
    time.sleep(0.2)
    # Inject detection message claiming target
    detection_q.put({
        'timestamp': time.time(),
        'prediction': 1,
        'confidence': 0.99
    })

    # Poll until thread stops or timeout
    timeout = time.time() + 8
    while time.time() < timeout and t.is_alive():
        root.update()  # process Tk events
        time.sleep(0.05)

    result = not t.is_alive()
    # print("RESULT:", "PASS" if result else "FAIL (thread still alive)")
    if t.is_alive():
        p300.stop()
    root.destroy()
    return result

if __name__ == '__main__':
    run_test()
