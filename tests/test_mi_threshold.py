#!/usr/bin/env python3
"""
Test MI threshold adjustments with sample data from real logs.
"""

import sys
import os
import queue
import time

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import MIManager

def test_mi_threshold_with_real_data():
    """Test MI detection with real log data."""
    # print("=== Testing MI Threshold with Real Log Data ===")
    
    # Test data from actual logs
    real_log_data = [
        {'type': 'prediction', 'prediction': 0.5, 'confidence': 0.0, 'timestamp': time.time(), 'model': 'MI'},
        {'type': 'prediction', 'prediction': 0.0, 'confidence': 0.1, 'timestamp': time.time(), 'model': 'MI'},
        {'type': 'prediction', 'prediction': 1.0, 'confidence': 0.05, 'timestamp': time.time(), 'model': 'MI'},
        {'type': 'prediction', 'prediction': 0.5, 'confidence': 0.15, 'timestamp': time.time(), 'model': 'MI'},
    ]
    
    # Test with different thresholds
    thresholds = [0.01, 0.05, 0.1, 0.2]
    
    for threshold in thresholds:
        # print(f"\n--- Testing with threshold = {threshold} ---")
        
        # Create MI manager
        mi_manager = MIManager(threshold=threshold)
        
        # Create detection queue
        detection_queue = queue.Queue()
        
        # Attach queue and start
        mi_manager.attach_detection_queue(detection_queue)
        mi_manager.start()
        
        # Test each data point
        for i, data in enumerate(real_log_data):
            # print(f"\nTest {i+1}: {data}")
            
            # Put data in queue
            detection_queue.put(data)
            
            # Give it time to process
            time.sleep(0.1)
            
            # Check result
            result = mi_manager.pop()
            if result:
                # print(f"  Result: detected={result['detected']}, confidence={result['confidence']}")
            else:
                # print(f"  Result: No detection recorded")
        
        # Stop manager
        mi_manager.stop(wait=True)
        # print(f"Threshold {threshold} test completed")

def test_mi_callback_detection():
    """Test MI detection with callback."""
    # print("\n=== Testing MI Detection with Callback ===")
    
    detections = []
    
    def on_detection(detected, confidence, timestamp):
        # print(f"  🎯 CALLBACK: MI detected={detected}, confidence={confidence:.3f}")
        detections.append((detected, confidence, timestamp))
    
    # Create MI manager with very low threshold
    mi_manager = MIManager(threshold=0.01)
    detection_queue = queue.Queue()
    
    # Attach queue and callback
    mi_manager.attach_detection_queue(detection_queue, result_callback=on_detection)
    mi_manager.start()
    
    # Test with the problematic case from logs
    test_cases = [
        {'type': 'prediction', 'prediction': 0.5, 'confidence': 0.0, 'class_name': 'unknown'},
        {'type': 'prediction', 'prediction': 1.0, 'confidence': 0.05, 'class_name': 'MI_GRASP'},
        {'type': 'prediction', 'prediction': 0.5, 'confidence': 0.1, 'class_name': 'MI_GRASP'},
    ]
    
    for i, case in enumerate(test_cases):
        # print(f"\nCallback Test {i+1}: {case}")
        detection_queue.put(case)
        time.sleep(0.2)  # Give time for processing
    
    # print(f"\nTotal callbacks received: {len(detections)}")
    for i, (detected, conf, ts) in enumerate(detections):
        # print(f"  Detection {i+1}: detected={detected}, confidence={conf:.3f}")
    
    mi_manager.stop(wait=True)
    # print("Callback test completed")

if __name__ == "__main__":
    test_mi_threshold_with_real_data()
    test_mi_callback_detection()
    # print("\n✅ All MI threshold tests completed")
