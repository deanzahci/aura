#!/usr/bin/env python3
"""
Step 1 Test: MIManager Detection Queue Functionality
Tests the newly added detection_queue functionality in MIManager.
"""
import sys
import os
import time
import queue
import threading
import logging

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import MIManager

# Set up logging
# logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TestMIManagerDetectionQueue:
    """Test suite for MIManager detection_queue functionality."""
    
    def __init__(self):
        self.test_results = []
        
    def log_test(self, test_name, success, message=""):
        """Log test results."""
        status = "✅ PASS" if success else "❌ FAIL"
        result = f"{status}: {test_name}"
        if message:
            result += f" - {message}"
        # print(result)
        self.test_results.append((test_name, success, message))
    
    def test_mode_switching(self):
        """Test mode switching functionality."""
        try:
            mi_manager = MIManager(threshold=0.6)
            
            # Test initial state
            assert mi_manager.get_mode() == 'polling'
            assert not mi_manager.is_queue_mode_active()
            
            # Test switching to queue mode
            test_queue = queue.Queue()
            mi_manager.attach_detection_queue(test_queue)
            assert mi_manager.get_mode() == 'queue'
            assert mi_manager.detection_queue is test_queue
            
            # Test switching back to polling mode
            mi_manager.switch_to_polling_mode()
            assert mi_manager.get_mode() == 'polling'
            assert mi_manager.detection_queue is None
            
            self.log_test("Mode Switching", True, "All mode switches successful")
            return True
        except Exception as e:
            self.log_test("Mode Switching", False, f"Error: {e}")
            return False
    
    def test_queue_mode_detection(self):
        """Test detection processing in queue mode."""
        try:
            test_queue = queue.Queue()
            detections = []
            
            def detection_callback(detected, confidence, timestamp):
                detections.append((detected, confidence, timestamp))
                # print(f"🎯 Test Detection Callback: detected={detected}, conf={confidence:.3f}")
            
            mi_manager = MIManager(threshold=0.7)
            mi_manager.attach_detection_queue(test_queue, result_callback=detection_callback)
            
            # Start in queue mode
            mi_manager.start()
            assert mi_manager.is_queue_mode_active()
            
            # Test positive detection
            test_queue.put({
                'confidence': 0.8,
                'prediction': 1,
                'class_name': 'right_hand',
                'timestamp': time.time()
            })
            
            # Test negative detection
            test_queue.put({
                'confidence': 0.4,
                'prediction': 0,
                'class_name': 'rest',
                'timestamp': time.time()
            })
            
            time.sleep(0.3)  # Wait for processing
            mi_manager.stop(wait=True)
            
            # Should have one positive detection
            positive_detections = [d for d in detections if d[0] == True]
            
            success = len(positive_detections) == 1 and positive_detections[0][1] == 0.8
            self.log_test("Queue Mode Detection", success, 
                         f"Got {len(positive_detections)} positive detections")
            return success
            
        except Exception as e:
            self.log_test("Queue Mode Detection", False, f"Error: {e}")
            return False
    
    def test_polling_mode_compatibility(self):
        """Test that original polling mode still works."""
        try:
            test_queue = queue.Queue()
            detections = []
            
            def detection_callback(detected, confidence, timestamp):
                detections.append((detected, confidence))
            
            mi_manager = MIManager(threshold=0.6)
            
            # Start in polling mode (original behavior)
            mi_manager.start(input_queue=test_queue, result_callback=detection_callback)
            assert mi_manager.get_mode() == 'polling'
            
            # Test detection via original method
            test_queue.put({'prob': 0.8})
            time.sleep(0.2)
            
            mi_manager.stop(wait=True)
            
            # Should have one detection
            positive_detections = [d for d in detections if d[0] == True]
            
            success = len(positive_detections) == 1
            self.log_test("Polling Mode Compatibility", success, 
                         f"Original polling mode still works, got {len(positive_detections)} detections")
            return success
            
        except Exception as e:
            self.log_test("Polling Mode Compatibility", False, f"Error: {e}")
            return False
    
    def test_dual_mode_isolation(self):
        """Test that queue mode and polling mode don't interfere."""
        try:
            # Create two managers in different modes
            queue_manager = MIManager(threshold=0.6)
            polling_manager = MIManager(threshold=0.6)
            
            # Setup queue mode manager
            queue_queue = queue.Queue()
            queue_detections = []
            queue_manager.attach_detection_queue(queue_queue, 
                lambda d, c, t: queue_detections.append((d, c)))
            
            # Setup polling mode manager  
            polling_queue = queue.Queue()
            polling_detections = []
            polling_manager.start(input_queue=polling_queue,
                result_callback=lambda d, c, t: polling_detections.append((d, c)))
            
            # Start queue mode manager
            queue_manager.start()
            
            # Send data to both
            queue_queue.put({'confidence': 0.8, 'prediction': 1})
            polling_queue.put({'prob': 0.7})
            
            time.sleep(0.3)
            
            # Clean up
            queue_manager.stop(wait=True)
            polling_manager.stop(wait=True)
            
            # Both should have detected
            queue_detected = len([d for d in queue_detections if d[0]]) > 0
            polling_detected = len([d for d in polling_detections if d[0]]) > 0
            
            success = queue_detected and polling_detected
            self.log_test("Dual Mode Isolation", success, 
                         f"Queue detected={queue_detected}, Polling detected={polling_detected}")
            return success
            
        except Exception as e:
            self.log_test("Dual Mode Isolation", False, f"Error: {e}")
            return False
    
    def test_threshold_behavior_queue_mode(self):
        """Test threshold behavior in queue mode."""
        try:
            test_queue = queue.Queue()
            detections = []
            
            def callback(detected, confidence, timestamp):
                detections.append((detected, confidence))
            
            mi_manager = MIManager(threshold=0.75)  # High threshold
            mi_manager.attach_detection_queue(test_queue, result_callback=callback)
            mi_manager.start()
            
            # Test various confidence levels
            test_cases = [
                {'confidence': 0.5, 'prediction': 1},   # Below threshold
                {'confidence': 0.8, 'prediction': 1},   # Above threshold
                {'confidence': 0.9, 'prediction': 1},   # Above threshold
                {'confidence': 0.6, 'prediction': 1},   # Below threshold
            ]
            
            for case in test_cases:
                test_queue.put(case)
                time.sleep(0.1)
            
            time.sleep(0.3)
            mi_manager.stop(wait=True)
            
            # Should only detect the high confidence ones
            positive_detections = [d for d in detections if d[0] == True]
            expected_count = 2  # 0.8 and 0.9
            
            success = len(positive_detections) == expected_count
            self.log_test("Threshold Behavior Queue Mode", success, 
                         f"Expected {expected_count}, got {len(positive_detections)} detections")
            return success
            
        except Exception as e:
            self.log_test("Threshold Behavior Queue Mode", False, f"Error: {e}")
            return False
    
    def run_all_tests(self):
        """Run all Step 1 tests."""
        # print("🧪 Starting Step 1 Tests: MIManager Detection Queue Functionality...")
        # print("=" * 70)
        
        tests = [
            self.test_mode_switching,
            self.test_queue_mode_detection,
            self.test_polling_mode_compatibility,
            self.test_dual_mode_isolation,
            self.test_threshold_behavior_queue_mode
        ]
        
        passed = 0
        total = len(tests)
        
        for test in tests:
            try:
                if test():
                    passed += 1
            except Exception as e:
                # print(f"❌ Test {test.__name__} crashed: {e}")
        
        # print("=" * 70)
        # print(f"🏁 Step 1 Test Summary: {passed}/{total} tests passed")
        
        if passed == total:
            # print("✅ Step 1 Complete! MIManager detection_queue functionality working correctly.")
            return True
        else:
            # print("⚠️  Step 1 has issues. Please review the results above.")
            return False

if __name__ == "__main__":
    tester = TestMIManagerDetectionQueue()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)
