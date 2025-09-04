#!/usr/bin/env python3
"""
MI Integration Test Script
Tests the EEG -> MI ML -> MIManager -> Arm Control flow without affecting the main application.
"""
import sys
import os
import time
import queue
import threading
from unittest.mock import Mock, patch
import logging

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import MIManager
from app.config import Config
from app.arm import ArmController

# Set up logging
# logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TestMIIntegration:
    """Test suite for MI integration without affecting main app."""
    
    def __init__(self):
        self.test_results = []
        self.config = Config()
        
    def log_test(self, test_name, success, message=""):
        """Log test results."""
        status = "✅ PASS" if success else "❌ FAIL"
        result = f"{status}: {test_name}"
        if message:
            result += f" - {message}"
        # print(result)
        self.test_results.append((test_name, success, message))
        
    def test_mi_manager_initialization(self):
        """Test MIManager can be initialized with a queue."""
        try:
            test_queue = queue.Queue()
            mi_manager = MIManager(threshold=0.5)
            
            # Test initialization
            assert mi_manager.threshold == 0.5
            assert mi_manager._running == False
            assert mi_manager._input_queue is None
            
            self.log_test("MIManager Initialization", True, "Basic initialization successful")
            return True
        except Exception as e:
            self.log_test("MIManager Initialization", False, f"Error: {e}")
            return False
    
    def test_mi_manager_start_stop(self):
        """Test MIManager start/stop cycle."""
        try:
            test_queue = queue.Queue()
            mi_manager = MIManager(threshold=0.5)
            
            # Test start
            mi_manager.start(input_queue=test_queue, poll_interval=0.1)
            assert mi_manager._running == True
            assert mi_manager._input_queue is test_queue
            
            time.sleep(0.2)  # Let it run briefly
            
            # Test stop
            mi_manager.stop(wait=True)
            assert mi_manager._running == False
            
            self.log_test("MIManager Start/Stop", True, "Start/stop cycle completed")
            return True
        except Exception as e:
            self.log_test("MIManager Start/Stop", False, f"Error: {e}")
            return False
    
    def test_mi_detection_callback(self):
        """Test MI detection callback mechanism."""
        try:
            test_queue = queue.Queue()
            detection_results = []
            
            def test_callback(detected, confidence, timestamp):
                detection_results.append((detected, confidence, timestamp))
                # print(f"🎯 Test Callback: detected={detected}, conf={confidence:.3f}")
            
            mi_manager = MIManager(threshold=0.7)  # High threshold for testing
            mi_manager.start(input_queue=test_queue, result_callback=test_callback, poll_interval=0.1)
            
            # Simulate MI detection above threshold
            test_queue.put({
                'prob': 0.8,
                'confidence': 0.8,
                'class_name': 'right_hand'
            })
            
            time.sleep(0.3)  # Wait for processing
            
            # Simulate MI detection below threshold
            test_queue.put({
                'prob': 0.3,
                'confidence': 0.3,
                'class_name': 'rest'
            })
            
            time.sleep(0.3)  # Wait for processing
            
            mi_manager.stop(wait=True)
            
            # Check results - should have one detection above threshold
            positive_detections = [r for r in detection_results if r[0] == True]
            
            success = len(positive_detections) == 1 and positive_detections[0][1] == 0.8
            self.log_test("MI Detection Callback", success, 
                         f"Got {len(positive_detections)} positive detections")
            return success
            
        except Exception as e:
            self.log_test("MI Detection Callback", False, f"Error: {e}")
            return False
    
    def test_bci_result_simulation(self):
        """Test simulated BCI result processing."""
        try:
            # Create a mock App-like structure
            class MockApp:
                def __init__(self):
                    self._mi_detection_queue = queue.Queue()
                    self.mi = MIManager(threshold=0.6)
                    self.mi.start(input_queue=self._mi_detection_queue, poll_interval=0.1)
                    self._latest_mi_detection = None
                
                def _on_mi_detected(self, detected, confidence, class_name=None):
                    self._latest_mi_detection = {
                        'detected': detected,
                        'confidence': confidence,
                        'class_name': class_name,
                        'timestamp': time.time()
                    }
                    # print(f"🎯 Mock App: MI detected={detected}, conf={confidence:.3f}")
                
                def _handle_bci_result(self, result):
                    """Simulate the actual _handle_bci_result method."""
                    model = result.get('model', 'Unknown')
                    if model == 'MI':
                        if hasattr(self, '_mi_detection_queue') and self._mi_detection_queue:
                            conf = result.get('confidence', 0.0)
                            class_name = result.get('class_name', 'unknown')
                            prediction = result.get('prediction', 0)
                            
                            # Record the detection
                            self._on_mi_detected(prediction == 1, conf, class_name)
                            
                            # Send to queue
                            self._mi_detection_queue.put({
                                'prob': conf,
                                'confidence': conf,
                                'prediction': prediction,
                                'class_name': class_name,
                                'timestamp': result.get('timestamp', time.time())
                            })
                            return True
                    return False
                
                def cleanup(self):
                    self.mi.stop(wait=True)
            
            # Test the flow
            mock_app = MockApp()
            
            # Simulate BCI result
            bci_result = {
                'model': 'MI',
                'confidence': 0.75,
                'prediction': 1,
                'class_name': 'right_hand',
                'timestamp': time.time()
            }
            
            # Process result
            success = mock_app._handle_bci_result(bci_result)
            time.sleep(0.3)  # Wait for processing
            
            # Check if detection was recorded
            detection_recorded = (mock_app._latest_mi_detection is not None and 
                                mock_app._latest_mi_detection['detected'] == True)
            
            mock_app.cleanup()
            
            overall_success = success and detection_recorded
            self.log_test("BCI Result Simulation", overall_success, 
                         f"BCI processing={success}, detection recorded={detection_recorded}")
            return overall_success
            
        except Exception as e:
            self.log_test("BCI Result Simulation", False, f"Error: {e}")
            return False
    
    def test_queue_integration(self):
        """Test that the queue integration works without conflicts."""
        try:
            # Test multiple queues don't interfere
            queue1 = queue.Queue()
            queue2 = queue.Queue()
            
            mi1 = MIManager(threshold=0.5)
            mi2 = MIManager(threshold=0.7)
            
            results1 = []
            results2 = []
            
            def callback1(detected, conf, ts):
                results1.append((detected, conf))
            
            def callback2(detected, conf, ts):
                results2.append((detected, conf))
            
            # Start both
            mi1.start(input_queue=queue1, result_callback=callback1, poll_interval=0.1)
            mi2.start(input_queue=queue2, result_callback=callback2, poll_interval=0.1)
            
            # Send different data to each
            queue1.put({'prob': 0.6})  # Above threshold for mi1, below for mi2
            queue2.put({'prob': 0.8})  # Above threshold for both
            
            time.sleep(0.3)
            
            # Clean up
            mi1.stop(wait=True)
            mi2.stop(wait=True)
            
            # Check isolation
            mi1_detected = len([r for r in results1 if r[0]]) > 0
            mi2_detected = len([r for r in results2 if r[0]]) > 0
            
            success = mi1_detected and mi2_detected
            self.log_test("Queue Integration", success, 
                         f"MI1 detected={mi1_detected}, MI2 detected={mi2_detected}")
            return success
            
        except Exception as e:
            self.log_test("Queue Integration", False, f"Error: {e}")
            return False
    
    def test_app_compatibility(self):
        """Test that our changes don't break the basic App structure."""
        try:
            # Import main components
            from app.main import App
            from app.ml_manager import P300Manager, MIManager
            from app.arm import ArmController
            
            # Test that we can create the components
            config = Config()
            arm = ArmController()
            p300 = P300Manager(config)
            mi = MIManager()
            
            # Test App can be created (but don't start mainloop)
            with patch('app.main.App.mainloop'):  # Prevent GUI from starting
                app = App(p300=p300, mi=mi, arm=arm, conf=config)
                
                # Check our additions
                has_mi_queue = hasattr(app, '_mi_detection_queue')
                mi_is_running = app.mi._running if hasattr(app.mi, '_running') else False
                has_on_mi_detected = hasattr(app, '_on_mi_detected')
                
                # Clean up
                if hasattr(app, 'destroy'):
                    app.destroy()
                
                success = has_mi_queue and has_on_mi_detected
                self.log_test("App Compatibility", success, 
                             f"MI queue={has_mi_queue}, MI running={mi_is_running}, method={has_on_mi_detected}")
                return success
                
        except Exception as e:
            self.log_test("App Compatibility", False, f"Error: {e}")
            return False
    
    def run_all_tests(self):
        """Run all tests and report results."""
        # print("🧪 Starting MI Integration Tests...")
        # print("=" * 60)
        
        tests = [
            self.test_mi_manager_initialization,
            self.test_mi_manager_start_stop,
            self.test_mi_detection_callback,
            self.test_bci_result_simulation,
            self.test_queue_integration,
            self.test_app_compatibility
        ]
        
        passed = 0
        total = len(tests)
        
        for test in tests:
            try:
                if test():
                    passed += 1
            except Exception as e:
                # print(f"❌ Test {test.__name__} crashed: {e}")
        
        # print("=" * 60)
        # print(f"🏁 Test Summary: {passed}/{total} tests passed")
        
        if passed == total:
            # print("✅ All tests passed! MI integration is working correctly.")
        else:
            # print("⚠️  Some tests failed. Please review the results above.")
        
        return passed == total

if __name__ == "__main__":
    tester = TestMIIntegration()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)
