#!/usr/bin/env python3
"""
End-to-End MI Flow Test
Tests the complete flow from simulated EEG data to arm control without running the GUI.
"""
import sys
import os
import time
import queue
import threading
from unittest.mock import Mock, patch, MagicMock
import logging

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import MIManager
from app.config import Config

# Set up logging
# logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TestEndToEndMIFlow:
    """Test the complete MI flow end-to-end."""
    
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

    def test_pageMove_mi_integration(self):
        """Test PageMove MI integration without GUI."""
        try:
            # Mock the App and required components
            class MockApp:
                def __init__(self):
                    self._mi_detection_queue = queue.Queue()
                    self.mi = MIManager(threshold=0.6)
                    self.mi.start(input_queue=self._mi_detection_queue, poll_interval=0.1)
                    self._latest_mi_detection = None
                    self.object_id = 0
                    self.destination_id = 1
                    
                    # Mock arm controller
                    self.arm = Mock()
                    self.arm.go_to_position = Mock()
                    self.arm.pick = Mock()
                    self.arm.go_to_deposit = Mock()
                    self.arm.drop = Mock()
                    self.arm._update_markers = Mock()
                
                def _on_mi_detected(self, detected, confidence, class_name=None):
                    self._latest_mi_detection = {
                        'detected': detected,
                        'confidence': confidence,
                        'class_name': class_name,
                        'timestamp': time.time()
                    }
                    # print(f"🎯 MockApp: MI detected={detected}, conf={confidence:.3f}")
                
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
                
                def after(self, delay, callback):
                    """Mock tkinter after method."""
                    threading.Timer(delay / 1000.0, callback).start()
                
                def cleanup(self):
                    self.mi.stop(wait=True)

            # Mock PageMove-like class
            class MockPageMove:
                def __init__(self, parent):
                    self.parent = parent
                    self._mi_detected = False
                    self._mi_detection_record = None
                    self._arm_sequence_executed = False
                    
                    # Mock UI components
                    self.status_lbl = Mock()
                    self.status_lbl.config = Mock()
                    self.detail_lbl = Mock()
                    self.detail_lbl.config = Mock()
                    
                    self._setup_mi_detection_callback()
                
                def _setup_mi_detection_callback(self):
                    """Setup MI detection using the App-level MIManager."""
                    def on_detection(detected: bool, confidence: float, ts: float):
                        if detected and not self._mi_detected:
                            self._mi_detected = True
                            self._mi_detection_record = {'confidence': confidence, 'timestamp': ts}
                            # print(f"🎯 MockPageMove: MI detection triggered! Confidence={confidence:.3f}")
                            self.status_lbl.config(text=f"Motor Imagery detected! conf={confidence:.2f}")
                            self.detail_lbl.config(text="Executing arm sequence...")
                            # Execute arm sequence directly in test
                            threading.Thread(target=self._execute_arm_sequence, daemon=True).start()

                    # Restart the App-level MIManager if needed and set callback
                    if not self.parent.mi._running:
                        # print("🔄 MockPageMove: Restarting App-level MIManager")
                        self.parent.mi.start(
                            input_queue=self.parent._mi_detection_queue,
                            result_callback=on_detection,
                            poll_interval=0.1
                        )
                    else:
                        self.parent.mi._result_callback = on_detection
                        # print("🔄 MockPageMove: Updated callback for running MIManager")
                
                def _execute_arm_sequence(self):
                    """Mock arm sequence execution."""
                    try:
                        arm = self.parent.arm
                        obj_id = getattr(self.parent, 'object_id', None)
                        dest_sel = getattr(self.parent, 'destination_id', None)
                        dest_map = {0: 4, 1: 11, 2: 4, 3: 11}
                        deposit_id = dest_map.get(dest_sel)

                        # print(f"🤖 MockArm: Starting sequence - obj_id={obj_id}, deposit_id={deposit_id}")

                        # Execute mock arm sequence
                        arm._update_markers()
                        arm.go_to_position(markerID=obj_id)
                        arm.pick()
                        arm.go_to_deposit(deposit_id)
                        arm.drop()
                        
                        self._arm_sequence_executed = True
                        # print(f"🤖 MockArm: Sequence completed successfully")
                        
                    except Exception as e:
                        # print(f"🤖 MockArm: Sequence error: {e}")

            # Run the test
            mock_app = MockApp()
            mock_page = MockPageMove(mock_app)
            
            # Simulate BCI result that should trigger MI detection
            bci_result = {
                'model': 'MI',
                'confidence': 0.75,
                'prediction': 1,  # Positive detection
                'class_name': 'right_hand',
                'timestamp': time.time()
            }
            
            # Process the BCI result
            success = mock_app._handle_bci_result(bci_result)
            
            # Wait for processing and arm sequence
            time.sleep(0.5)
            
            # Check results
            mi_detected = mock_page._mi_detected
            arm_executed = mock_page._arm_sequence_executed
            app_recorded = mock_app._latest_mi_detection is not None
            
            # Verify arm calls
            arm_calls_made = (
                mock_app.arm._update_markers.called and
                mock_app.arm.go_to_position.called and
                mock_app.arm.pick.called and
                mock_app.arm.go_to_deposit.called and
                mock_app.arm.drop.called
            )
            
            mock_app.cleanup()
            
            overall_success = all([success, mi_detected, arm_executed, app_recorded, arm_calls_made])
            
            self.log_test("PageMove MI Integration", overall_success, 
                         f"BCI={success}, MI detected={mi_detected}, arm executed={arm_executed}, recorded={app_recorded}, arm calls={arm_calls_made}")
            return overall_success
            
        except Exception as e:
            self.log_test("PageMove MI Integration", False, f"Error: {e}")
            return False

    def test_mi_threshold_behavior(self):
        """Test MI detection with different threshold values."""
        try:
            test_queue = queue.Queue()
            results = []
            
            def callback(detected, confidence, timestamp):
                results.append((detected, confidence))
                # print(f"🎯 Threshold test: detected={detected}, conf={confidence:.3f}")
            
            # Test with threshold 0.7
            mi_manager = MIManager(threshold=0.7)
            mi_manager.start(input_queue=test_queue, result_callback=callback, poll_interval=0.1)
            
            # Send signals with different confidence levels
            test_cases = [
                {'prob': 0.5, 'confidence': 0.5, 'expected': False},  # Below threshold
                {'prob': 0.8, 'confidence': 0.8, 'expected': True},   # Above threshold
                {'prob': 0.6, 'confidence': 0.6, 'expected': False},  # Below threshold
                {'prob': 0.9, 'confidence': 0.9, 'expected': True},   # Above threshold
            ]
            
            for case in test_cases:
                test_queue.put(case)
                time.sleep(0.15)  # Small delay between messages
            
            time.sleep(0.5)  # Wait for processing
            mi_manager.stop(wait=True)
            
            # Check results - only check detections that triggered callback
            positive_detections = [r for r in results if r[0] == True]
            expected_positive_count = sum(1 for case in test_cases if case['expected'])
            
            # Check that high confidence detections were detected
            high_conf_detected = any(r[1] >= 0.8 for r in positive_detections)
            
            success = len(positive_detections) == expected_positive_count and high_conf_detected
            self.log_test("MI Threshold Behavior", success, 
                         f"Expected {expected_positive_count} positive detections, got {len(positive_detections)}, high conf detected: {high_conf_detected}")
            return success
            
        except Exception as e:
            self.log_test("MI Threshold Behavior", False, f"Error: {e}")
            return False

    def test_mi_data_flow_integrity(self):
        """Test that MI data flows correctly through the entire pipeline."""
        try:
            # Track data at each stage
            pipeline_data = {
                'bci_result': None,
                'queue_message': None,
                'mi_detection': None,
                'arm_command': None
            }
            
            class TrackedApp:
                def __init__(self):
                    self._mi_detection_queue = queue.Queue()
                    self.mi = MIManager(threshold=0.5)
                    self._latest_mi_detection = None
                    self.arm_commands = []
                
                def start_mi(self):
                    def tracked_callback(detected, confidence, timestamp):
                        pipeline_data['mi_detection'] = {
                            'detected': detected,
                            'confidence': confidence,
                            'timestamp': timestamp
                        }
                        if detected:
                            # Simulate arm command
                            pipeline_data['arm_command'] = {
                                'action': 'pick_and_place',
                                'confidence': confidence,
                                'timestamp': timestamp
                            }
                            self.arm_commands.append(pipeline_data['arm_command'])
                    
                    self.mi.start(
                        input_queue=self._mi_detection_queue,
                        result_callback=tracked_callback,
                        poll_interval=0.1
                    )
                
                def _handle_bci_result(self, result):
                    pipeline_data['bci_result'] = result
                    
                    if result.get('model') == 'MI':
                        conf = result.get('confidence', 0.0)
                        prediction = result.get('prediction', 0)
                        
                        msg = {
                            'prob': conf,
                            'confidence': conf,
                            'prediction': prediction,
                            'timestamp': result.get('timestamp', time.time())
                        }
                        pipeline_data['queue_message'] = msg
                        self._mi_detection_queue.put(msg)
                        return True
                    return False
                
                def cleanup(self):
                    self.mi.stop(wait=True)
            
            # Test the pipeline
            app = TrackedApp()
            app.start_mi()
            
            # Send test data
            test_bci_result = {
                'model': 'MI',
                'confidence': 0.8,
                'prediction': 1,
                'class_name': 'right_hand',
                'timestamp': time.time()
            }
            
            app._handle_bci_result(test_bci_result)
            time.sleep(0.3)  # Wait for processing
            
            app.cleanup()
            
            # Verify data integrity through pipeline
            stages_completed = sum([
                pipeline_data['bci_result'] is not None,
                pipeline_data['queue_message'] is not None,
                pipeline_data['mi_detection'] is not None,
                pipeline_data['arm_command'] is not None
            ])
            
            # Check data consistency
            original_confidence = test_bci_result['confidence']
            queue_confidence = pipeline_data['queue_message']['confidence'] if pipeline_data['queue_message'] else None
            detection_confidence = pipeline_data['mi_detection']['confidence'] if pipeline_data['mi_detection'] else None
            
            confidence_preserved = (
                original_confidence == queue_confidence == detection_confidence
            )
            
            success = stages_completed == 4 and confidence_preserved
            self.log_test("MI Data Flow Integrity", success, 
                         f"Stages completed: {stages_completed}/4, confidence preserved: {confidence_preserved}")
            return success
            
        except Exception as e:
            self.log_test("MI Data Flow Integrity", False, f"Error: {e}")
            return False

    def run_all_tests(self):
        """Run all end-to-end tests."""
        # print("🔄 Starting End-to-End MI Flow Tests...")
        # print("=" * 60)
        
        tests = [
            self.test_pageMove_mi_integration,
            self.test_mi_threshold_behavior,
            self.test_mi_data_flow_integrity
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
        # print(f"🏁 End-to-End Test Summary: {passed}/{total} tests passed")
        
        if passed == total:
            # print("✅ All end-to-end tests passed! Complete MI flow is working correctly.")
        else:
            # print("⚠️  Some tests failed. Please review the results above.")
        
        return passed == total

if __name__ == "__main__":
    tester = TestEndToEndMIFlow()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)
