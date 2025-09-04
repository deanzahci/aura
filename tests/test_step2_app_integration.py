#!/usr/bin/env python3
"""
Test Step 2: App-level integration of MIManager detection_queue functionality.

This validates that the App class properly forwards MI BCI results
to the MIManager via detection_queue instead of the old polling method.

After Step 1 (MIManager enhancement) and Step 2 (App integration), 
we should have a complete BCI flow: BCIManager → App._handle_bci_result() → MIManager.detection_queue
"""

import unittest
import threading
import time
import queue
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the project root to the path for imports
sys.path.append('/Users/koichi/Projects/aura')

from app.ml_manager import MIManager
from app.config import Config


class TestStep2AppIntegration(unittest.TestCase):
    """Test the App-level integration with MIManager detection_queue."""

    def setUp(self):
        """Set up test environment."""
        # Create MIManager with detection_queue
        self.mi_detection_queue = queue.Queue()
        self.mi = MIManager()
        self.mi.attach_detection_queue(self.mi_detection_queue)
        
        # Create a mock App instance for testing key methods
        self.mock_app = Mock()
        self.mock_app.mi = self.mi
        
        # Import the actual _handle_bci_result method from App
        from app.main import App
        # Bind the method to our mock app
        self.mock_app._handle_bci_result = App._handle_bci_result.__get__(self.mock_app)
        self.mock_app._on_mi_detected = Mock()  # Mock this method to avoid side effects

    def test_mi_manager_mode_after_integration(self):
        """Test that MIManager is in detection_queue mode after App integration."""
        # Should be in detection_queue mode (not polling)
        self.assertEqual(self.mock_app.mi.get_mode(), 'queue')
        # print("✅ App.mi.get_mode() == 'queue' (detection_queue mode)")
        
        # Should have a detection_queue
        self.assertIsNotNone(self.mock_app.mi.detection_queue)
        # print("✅ App.mi.detection_queue is not None")
        
        # Should not be in polling mode (if attribute exists)
        if hasattr(self.mock_app.mi, 'is_running'):
            self.assertFalse(self.mock_app.mi.is_running)
            # print("✅ App.mi.is_running == False (not polling)")
        else:
            # print("✅ App.mi.is_running attribute not found (queue mode only)")

    def test_handle_bci_result_mi_integration(self):
        """Test that _handle_bci_result properly forwards MI results to detection_queue."""
        # Simulate a BCI result from the MI model
        mi_result = {
            'model': 'MI',
            'prediction': 1,
            'confidence': 0.85,
            'class_name': 'motor_imagery',
            'timestamp': time.time()
        }
        
        # Clear any existing items in the queue
        while not self.mi_detection_queue.empty():
            self.mi_detection_queue.get_nowait()
        
        # Call _handle_bci_result with MI result
        self.mock_app._handle_bci_result(mi_result)
        
        # Verify the result was put into the detection_queue
        self.assertFalse(self.mi_detection_queue.empty(), "Detection queue should contain the MI result")
        
        # Get the queued message
        queued_msg = self.mi_detection_queue.get_nowait()
        
        # Verify the message format matches the expected pattern
        self.assertEqual(queued_msg['prediction'], 1)
        self.assertEqual(queued_msg['confidence'], 0.85)
        self.assertEqual(queued_msg['class_name'], 'motor_imagery')
        self.assertIn('timestamp', queued_msg)
        self.assertEqual(queued_msg['type'], 'prediction')
        
        # print("✅ MI BCI result properly forwarded to MIManager.detection_queue")
        # print(f"✅ Queued message: {queued_msg}")

    def test_handle_bci_result_p300_passthrough(self):
        """Test that P300 results are still handled correctly (passthrough test)."""
        # Create a mock P300Manager with detection_queue
        mock_p300_queue = queue.Queue()
        self.mock_app.p300 = Mock()
        self.mock_app.p300.detection_queue = mock_p300_queue
        self.mock_app._on_p300_detected = Mock()
        
        # Simulate a P300 BCI result
        p300_result = {
            'model': 'P300',
            'detected_id': 2,
            'confidence': 0.78,
            'timestamp': time.time()
        }
        
        # Call _handle_bci_result with P300 result
        self.mock_app._handle_bci_result(p300_result)
        
        # P300 results should go to P300Manager, not MIManager
        self.assertTrue(self.mi_detection_queue.empty(), "MI queue should remain empty for P300 results")
        # print("✅ P300 BCI result correctly bypassed MIManager.detection_queue")

    def test_handle_bci_result_status_messages(self):
        """Test that status messages are properly ignored."""
        # Simulate a status message
        status_result = {
            'type': 'status',
            'message': 'P300 model ready',
            'model': 'P300'
        }
        
        # Call _handle_bci_result with status message
        self.mock_app._handle_bci_result(status_result)
        
        # Status messages should not affect the detection queue
        self.assertTrue(self.mi_detection_queue.empty(), "Status messages should not be queued")
        # print("✅ Status messages properly ignored by BCI result handler")

    def test_missing_detection_queue_error_handling(self):
        """Test error handling when detection_queue is not available."""
        # Create a MIManager without detection_queue
        broken_mi = MIManager()
        self.mock_app.mi = broken_mi
        
        # Simulate an MI result
        mi_result = {
            'model': 'MI',
            'prediction': 1,
            'confidence': 0.85,
            'class_name': 'motor_imagery',
            'timestamp': time.time()
        }
        
        # This should not raise an exception, but should log an error
        try:
            self.mock_app._handle_bci_result(mi_result)
            # print("✅ Missing detection_queue handled gracefully without exception")
        except Exception as e:
            self.fail(f"_handle_bci_result should handle missing detection_queue gracefully, but raised: {e}")

    def test_main_script_initialization(self):
        """Test that the main script properly initializes MIManager with detection_queue."""
        # This tests the changes we made to the __main__ section
        
        # Create a new MIManager and attach detection_queue like the main script does
        import queue
        mi_detection_queue = queue.Queue()
        mi = MIManager()
        mi.attach_detection_queue(mi_detection_queue)
        
        # Verify the configuration
        self.assertEqual(mi.get_mode(), 'queue')
        self.assertIsNotNone(mi.detection_queue)
        
        # Check is_running if attribute exists
        if hasattr(mi, 'is_running'):
            self.assertFalse(mi.is_running)
            # print("✅ Main script properly initializes MIManager with queue mode (detection_queue), not running")
        else:
            # print("✅ Main script properly initializes MIManager with queue mode (detection_queue)")


def run_step2_tests():
    """Run all Step 2 integration tests."""
    # print("🧪 Starting Step 2: App Integration Tests")
    # print("=" * 60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestStep2AppIntegration)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    if result.wasSuccessful():
        # print("\n" + "=" * 60)
        # print("🎉 Step 2 COMPLETE: All App integration tests passed!")
        # print("✅ MIManager properly integrated with App-level BCI result handling")
        # print("✅ MI BCI results flow correctly: BCIManager → App → MIManager.detection_queue")
        # print("✅ Ready for Step 3: PageMove simplification")
        return True
    else:
        # print("\n" + "=" * 60)
        # print("❌ Step 2 FAILED: Some tests failed")
        # print(f"Failures: {len(result.failures)}")
        # print(f"Errors: {len(result.errors)}")
        return False

if __name__ == '__main__':
    success = run_step2_tests()
    sys.exit(0 if success else 1)
