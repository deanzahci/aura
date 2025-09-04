#!/usr/bin/env python3
"""
Test script for BCI logic only - no arm dependencies
"""

import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import BCIMultiprocessingManager

def test_bci_logic_only():
    """Test BCI logic without arm dependencies."""
    
    # Configure logging
    # logging.basicConfig(
        level=# logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # print("🧪 Testing BCI Logic Only (No Arm)")
    # print("=" * 50)
    
    # Test 1: OpenBCI Connection
    # print("\n📊 Test 1: OpenBCI Connection")
    eeg_config = {
        'CHANNEL_COUNT': 8,
        'SAMPLE_RATE': 250,
        'WINDOW_SIZE': 625,  # 2.5 seconds
        'USE_SYNTHETIC': False,  # Try real OpenBCI first
        'OVERLAP': 0.5,
        'BUFFER_SIZE': 1000,
        'QUEUE_SIZE': 50,
    }
    
    try:
        bci_manager = BCIMultiprocessingManager(eeg_config)
        
        # Track BCI events
        p300_events = []
        mi_events = []
        
        def bci_callback(result):
            model = result.get('model', 'Unknown')
            timestamp = result.get('timestamp', time.time())
            
            if model == 'P300':
                prob = result.get('probability', 0)
                pred = result.get('prediction', 0)
                stimulus = result.get('stimulus_name', 'unknown')
                event = {
                    'timestamp': timestamp,
                    'probability': prob,
                    'prediction': pred,
                    'stimulus': stimulus
                }
                p300_events.append(event)
                # print(f"🧠 P300: {stimulus} -> {prob:.3f} ({'TARGET' if pred else 'NON-TARGET'})")
                
            elif model == 'MI':
                conf = result.get('confidence', 0)
                class_name = result.get('class_name', 'unknown')
                event = {
                    'timestamp': timestamp,
                    'confidence': conf,
                    'class': class_name
                }
                mi_events.append(event)
                # print(f"✋ MI: {class_name} (confidence: {conf:.3f})")
        
        bci_manager.add_result_callback(bci_callback)
        
        if bci_manager.start():
            # print("✅ OpenBCI connection successful")
            openbci_working = True
        else:
            # print("❌ OpenBCI connection failed, falling back to synthetic")
            openbci_working = False
            
    except Exception as e:
        # print(f"❌ OpenBCI setup error: {e}")
        openbci_working = False
    
    # Test 2: BCI Logic Processing
    # print("\n🧠 Test 2: BCI Logic Processing")
    if openbci_working:
        # print("✅ BCI system is working")
        # print("🎯 Testing BCI signal processing logic...")
        
        # Run BCI processing test for 15 seconds
        # print("⏱️ Running BCI processing test for 15 seconds...")
        start_time = time.time()
        
        while (time.time() - start_time) < 15:
            # Check system status every 2 seconds
            if int(time.time() - start_time) % 2 == 0:
                status = bci_manager.get_system_status()
                p300_alive = status.get('p300_process_alive', False)
                mi_alive = status.get('mi_process_alive', False)
                eeg_status = status.get('eeg_status', {})
                has_fresh_data = eeg_status.get('has_fresh_data', False)
                
                # print(f"🔍 System Status: P300={p300_alive}, MI={mi_alive}, Fresh Data={has_fresh_data}")
            
            time.sleep(0.5)
        
        # print("✅ BCI processing test completed")
        
        # Test 3: Results Analysis
        # print("\n📊 Test 3: BCI Results Analysis")
        # print(f"📈 P300 Events Detected: {len(p300_events)}")
        # print(f"📈 MI Events Detected: {len(mi_events)}")
        
        if p300_events:
            # print("\n🧠 P300 Event Summary:")
            target_events = [e for e in p300_events if e['prediction'] == 1]
            non_target_events = [e for e in p300_events if e['prediction'] == 0]
            # print(f"  - Target detections: {len(target_events)}")
            # print(f"  - Non-target detections: {len(non_target_events)}")
            if target_events:
                avg_confidence = sum(e['probability'] for e in target_events) / len(target_events)
                # print(f"  - Average target confidence: {avg_confidence:.3f}")
        
        if mi_events:
            # print("\n✋ MI Event Summary:")
            high_confidence_events = [e for e in mi_events if e['confidence'] > 0.7]
            # print(f"  - High confidence events (>0.7): {len(high_confidence_events)}")
            if mi_events:
                avg_confidence = sum(e['confidence'] for e in mi_events) / len(mi_events)
                # print(f"  - Average MI confidence: {avg_confidence:.3f}")
        
        # Test 4: Logic Validation
        # print("\n✅ Test 4: Logic Validation")
        logic_passed = True
        
        # Check if we're getting data
        if len(p300_events) == 0 and len(mi_events) == 0:
            # print("⚠️  No BCI events detected - check if models are processing data")
            logic_passed = False
        else:
            # print("✅ BCI events are being processed")
        
        # Check if P300 events have reasonable probabilities
        if p300_events:
            valid_probs = [e for e in p300_events if 0 <= e['probability'] <= 1]
            if len(valid_probs) == len(p300_events):
                # print("✅ P300 probabilities are valid (0-1 range)")
            else:
                # print("❌ Some P300 probabilities are invalid")
                logic_passed = False
        
        # Check if MI events have reasonable confidences
        if mi_events:
            valid_confs = [e for e in mi_events if 0 <= e['confidence'] <= 1]
            if len(valid_confs) == len(mi_events):
                # print("✅ MI confidences are valid (0-1 range)")
            else:
                # print("❌ Some MI confidences are invalid")
                logic_passed = False
        
        return logic_passed
        
    else:
        # print("❌ BCI system not working - cannot test logic")
        return False
    
    finally:
        # Cleanup
        if 'bci_manager' in locals():
            bci_manager.stop()

if __name__ == "__main__":
    success = test_bci_logic_only()
    # print(f"\n{'✅ BCI Logic Test PASSED' if success else '❌ BCI Logic Test FAILED'}")
