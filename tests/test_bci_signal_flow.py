#!/usr/bin/env python3
"""
Test script for BCI signal flow - no arm dependencies
"""

import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import BCIMultiprocessingManager

def test_bci_signal_flow():
    """Test BCI signal flow without arm dependencies."""
    
    # Configure logging
    # logging.basicConfig(
        level=# logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # print("🧪 Testing BCI Signal Flow (No Arm)")
    # print("=" * 50)
    
    # Test 1: BCI System Setup
    # print("\n📊 Test 1: BCI System Setup")
    eeg_config = {
        'CHANNEL_COUNT': 8,
        'SAMPLE_RATE': 250,
        'WINDOW_SIZE': 625,  # 2.5 seconds
        'USE_SYNTHETIC': True,  # Use synthetic data for testing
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
                # print(f"🎯 BCI → ARM: P300 signal detected! Stimulus={stimulus}, Probability={prob:.3f}, Prediction={'TARGET' if pred else 'NON-TARGET'}")
                
            elif model == 'MI':
                conf = result.get('confidence', 0)
                class_name = result.get('class_name', 'unknown')
                event = {
                    'timestamp': timestamp,
                    'confidence': conf,
                    'class': class_name
                }
                mi_events.append(event)
                # print(f"🎯 BCI → ARM: MI signal detected! Class={class_name}, Confidence={conf:.3f}")
        
        bci_manager.add_result_callback(bci_callback)
        
        if bci_manager.start():
            # print("✅ BCI system started successfully")
            # print("🔗 BCI → ARM: Connection established! Ready to send signals to arm.")
            bci_working = True
        else:
            # print("❌ Failed to start BCI system")
            bci_working = False
            
    except Exception as e:
        # print(f"❌ BCI setup error: {e}")
        bci_working = False
    
    # Test 2: Signal Flow Testing
    # print("\n🧠 Test 2: BCI Signal Flow")
    if bci_working:
        # print("✅ BCI system is working")
        # print("🎯 Testing BCI signal processing and flow...")
        
        # Run signal flow test for 20 seconds
        # print("⏱️ Running signal flow test for 20 seconds...")
        start_time = time.time()
        
        while (time.time() - start_time) < 20:
            # Check system status every 3 seconds
            if int(time.time() - start_time) % 3 == 0:
                status = bci_manager.get_system_status()
                p300_alive = status.get('p300_process_alive', False)
                mi_alive = status.get('mi_process_alive', False)
                eeg_status = status.get('eeg_status', {})
                has_fresh_data = eeg_status.get('has_fresh_data', False)
                
                # print(f"🔍 System Status: P300={p300_alive}, MI={mi_alive}, Fresh Data={has_fresh_data}")
            
            time.sleep(0.5)
        
        # print("✅ Signal flow test completed")
        
        # Test 3: Results Analysis
        # print("\n📊 Test 3: Signal Flow Results")
        # print(f"📈 P300 Signals Generated: {len(p300_events)}")
        # print(f"📈 MI Signals Generated: {len(mi_events)}")
        
        if p300_events:
            # print("\n🧠 P300 Signal Summary:")
            target_events = [e for e in p300_events if e['prediction'] == 1]
            non_target_events = [e for e in p300_events if e['prediction'] == 0]
            # print(f"  - Target signals: {len(target_events)}")
            # print(f"  - Non-target signals: {len(non_target_events)}")
            if target_events:
                avg_confidence = sum(e['probability'] for e in target_events) / len(target_events)
                # print(f"  - Average target confidence: {avg_confidence:.3f}")
        
        if mi_events:
            # print("\n✋ MI Signal Summary:")
            high_confidence_events = [e for e in mi_events if e['confidence'] > 0.7]
            # print(f"  - High confidence signals (>0.7): {len(high_confidence_events)}")
            if mi_events:
                avg_confidence = sum(e['confidence'] for e in mi_events) / len(mi_events)
                # print(f"  - Average MI confidence: {avg_confidence:.3f}")
        
        # Test 4: Signal Flow Validation
        # print("\n✅ Test 4: Signal Flow Validation")
        signal_flow_passed = True
        
        # Check if signals are being generated
        if len(p300_events) == 0 and len(mi_events) == 0:
            # print("⚠️  No BCI signals generated - check if models are processing data")
            signal_flow_passed = False
        else:
            # print("✅ BCI signals are being generated and flowing to arm")
        
        # Check signal quality
        if p300_events:
            valid_probs = [e for e in p300_events if 0 <= e['probability'] <= 1]
            if len(valid_probs) == len(p300_events):
                # print("✅ P300 signal probabilities are valid")
            else:
                # print("❌ Some P300 signal probabilities are invalid")
                signal_flow_passed = False
        
        if mi_events:
            valid_confs = [e for e in mi_events if 0 <= e['confidence'] <= 1]
            if len(valid_confs) == len(mi_events):
                # print("✅ MI signal confidences are valid")
            else:
                # print("❌ Some MI signal confidences are invalid")
                signal_flow_passed = False
        
        return signal_flow_passed
        
    else:
        # print("❌ BCI system not working - cannot test signal flow")
        return False
    
    # Cleanup
    if 'bci_manager' in locals():
        bci_manager.stop()

if __name__ == "__main__":
    success = test_bci_signal_flow()
    # print(f"\n{'✅ BCI Signal Flow Test PASSED' if success else '❌ BCI Signal Flow Test FAILED'}")
