#!/usr/bin/env python3
"""
Test script for OpenBCI connection and arm control integration
"""

import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import BCIMultiprocessingManager
from app.arm import ArmController

def test_openbci_arm_integration():
    """Test OpenBCI connection and arm control integration."""
    
    # Configure logging
    # logging.basicConfig(
        level=# logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # print("🧪 Testing OpenBCI + Arm Integration")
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
        
        def bci_callback(result):
            model = result.get('model', 'Unknown')
            if model == 'P300':
                prob = result.get('probability', 0)
                pred = result.get('prediction', 0)
                # print(f"🧠 P300: {prob:.3f} ({'TARGET' if pred else 'NON-TARGET'})")
            elif model == 'MI':
                conf = result.get('confidence', 0)
                # print(f"✋ MI: {conf:.3f}")
        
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
    
    # Test 2: Arm Control
    # print("\n🤖 Test 2: Arm Control")
    try:
        arm = ArmController()
        # print("✅ Arm controller initialized")
        
        # Test basic arm movements
        # print("🔄 Testing arm movements...")
        
        # Test marker detection
        # print("📷 Updating marker positions...")
        arm._update_markers()
        # print("✅ Marker detection completed")
        
        # Test basic arm functions
        # print("🔄 Testing pick/drop functions...")
        arm.pick()
        time.sleep(2)
        arm.drop()
        # print("✅ Pick/drop test completed")
        
        arm_working = True
        
    except Exception as e:
        # print(f"❌ Arm control error: {e}")
        arm_working = False
    
    # Test 3: Integration
    # print("\n🔗 Test 3: BCI-Arm Integration")
    if openbci_working and arm_working:
        # print("✅ Both OpenBCI and Arm are working")
        # print("🎯 Ready for BCI-controlled arm movements!")
        
        # Run integration test for 10 seconds
        # print("⏱️ Running integration test for 10 seconds...")
        start_time = time.time()
        
        while (time.time() - start_time) < 10:
            # Check system status
            if int(time.time() - start_time) % 2 == 0:
                status = bci_manager.get_system_status()
                # print(f"🔍 System Status: BCI={status.get('p300_process_alive', False)}, Arm=Ready")
            time.sleep(0.5)
        
        # print("✅ Integration test completed")
        return True
    else:
        # print("❌ Integration failed - one or both components not working")
        return False
    
    # Cleanup
    if 'bci_manager' in locals():
        bci_manager.stop()
    if 'arm' in locals():
        arm.close()

if __name__ == "__main__":
    success = test_openbci_arm_integration()
    # print(f"\n{'✅ Integration Test PASSED' if success else '❌ Integration Test FAILED'}")
