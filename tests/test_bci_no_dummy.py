#!/usr/bin/env python3
"""
Test script for BCI system without dummy data
"""

import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import BCIMultiprocessingManager, example_result_callback

def test_bci_system():
    """Test the BCI system for a short duration."""
    
    # Configure logging
    # logging.basicConfig(
        level=# logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # print("🧪 Testing BCI System (No Dummy Data)")
    # print("=" * 50)
    
    # Create configuration that forces synthetic data from acquire_eeg.py
    eeg_config = {
        'CHANNEL_COUNT': 8,
        'SAMPLE_RATE': 250,
        'WINDOW_SIZE': 625,  # 2.5 seconds
        'USE_SYNTHETIC': True,  # Force synthetic data from acquire_eeg.py
        'OVERLAP': 0.5,
        'BUFFER_SIZE': 1000,
        'QUEUE_SIZE': 50,
    }
    
    # print(f"📋 Configuration: {eeg_config}")
    
    # Create BCI manager
    try:
        bci_manager = BCIMultiprocessingManager(eeg_config)
        bci_manager.add_result_callback(example_result_callback)
        # print("✅ BCI Manager created successfully")
    except Exception as e:
        # print(f"❌ Failed to create BCI Manager: {e}")
        return False
    
    # Test system start
    try:
        # print("\n📊 Starting BCI system...")
        if bci_manager.start():
            # print("✅ BCI system started successfully")
            
            # Run for a short duration
            # print("⏱️ Running for 5 seconds...")
            start_time = time.time()
            
            while (time.time() - start_time) < 5:
                # Check system status occasionally
                if int(time.time() - start_time) % 2 == 0:
                    status = bci_manager.get_system_status()
                    # print(f"🔍 System Status: processes alive = {status.get('p300_process_alive', False)}, {status.get('mi_process_alive', False)}")
                
                time.sleep(0.5)
            
            # print("🛑 Stopping BCI system...")
            bci_manager.stop()
            # print("✅ BCI system stopped successfully")
            return True
            
        else:
            # print("❌ Failed to start BCI system")
            return False
            
    except Exception as e:
        # print(f"❌ Error during BCI operation: {e}")
        try:
            bci_manager.stop()
        except:
            pass
        return False

if __name__ == "__main__":
    success = test_bci_system()
    # print(f"\n{'✅ Test PASSED' if success else '❌ Test FAILED'}")
