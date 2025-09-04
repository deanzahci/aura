#!/usr/bin/env python3
"""
Test script for P300V1RandomForestModel multiprocessing functionality.
"""

import sys
import time
from multiprocessing import Process, Queue
import numpy as np
import logging

# Add app directory to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import P300V1RandomForestModel

def test_basic_functionality():
    """Test basic model functionality without multiprocessing."""
    # print("=== Testing Basic P300V1RandomForestModel Functionality ===")
    
    model = P300V1RandomForestModel()
    
    # Test dummy data generation
    dummy_data = model.generate_dummy_eeg_data()
    # print(f"Generated dummy EEG data shape: {dummy_data.shape}")
    
    # Test prediction with dummy data
    eeg_epoch = dummy_data.T  # Convert to (channels, time_samples)
    probability, prediction = model.predict(eeg_epoch)
    # print(f"Prediction: probability={probability:.3f}, class={prediction}")
    
    # Test feature extraction
    features = model.extract_features_from_epoch(eeg_epoch)
    # print(f"Extracted features shape: {features.shape}")
    
    # print("✓ Basic functionality test passed\n")

def test_multiprocessing():
    """Test multiprocessing functionality."""
    # print("=== Testing P300V1RandomForestModel Multiprocessing ===")
    
    # Create queues for communication
    input_queue = Queue()
    output_queue = Queue()
    
    # Create and start the model process
    model = P300V1RandomForestModel()
    process = Process(target=model.start, args=(input_queue, output_queue))
    process.start()
    
    try:
        # Wait for initial status
        initial_status = output_queue.get(timeout=5.0)
        # print(f"Model status: {initial_status}")
        
        # Send prediction requests
        for i in range(3):
            prediction_request = {
                'command': 'predict',
                'stimulus_id': i + 1,
                'timestamp': time.time(),
                'eeg_data': None  # Will generate dummy data
            }
            input_queue.put(prediction_request)
            
            # Get prediction result
            result = output_queue.get(timeout=5.0)
            # print(f"Prediction {i+1}: probability={result['probability']:.3f}, "
                  f"class={result['prediction']}, stimulus_id={result['stimulus_id']}")
        
        # Send stop command
        input_queue.put({'command': 'stop'})
        
        # Wait for process to finish
        process.join(timeout=5.0)
        if process.is_alive():
            process.terminate()
            process.join()
        
        # print("✓ Multiprocessing test passed\n")
        
    except Exception as e:
        # print(f"✗ Multiprocessing test failed: {e}")
        if process.is_alive():
            process.terminate()
            process.join()

def test_with_real_eeg_data():
    """Test with simulated realistic EEG data."""
    # print("=== Testing with Simulated Realistic EEG Data ===")
    
    model = P300V1RandomForestModel()
    
    # Generate more realistic EEG data
    n_channels = len(model.p300_channels)
    n_samples = model.epoch_samples
    
    # Simulate EEG with P300 component
    t = np.linspace(0, model.epoch_tmax, n_samples)
    eeg_data = np.zeros((n_channels, n_samples))
    
    for ch in range(n_channels):
        # Base EEG with alpha and beta components
        alpha = 8 * np.sin(2 * np.pi * 10 * t) * np.exp(-t)  # Decaying alpha
        beta = 3 * np.sin(2 * np.pi * 20 * t)
        noise = np.random.normal(0, 1.5, n_samples)
        
        # Add P300 component (positive deflection around 300ms)
        p300_peak = int(0.3 * model.fs)
        p300_component = 12 * np.exp(-0.5 * ((np.arange(n_samples) - p300_peak) / 15) ** 2)
        
        eeg_data[ch, :] = alpha + beta + noise + p300_component
    
    # Make prediction
    probability, prediction = model.predict(eeg_data)
    # print(f"Realistic EEG prediction: probability={probability:.3f}, class={prediction}")
    
    # Test multiple epochs
    for i in range(5):
        # Add some variation
        varied_data = eeg_data + np.random.normal(0, 0.5, eeg_data.shape)
        prob, pred = model.predict(varied_data)
        # print(f"Epoch {i+1}: probability={prob:.3f}, class={pred}")
    
    # print("✓ Realistic EEG data test passed\n")

if __name__ == "__main__":
    # Configure logging
    # logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # print("P300V1RandomForestModel Test Suite")
    # print("=" * 50)
    
    try:
        # Run tests
        test_basic_functionality()
        test_with_real_eeg_data()
        test_multiprocessing()
        
        # print("🎉 All tests passed! The P300V1RandomForestModel is ready for use.")
        
    except Exception as e:
        # print(f"❌ Test suite failed: {e}")
        import traceback
        traceback.print_exc()
