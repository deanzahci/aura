#!/usr/bin/env python3
"""
Test script for MIV3LinearDiscriminantAnalysisModel multiprocessing functionality.
"""

import sys
import time
from multiprocessing import Process, Queue
import numpy as np
import logging

# Add app directory to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import MIV3LinearDiscriminantAnalysisModel

def test_basic_functionality():
    """Test basic model functionality without multiprocessing."""
    # print("=== Testing Basic MIV3LinearDiscriminantAnalysisModel Functionality ===")
    
    model = MIV3LinearDiscriminantAnalysisModel()
    
    # Test dummy data generation
    dummy_data = model.generate_dummy_eeg_data()
    # print(f"Generated dummy EEG data shape: {dummy_data.shape}")
    
    # Test prediction with dummy data
    confidence, predicted_class = model.predict(dummy_data)
    class_name = "MI_GRASP" if predicted_class == 1 else "REST"
    # print(f"Prediction: confidence={confidence:.3f}, class={predicted_class} ({class_name})")
    
    # Test feature extraction
    features = model.extract_features_from_epoch(dummy_data)
    # print(f"Extracted features shape: {features.shape}")
    
    # print("✓ Basic functionality test passed\n")

def test_multiprocessing():
    """Test multiprocessing functionality."""
    # print("=== Testing MIV3LinearDiscriminantAnalysisModel Multiprocessing ===")
    
    # Create queues for communication
    input_queue = Queue()
    output_queue = Queue()
    
    # Create and start the model process
    model = MIV3LinearDiscriminantAnalysisModel()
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
                'task_id': i + 1,
                'timestamp': time.time(),
                'eeg_data': None  # Will generate dummy data
            }
            input_queue.put(prediction_request)
            
            # Get prediction result
            result = output_queue.get(timeout=5.0)
            # print(f"Prediction {i+1}: confidence={result['confidence']:.3f}, "
                  f"class={result['predicted_class']} ({result['class_name']}), task_id={result['task_id']}")
        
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

def test_with_realistic_mi_data():
    """Test with simulated realistic motor imagery EEG data."""
    # print("=== Testing with Simulated Realistic MI EEG Data ===")
    
    model = MIV3LinearDiscriminantAnalysisModel()
    
    # Generate more realistic MI EEG data for both classes
    n_channels = len(model.mi_channels)
    n_samples = model.epoch_samples
    
    # Test both REST and MI_GRASP (right hand) classes
    for class_type in ['REST', 'MI_GRASP']:
        # print(f"\n--- Testing {class_type} ---")
        
        # Simulate MI EEG with ERD patterns
        t = np.linspace(0, model.epoch_duration, n_samples)
        eeg_data = np.zeros((n_samples, n_channels))
        
        for ch in range(n_channels):
            # Base rhythms
            mu = 6 * np.sin(2 * np.pi * 10 * t)
            beta = 3 * np.sin(2 * np.pi * 20 * t)
            noise = np.random.normal(0, 1, n_samples)
            
            eeg_data[:, ch] = mu + beta + noise
            
            # Add class-specific ERD patterns for right hand motor imagery
            if class_type == 'MI_GRASP' and ch in [2, 3, 4]:  # Central motor cortex
                # Right hand grasp: stronger ERD in contralateral (left) motor cortex
                suppression_strength = -4 if ch == 2 else -2  # Stronger on left motor cortex (C3)
                erd = suppression_strength * np.exp(-0.5 * ((t - 1.2) / 0.6) ** 2)  # ERD during imagery
                eeg_data[:, ch] += erd
        
        # Make prediction
        confidence, predicted_class = model.predict(eeg_data)
        predicted_name = 'MI_GRASP' if predicted_class == 1 else 'REST'
        correct = predicted_name == class_type
        
        # print(f"  Expected: {class_type}")
        # print(f"  Predicted: {predicted_name} (confidence: {confidence:.3f})")
        # print(f"  Correct: {'✓' if correct else '✗'}")
    
    # print("\n✓ Realistic MI EEG data test completed\n")

def test_mi_integration_example():
    """Test MI integration in a BCI-like scenario."""
    # print("=== Testing MI Integration Example ===")
    
    # Create queues for communication
    input_queue = Queue()
    output_queue = Queue()
    
    # Create and start the MI model process
    model = MIV3LinearDiscriminantAnalysisModel()
    process = Process(target=model.start, args=(input_queue, output_queue))
    process.start()
    
    try:
        # Wait for initialization
        initial_status = output_queue.get(timeout=5.0)
        # print(f"MI Model initialized: {initial_status['model_loaded']}")
        
        # Simulate motor imagery tasks
        tasks = ['REST', 'MI_GRASP', 'REST', 'MI_GRASP', 'REST']
        
        # print(f"\n🧠 Simulating {len(tasks)} motor imagery tasks...")
        
        predictions = []
        
        for i, task in enumerate(tasks):
            # print(f"\n--- Task {i+1}: {task} ---")
            if task == 'MI_GRASP':
                # print(f"💭 Imagining right hand grasp...")
            else:
                # print(f"💭 Relaxing (REST state)...")
            
            # Send prediction request
            prediction_request = {
                'command': 'predict',
                'task_id': i + 1,
                'task_name': task,
                'timestamp': time.time(),
                'eeg_data': None  # Model will generate appropriate dummy data
            }
            
            input_queue.put(prediction_request)
            
            # Get prediction result
            result = output_queue.get(timeout=5.0)
            
            # Process the prediction
            confidence = result['confidence']
            predicted_class = result['predicted_class']
            class_name = result['class_name']
            
            # print(f"🤖 Prediction: {class_name}")
            # print(f"📊 Confidence: {confidence:.3f}")
            
            predictions.append({
                'task': task,
                'predicted_class': predicted_class,
                'class_name': class_name,
                'confidence': confidence,
                'result': result
            })
            
            # Simulate delay between tasks
            time.sleep(0.3)
        
        # Analyze results
        # print(f"\n📈 Results Summary:")
        # print("=" * 30)
        
        rest_predictions = [p for p in predictions if p['predicted_class'] == 0]
        mi_predictions = [p for p in predictions if p['predicted_class'] == 1]
        
        # print(f"🔄 Total tasks: {len(predictions)}")
        # print(f"� REST predictions: {len(rest_predictions)}")
        # print(f"✋ MI_GRASP predictions: {len(mi_predictions)}")
        # print(f"📊 Average confidence: {np.mean([p['confidence'] for p in predictions]):.3f}")
        
        # print(f"\n📋 All predictions:")
        for i, p in enumerate(predictions):
            # print(f"  Task {i+1}: {p['task']} → {p['class_name']} ({p['confidence']:.3f})")
        
    except Exception as e:
        # print(f"❌ Error during MI integration test: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean shutdown
        # print(f"\n🛑 Shutting down MI model process...")
        input_queue.put({'command': 'stop'})
        process.join(timeout=5.0)
        
        if process.is_alive():
            # print("Force terminating process...")
            process.terminate()
            process.join()
        
        # print("✅ MI integration test completed")

if __name__ == "__main__":
    # Configure logging
    # logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # print("MIV3LinearDiscriminantAnalysisModel Test Suite")
    # print("=" * 60)
    
    try:
        # Run tests
        test_basic_functionality()
        test_with_realistic_mi_data()
        test_multiprocessing()
        test_mi_integration_example()
        
        # print("🎉 All MI model tests completed!")
        
    except Exception as e:
        # print(f"❌ Test suite failed: {e}")
        import traceback
        traceback.print_exc()
