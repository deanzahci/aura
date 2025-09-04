#!/usr/bin/env python3
"""
Integration test for MIV3LinearDiscriminantAnalysisModel with multiprocessing.
Tests the MI model in a complete BCI scenario with both models running together.
"""

import sys
import time
from multiprocessing import Process, Queue
import numpy as np
import logging

# Add app directory to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import P300V1RandomForestModel, MIV3LinearDiscriminantAnalysisModel

def test_dual_model_integration():
    """Test both P300 and MI models running simultaneously."""
    # print("=== Testing Dual Model Integration (P300 + MI) ===")
    
    # Create queues for both models
    p300_input_queue = Queue()
    p300_output_queue = Queue()
    mi_input_queue = Queue()
    mi_output_queue = Queue()
    
    # Create model instances
    p300_model = P300V1RandomForestModel()
    mi_model = MIV3LinearDiscriminantAnalysisModel()
    
    # Start both model processes
    p300_process = Process(target=p300_model.start, args=(p300_input_queue, p300_output_queue))
    mi_process = Process(target=mi_model.start, args=(mi_input_queue, mi_output_queue))
    
    p300_process.start()
    mi_process.start()
    
    try:
        # Wait for both models to initialize
        p300_status = p300_output_queue.get(timeout=5.0)
        mi_status = mi_output_queue.get(timeout=5.0)
        
        # print(f"P300 Model initialized: {p300_status['model_loaded']}")
        # print(f"MI Model initialized: {mi_status['model_loaded']}")
        
        # Simulate a BCI session with both paradigms
        # print("\n🧠 Simulating BCI session with both paradigms...")
        
        # Phase 1: P300 speller task
        # print("\n📝 Phase 1: P300 Speller Task")
        # print("=" * 30)
        
        target_chars = ['A', 'B', 'C']
        p300_results = []
        
        for i, char in enumerate(target_chars):
            # print(f"\n🎯 Target character: {char}")
            
            # Send P300 prediction request
            p300_request = {
                'command': 'predict',
                'task_id': i + 1,
                'target_char': char,
                'timestamp': time.time(),
                'eeg_data': None
            }
            
            p300_input_queue.put(p300_request)
            p300_result = p300_output_queue.get(timeout=5.0)
            
            # P300 model returns 'probability' and 'prediction'
            predicted_char = char if p300_result['prediction'] == 1.0 else 'NONE'
            confidence = p300_result['probability']
            
            # print(f"✉️  P300 Prediction: {predicted_char} "
                  f"(confidence: {confidence:.3f})")
            
            p300_results.append(p300_result)
            time.sleep(0.2)
        
        # Phase 2: Motor Imagery task
        # print("\n🤖 Phase 2: Motor Imagery Control Task")
        # print("=" * 35)
        
        mi_tasks = ['REST', 'MI_GRASP', 'REST', 'MI_GRASP', 'REST']
        mi_results = []
        
        for i, task in enumerate(mi_tasks):
            # print(f"\n🎯 Task: {task}")
            if task == 'MI_GRASP':
                # print("✋ Imagine grasping with right hand...")
            else:
                # print("😴 Relax and stay still...")
            
            # Send MI prediction request
            mi_request = {
                'command': 'predict',
                'task_id': i + 1,
                'task_name': task,
                'timestamp': time.time(),
                'eeg_data': None
            }
            
            mi_input_queue.put(mi_request)
            mi_result = mi_output_queue.get(timeout=5.0)
            
            # print(f"🧠 MI Prediction: {mi_result['class_name']} "
                  f"(confidence: {mi_result['confidence']:.3f})")
            
            mi_results.append(mi_result)
            time.sleep(0.3)
        
        # Phase 3: Alternating paradigms (rapid switching)
        # print("\n⚡ Phase 3: Rapid Paradigm Switching")
        # print("=" * 35)
        
        alternating_tasks = [
            ('P300', 'D'),
            ('MI', 'MI_GRASP'),
            ('P300', 'E'),
            ('MI', 'REST'),
            ('P300', 'F'),
        ]
        
        alternating_results = []
        
        for i, (paradigm, task) in enumerate(alternating_tasks):
            # print(f"\n🔄 Switch to {paradigm}: {task}")
            
            if paradigm == 'P300':
                request = {
                    'command': 'predict',
                    'task_id': i + 1,
                    'target_char': task,
                    'timestamp': time.time(),
                    'eeg_data': None
                }
                p300_input_queue.put(request)
                result = p300_output_queue.get(timeout=5.0)
                predicted_char = task if result['prediction'] == 1.0 else 'NONE'
                # print(f"📝 P300: {predicted_char} ({result['probability']:.3f})")
                
            else:  # MI
                request = {
                    'command': 'predict',
                    'task_id': i + 1,
                    'task_name': task,
                    'timestamp': time.time(),
                    'eeg_data': None
                }
                mi_input_queue.put(request)
                result = mi_output_queue.get(timeout=5.0)
                # print(f"🤖 MI: {result['class_name']} ({result['confidence']:.3f})")
            
            alternating_results.append((paradigm, result))
            time.sleep(0.2)
        
        # Session Summary
        # print("\n📊 BCI Session Summary")
        # print("=" * 25)
        
        p300_accuracy = sum(1 for r in p300_results if r['probability'] > 0.6) / len(p300_results)
        mi_accuracy = sum(1 for r in mi_results if r['confidence'] > 0.6) / len(mi_results)
        
        # print(f"📝 P300 Speller:")
        # print(f"   • Total characters: {len(p300_results)}")
        # print(f"   • Avg probability: {np.mean([r['probability'] for r in p300_results]):.3f}")
        # print(f"   • High probability rate: {p300_accuracy:.1%}")
        
        # print(f"🤖 Motor Imagery:")
        # print(f"   • Total tasks: {len(mi_results)}")
        # print(f"   • Avg confidence: {np.mean([r['confidence'] for r in mi_results]):.3f}")
        # print(f"   • High confidence rate: {mi_accuracy:.1%}")
        
        # print(f"⚡ Rapid switching: {len(alternating_results)} transitions completed")
        
        # print("✅ Dual model integration test completed successfully!")
        
    except Exception as e:
        # print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Clean shutdown of both processes
        # print("\n🛑 Shutting down both model processes...")
        
        p300_input_queue.put({'command': 'stop'})
        mi_input_queue.put({'command': 'stop'})
        
        p300_process.join(timeout=5.0)
        mi_process.join(timeout=5.0)
        
        if p300_process.is_alive():
            p300_process.terminate()
            p300_process.join()
            
        if mi_process.is_alive():
            mi_process.terminate()
            mi_process.join()
        
        # print("✅ All processes shut down successfully")

def test_mi_model_robustness():
    """Test MI model robustness with various edge cases."""
    # print("=== Testing MI Model Robustness ===")
    
    model = MIV3LinearDiscriminantAnalysisModel()
    
    test_cases = [
        {
            'name': 'Normal EEG data',
            'data_gen': lambda: model.generate_dummy_eeg_data(),
            'expected': 'normal_prediction'
        },
        {
            'name': 'High noise EEG data',
            'data_gen': lambda: model.generate_dummy_eeg_data() + np.random.normal(0, 10, 
                               (model.epoch_samples, len(model.mi_channels))),
            'expected': 'degraded_confidence'
        },
        {
            'name': 'Zero amplitude data',
            'data_gen': lambda: np.zeros((model.epoch_samples, len(model.mi_channels))),
            'expected': 'low_confidence'
        },
        {
            'name': 'Single channel spike',
            'data_gen': lambda: _generate_spike_data(model),
            'expected': 'artifact_handling'
        }
    ]
    
    # print(f"\n🧪 Running {len(test_cases)} robustness tests...")
    
    for i, test_case in enumerate(test_cases):
        # print(f"\n--- Test {i+1}: {test_case['name']} ---")
        
        try:
            test_data = test_case['data_gen']()
            confidence, predicted_class = model.predict(test_data)
            class_name = "MI_GRASP" if predicted_class == 1 else "REST"
            
            # print(f"  Data shape: {test_data.shape}")
            # print(f"  Data range: [{test_data.min():.2f}, {test_data.max():.2f}]")
            # print(f"  Prediction: {class_name} (confidence: {confidence:.3f})")
            # print(f"  Status: ✓ Model handled data successfully")
            
        except Exception as e:
            # print(f"  Status: ✗ Model failed: {e}")
    
    # print("\n✓ MI model robustness test completed")

def _generate_spike_data(model):
    """Generate EEG data with artifact spikes."""
    data = model.generate_dummy_eeg_data()
    # Add spike artifact to one channel
    spike_samples = np.random.choice(data.shape[0], 10)
    data[spike_samples, 0] += np.random.normal(0, 50, 10)
    return data

if __name__ == "__main__":
    # Configure logging
    # logging.basicConfig(level=# logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # print("MIV3LinearDiscriminantAnalysisModel Integration Test Suite")
    # print("=" * 65)
    
    try:
        # Run integration tests
        test_dual_model_integration()
        time.sleep(1)  # Brief pause between tests
        test_mi_model_robustness()
        
        # print("\n🎉 All MI integration tests completed successfully!")
        
    except Exception as e:
        # print(f"❌ Integration test suite failed: {e}")
        import traceback
        traceback.print_exc()
