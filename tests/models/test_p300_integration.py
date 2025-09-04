#!/usr/bin/env python3
"""
Example script showing how to use P300V1RandomForestModel with multiprocessing.

This demonstrates how to integrate the P300 model into your main application
with proper multiprocessing communication.
"""

import sys
import time
from multiprocessing import Process, Queue
import logging

# Add app directory to path
sys.path.append('/Users/koichi/Projects/aura')

from app.models import P300V1RandomForestModel

def simulate_bci_stimulus_presentation():
    """
    Simulate a BCI application presenting stimuli and getting P300 predictions.
    This is what would integrate with your main.py application.
    """
    # print("🧠 Starting P300 BCI Simulation")
    # print("=" * 50)
    
    # Create communication queues
    input_queue = Queue()
    output_queue = Queue()
    
    # Create and start the P300 model process
    # print("Starting P300 model process...")
    p300_process = Process(target=P300V1RandomForestModel().start, args=(input_queue, output_queue))
    p300_process.start()
    
    try:
        # Wait for model to initialize and get initial status
        # print("Waiting for model initialization...")
        initial_status = output_queue.get(timeout=10.0)
        # print(f"Model initialized: {initial_status}")
        
        # Check model status
        # print("Checking model status...")
        input_queue.put({'command': 'status'})
        status = output_queue.get(timeout=5.0)
        # print(f"Model status: {status}")
        
        # Simulate stimulus presentation sequence
        stimuli = ['Rectangle_1', 'Rectangle_2', 'Rectangle_3', 'Rectangle_4']
        
        # print(f"\n🎯 Simulating {len(stimuli)} stimulus presentations...")
        # print("(In real application, this would be synchronized with your Tkinter rectangles)")
        
        predictions = []
        
        for i, stimulus in enumerate(stimuli):
            # print(f"\n--- Stimulus {i+1}: {stimulus} ---")
            
            # In real application, this would be when your rectangle blinks
            # print(f"✨ Presenting {stimulus}...")
            
            # Send prediction request to P300 model
            prediction_request = {
                'command': 'predict',
                'stimulus_id': i + 1,
                'stimulus_name': stimulus,
                'timestamp': time.time(),
                'eeg_data': None  # Model will generate dummy EEG data
            }
            
            input_queue.put(prediction_request)
            
            # Get prediction result
            result = output_queue.get(timeout=5.0)
            
            # Process the prediction
            probability = result['probability']
            is_p300 = result['prediction'] == 1.0
            
            # print(f"📊 P300 probability: {probability:.3f}")
            # print(f"🎯 Detected P300: {'YES' if is_p300 else 'NO'}")
            
            predictions.append({
                'stimulus': stimulus,
                'probability': probability,
                'detected': is_p300,
                'result': result
            })
            
            # Simulate delay between stimuli (like your rec_stim_interval)
            time.sleep(0.5)
        
        # Analyze results
        # print(f"\n📈 Results Summary:")
        # print("=" * 30)
        
        detected_stimuli = [p for p in predictions if p['detected']]
        
        if detected_stimuli:
            # Find the stimulus with highest P300 probability
            best_stimulus = max(predictions, key=lambda x: x['probability'])
            # print(f"🏆 Selected stimulus: {best_stimulus['stimulus']}")
            # print(f"   Confidence: {best_stimulus['probability']:.3f}")
            # print(f"   Total detections: {len(detected_stimuli)}/{len(predictions)}")
        else:
            # print("❌ No P300 detected in any stimulus")
        
        # print(f"\n📋 All predictions:")
        for p in predictions:
            status = "✓" if p['detected'] else "✗"
            # print(f"  {status} {p['stimulus']}: {p['probability']:.3f}")
        
    except Exception as e:
        # print(f"❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean shutdown
        # print(f"\n🛑 Shutting down P300 model process...")
        input_queue.put({'command': 'stop'})
        p300_process.join(timeout=5.0)
        
        if p300_process.is_alive():
            # print("Force terminating process...")
            p300_process.terminate()
            p300_process.join()
        
        # print("✅ P300 BCI simulation completed")

if __name__ == "__main__":
    # Configure logging
    # logging.basicConfig(level=# logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # print("P300V1RandomForestModel Integration Example")
    # print("=" * 60)
    
    # Run the BCI simulation
    simulate_bci_stimulus_presentation()
    
    # print(f"\n🚀 Integration example completed!")
    # print("💡 You can now integrate this model into your main.py using multiprocessing.")
