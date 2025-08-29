# AURA Model Test Suite

This directory contains comprehensive tests for both **P300V1RandomForestModel** and **MIV3LinearDiscriminantAnalysisModel** classes that run brain-computer interface models in separate processes using multiprocessing.

## Test Files

### P300 Model Tests
#### `test_p300_model.py` - Unit Tests
- **Basic functionality testing**: Model initialization, dummy data generation, feature extraction
- **Prediction testing**: Single predictions with dummy and realistic EEG data  
- **Multiprocessing testing**: Queue communication, process lifecycle management

#### `test_p300_integration.py` - Integration Tests  
- **End-to-end workflow**: Complete BCI stimulus presentation simulation
- **Queue communication**: Producer-consumer pattern with multiprocessing
- **Real-world scenarios**: Multiple stimulus presentations with prediction analysis

### MI Model Tests
#### `test_mi_model.py` - Unit Tests
- **Basic functionality testing**: Model initialization, dummy MI data generation, feature extraction
- **Motor imagery testing**: REST vs MI_GRASP (right-hand) classification
- **Multiprocessing testing**: Queue communication, process lifecycle management

#### `test_mi_integration.py` - Integration Tests
- **Dual model operation**: Both P300 and MI models running simultaneously
- **Paradigm switching**: Rapid transitions between P300 and MI tasks
- **Robustness testing**: Edge cases, noise handling, artifact management

## Running Tests

From the project root directory:

```bash
# Run all tests
uv run python tests/run_tests.py

# Run individual test files
uv run python tests/models/test_p300_model.py
uv run python tests/models/test_mi_model.py
uv run python tests/models/test_p300_integration.py
uv run python tests/models/test_mi_integration.py
```

## What's Being Tested

✅ **Model Loading**: Graceful fallback when model files don't exist  
✅ **Dummy Data Generation**: Realistic EEG-like signals with P300 components  
✅ **Feature Extraction**: P300-specific features (peak amplitude, latency, etc.)  
✅ **Multiprocessing**: Safe inter-process communication via queues  
✅ **Error Handling**: Robust error handling and graceful shutdown  
✅ **Prediction Pipeline**: Complete workflow from EEG data to P300 detection  

## Running Tests

### Quick Test Execution

```bash
# Run all P300 model tests
cd /Users/koichi/Projects/aura
uv run python run_tests.py

# Run individual test files
uv run python tests/models/test_p300_model.py
uv run python tests/models/test_p300_integration.py
```

### Test Output Example

```
P300V1RandomForestModel Test Suite
==================================================
=== Testing Basic P300V1RandomForestModel Functionality ===
Generated dummy EEG data shape: (100, 7)
Prediction: probability=0.494, class=0.0
Extracted features shape: (35,)
✓ Basic functionality test passed

=== Testing P300V1RandomForestModel Multiprocessing ===
Model status: {'is_running': True, 'model_loaded': True, ...}
Prediction 1: probability=0.860, class=1.0, stimulus_id=1
✓ Multiprocessing test passed

🎉 All tests passed!
```

## Test Coverage

### Unit Tests (`test_p300_model.py`)

| Test Case | What It Validates |
|-----------|------------------|
| **Basic Functionality** | Model initialization, dummy data generation, feature extraction |
| **Realistic EEG Data** | P300 detection with simulated brain signals |
| **Multiprocessing** | Queue communication, process lifecycle, error handling |

### Integration Tests (`test_p300_integration.py`)

| Test Scenario | Description |
|---------------|-------------|
| **BCI Stimulus Simulation** | Complete workflow from stimulus presentation to P300 detection |
| **Multiple Predictions** | Sequential stimulus presentations with result analysis |
| **Process Communication** | Producer-consumer pattern validation |

## Test Dependencies

Required packages for running tests:

- `numpy` - Numerical computing for EEG simulation
- `scipy` - Signal processing for realistic data generation  
- `scikit-learn` - Machine learning model compatibility
- `joblib` - Model loading/serialization testing

Install with:
```bash
uv add numpy scipy scikit-learn joblib
```

## Tested API Interface

### Input Queue Commands (Tested)

- `{'command': 'predict', 'eeg_data': array, 'stimulus_id': int}` - P300 prediction requests
- `{'command': 'status'}` - Model status queries
- `{'command': 'stop'}` - Process shutdown commands

### Output Queue Results (Validated)

- **Prediction**: `{'type': 'prediction', 'probability': float, 'prediction': float, 'stimulus_id': int}`
- **Status**: `{'type': 'status', 'is_running': bool, 'model_loaded': bool, 'prediction_counter': int}`
- **Error**: `{'type': 'error', 'error': str, 'timestamp': float}`

## Test Behavior & Validation

### Dummy Data Testing
- **Automatic fallback**: Tests validate graceful handling when trained model files don't exist
- **Realistic patterns**: Dummy predictions simulate actual P300 patterns (higher probability every 3rd stimulus)
- **EEG simulation**: Generated data includes alpha/beta waves, noise, and P300 components

### Multiprocessing Validation  
- **Process isolation**: Tests verify the model runs in separate process without blocking
- **Queue safety**: Validates thread-safe communication via multiprocessing.Queue
- **Error propagation**: Tests error handling and graceful shutdown scenarios

### Performance Testing
- **Latency**: Validates prediction response times are suitable for real-time BCI
- **Memory**: Tests for memory leaks in long-running processes
- **Throughput**: Validates handling of multiple rapid prediction requests

## Extending Tests

To add new test cases:

1. **Unit tests**: Add functions to `test_p300_model.py`
2. **Integration tests**: Add scenarios to `test_p300_integration.py`  
3. **New test files**: Follow naming pattern `test_*.py`

Example test function:
```python
def test_new_feature():
    """Test description."""
    model = P300V1RandomForestModel()
    # Test implementation
    assert expected_result == actual_result
```
