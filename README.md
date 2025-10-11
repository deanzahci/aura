# Aura - Agentic Unified Robotics Architecture

A Brain-Computer Interface (BCI) system that enables direct brain-controlled robotic manipulation through EEG signal processing. Aura combines Motor Imagery (MI) and P300 event-related potential detection to provide intuitive control of a robotic arm with computer vision feedback.

## Overview

Aura represents the "brain" of robotic operation - translating human neural signals into precise robotic actions. The system uses an OpenBCI EEG headset to capture brain activity, processes two distinct types of neural signals (Motor Imagery for grasp/release commands and P300 for object selection), and controls a 3-axis robotic arm with ArUco marker-based computer vision for spatial localization.

### Key Features
- **Real-time EEG Processing**: 125Hz sampling from OpenBCI Cyton headset
- **Dual BCI Paradigms**:
  - Motor Imagery (MI) for grasp/release commands
  - P300 speller for object selection
- **Multiprocessing Architecture**: Separate processes for GUI, EEG acquisition, and ML inference
- **Computer Vision Integration**: ArUco marker tracking with planar homography
- **Robotic Control**: 3-axis arm with inverse kinematics

## Hardware Requirements

### EEG Headset
- **OpenBCI Cyton Board** (8 channels, expandable to 16 with Daisy module)
- **EEG Electrodes** configured for:
  - Motor Imagery: C3, C4, Cz (motor cortex)
  - P300: Fz, Cz, Pz, P3, P4, P7, P8, Oz (visual processing)
- **Sampling Rate**: 125Hz

### Robotic Arm
- 3-axis servo-controlled arm
- Arduino Uno controller
- Serial communication (configurable port, default 9600 baud)

### Computer Vision
- USB camera (640x480 or higher)
- ArUco markers (IDs 0-5 for workspace + object tagging)
- Well-lit environment for marker detection

## How It Works

### 1. BCI Headset & Signal Acquisition

The system uses **`app/eeg/acquire_eeg.py`** to interface with the OpenBCI Cyton headset via the `pyOpenBCI` library. The acquisition runs in a separate process to ensure real-time performance:

- **Auto-detection**: Automatically finds OpenBCI device on available serial ports
- **Channel Configuration**: Reads 7-8 channels at 125Hz
- **Epoch Generation**: Creates 2.5-second overlapping windows (50% overlap) for signal processing
- **Queue-based Communication**: Sends raw EEG data to ML processing pipelines

**Key File**: `app/eeg/acquire_eeg.py:1`

### 2. Motor Imagery (MI) Pipeline

Motor Imagery detects when the user imagines moving their hand (grasp vs. release):

#### Signal Processing (FBCSP)
**Filter Bank Common Spatial Patterns (FBCSP)** extracts frequency-specific spatial features:

1. **Bandpass Filtering**: 8-30Hz range split into multiple sub-bands
2. **Common Spatial Patterns (CSP)**: Maximizes variance difference between grasp/release
3. **Feature Selection**: SelectKBest chooses most discriminative features
4. **Classification**: Linear Discriminant Analysis (LDA)

**Performance**: F1-score ≈ 0.61 (noted as "poor" in codebase, threshold = 0.1)

**Key Files**:
- Model: `models/mi_v3/README.md`
- Runtime: `app/models_runtime/mi_runtime.py`
- Manager: `app/ml_manager.py:151` (MIManager class)

#### MI Detection Flow
```
Raw EEG (7 channels) → Bandpass 8-30Hz → FBCSP Feature Extraction
→ SelectKBest → LDA Classifier → Confidence Score (threshold 0.1)
→ Grasp/Release Command
```

### 3. P300 Event-Related Potential Pipeline

P300 detects the brain's response to visual stimuli for object selection:

#### Visual Stimulus
The GUI presents a grid of rectangles that flash in sequence at 0.05s intervals. When the user focuses on a target, their brain generates a P300 response (~300ms after the target flashes).

#### Signal Processing
1. **Epoch Extraction**: 0.6s windows aligned to stimulus onset
2. **Feature Engineering**:
   - Temporal features (mean, std, peak amplitude)
   - Frequency domain (FFT power in alpha/beta bands)
3. **Classification**: RandomForest classifier
4. **Confidence Thresholding**: 0.55-0.60 for reliable detection

**Performance**: 82.8% accuracy (LOSO cross-validation)

**Key Files**:
- Model: `models/p300_v1/README.md`
- Runtime: `app/models_runtime/p300_runtime.py`
- Manager: `app/ml_manager.py:1` (P300Manager class)

#### P300 Detection Flow
```
Raw EEG (8 channels) → Stimulus Timestamp → 0.6s Epoch Extraction
→ Feature Engineering → RandomForest → Confidence Score (threshold 0.55-0.60)
→ Selected Object
```

### 4. Application Architecture

The system uses Python multiprocessing for real-time performance:
![Architecture Diagram](assets/architecture_diagram.png)

Process communication and design notes:

- Multiprocessing: acquisition, MI, and P300 run in separate processes to preserve real-time performance and prevent the UI from blocking.
- Data transfer: processes exchange data via `multiprocessing.Queue` (raw EEG frames, epoch markers, and inference results). Queues decouple producers/consumers and simplify buffering.
- Command routing: a lightweight router aggregates ML outputs (confidence thresholds, voting, or debouncing) before sending commands to the GUI and robot control to avoid spurious actuations.
- Thread/process safety: all cross-process communication uses queues or process-safe primitives; GUI updates are performed on the main thread (callbacks scheduled from the router).

Key file: `app/main.py` (BCIMultiprocessingManager orchestrates processes and queues)

### 5. Robot Control & Computer Vision

#### ArUco Marker System
- **Workspace Calibration**: 4 corner markers define the working plane
- **Object Tracking**: Each graspable object has unique ArUco ID
- **Planar Homography**: Maps camera coordinates to robot workspace

#### Inverse Kinematics
- **IKPy Library**: Solves joint angles for target (x, y, z) position
- **3-Axis Control**: Base rotation, shoulder, elbow servos
- **Serial Commands**: Arduino receives angle commands via USB

#### Control Flow
```
P300 Selection → ArUco Marker Detection → Homography Transform
→ Inverse Kinematics → Servo Commands → Physical Movement
```

**Key Files**:
- Arm Control: `app/arm.py`
- Marker Tracking: `app/robot_arm/src/markerTracking/`
- Robot Control: `app/robot_arm/src/robotControl/`

## Performance Metrics

| Component | Metric | Value |
|-----------|--------|-------|
| P300 Detection | Accuracy (LOSO) | 82.8% |
| P300 Detection | Confidence Threshold | 0.55-0.60 |
| MI Classification | F1-Score | ~0.61 |
| MI Classification | Confidence Threshold | 0.1 |
| EEG Sampling | Rate | 125 Hz |
| Epoch Length | MI | 2.5s (50% overlap) |
| Epoch Length | P300 | 0.6s (post-stimulus) |

## Getting Started

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd aura

# Install dependencies (Python 3.11+)
uv pip install -e .
# or
pip install -e .
```

### Hardware Setup

1. **OpenBCI Headset**:
   - Place electrodes according to 10-20 system
   - MI channels: C3, C4, Cz, FC3, FC4, CP3, CP4
   - P300 channels: Fz, Cz, Pz, P3, P4, P7, P8, Oz
   - Connect via USB dongle

2. **Robotic Arm**:
   - Upload Arduino sketch from `app/robot_arm/Arduino Uno/`
   - Connect via USB serial
   - Configure port in `app/config.py`

3. **Camera**:
   - Position camera above workspace
   - Print ArUco markers (IDs 0-5)
   - Ensure good lighting for marker detection

### Configuration

Edit `app/config.py` to customize:
- Serial ports for OpenBCI and Arduino
- Confidence thresholds for MI/P300
- Camera resolution and settings
- Model paths

### Running the Application

```bash
# Start the BCI GUI
python app/main.py
```

### Operation Notes

- **Lighting**: Ensure plentiful light on markers; harsh shadows interfere with detection
- **Marker Visibility**: Object markers must face the camera (both QR codes visible)
- **P300 Focus**: Concentrate on target rectangle during flashing sequence
- **MI Calibration**: May require per-user retraining for better accuracy

## Project Structure

```
aura/
├── app/                      # Main application
│   ├── main.py              # GUI and multiprocessing manager
│   ├── ml_manager.py        # P300/MI manager classes
│   ├── eeg/                 # EEG acquisition
│   ├── models_runtime/      # Runtime inference code
│   └── robot_arm/           # Arduino, CV, robot control
├── models/                  # Training code and saved models
│   ├── mi_v3/              # Motor Imagery (FBCSP+LDA)
│   ├── p300_v1/            # P300 (RandomForest)
│   └── ssvep_v1/           # SSVEP (experimental)
├── data/                    # Training datasets
├── tests/                   # Integration tests
└── services/                # Optional FastAPI services
```

### Testing

```bash
# Run all tests
python run_tests.py

# Run specific test suites
pytest tests/test_p300_integration.py
pytest tests/test_mi_integration.py
```

### Model Training

See individual model READMEs:
- Motor Imagery: `models/mi_v3/README.md`
- P300: `models/p300_v1/README.md`

## Known Issues

- **MI Performance**: Current F1-score (~0.61) requires improvement
- **Shadow Interference**: ArUco detection fails with partial shadows; improve lighting or reposition markers
- **P300 Latency**: 0.05s stimulus intervals may be too fast for some users

## Contributors

**Koichi Nakayamada**
De Anza College, AS Math for Transfer
President, De Anza Human Computer Interaction  
Project lead, application and pipeline architecture, ML pipeline design & integration, MI model development, EEG acquisition, data collection, testing, documentation

**Alka Ukrani**
University of Waterloo, BASc Biomedical Engineering (Co-op)  
P300 model development, pipeline bug fixing

**Ayan Syed**
De Anza College, AS Computer Science for Transfer
Robotic arm & computer vision hardware/software, arm control integration, testing, fine-tuning

**Begench Gurbanov**
UC San Diego, BS Computer Science  
OpenBCI Cyton headset & Daisy module rental, initial project discussions

---

## License

This project is licensed under the [MIT License](LICENSE).