# Intent-Aware Network Stack - Demo Tool

A terminal-based CLI application for demonstrating network traffic classification using machine learning models.

## Overview

This tool helps explain how the **Intent-Aware Network Stack** uses ML to classify network traffic into 4 categories:

| Class | Priority | Description |
|-------|----------|-------------|
| Interactive | High | Video conferencing, VoIP, gaming (low latency) |
| Streaming | Medium | Video/audio streaming (steady throughput) |
| Background | Low | Software updates, cloud sync (best effort) |
| Malicious | Blocked | Potential attacks, scanning, unusual patterns |

## Project Structure

```
demo/
├── demo.py              # Main CLI application with menu system
├── model_loader.py      # Handles loading trained ML models
├── predictor.py         # Prediction logic and result interpretation
├── utils.py             # Visualization and logging utilities
├── sample_data.csv      # Sample network flow data
└── README.md            # This file
```

## How to Run

### Prerequisites

Install required packages:
```bash
pip install scikit-learn pandas numpy joblib
```

### Running the Demo

**Interactive Mode (Menu-based):**
```bash
python demo.py
```

**Demo Mode (Auto-presentation):**
```bash
python demo.py --demo
# or
python demo.py -d
```

## Menu Options

### 1. Load Sample Dataset
Loads network flow data from `sample_data.csv`. This data represents real network traffic features extracted from packet captures.

### 2. Enter Custom Input Manually
Allows you to input custom feature values:
- **packet_size**: Average packet size in bytes
- **duration**: Flow duration in seconds
- **inter_arrival_time**: Average time between packets (ms)
- **protocol**: Network protocol (0=TCP, 1=UDP, 2=ICMP)
- **packet_count**: Total packets in flow
- **byte_count**: Total bytes transferred

### 3. Run Prediction
Executes the ML model on loaded data and shows:
- Predicted class
- Confidence score
- Priority level
- Feature importance
- Explanation of prediction

### 4. Show Model Details
Displays:
- Model architecture
- Hyperparameters
- Feature information
- Algorithm explanation

### 5. Run Demo Mode
Automated presentation mode that walks through all features step-by-step. Perfect for showing your project guide!

### 6. Exit
Closes the application.

## How It Works

### ML Pipeline

```
Network Packets
      ↓
Feature Extraction (packet_size, duration, IAT, etc.)
      ↓
ML Model (Random Forest / Gradient Boosting)
      ↓
Classification (Interactive/Streaming/Background/Malicious)
      ↓
Priority Assignment + Action
```

### Key Features

1. **Feature Extraction**
   - Packet size distribution
   - Inter-arrival times
   - Flow duration
   - Protocol information

2. **Classification**
   - Uses ensemble methods (Random Forest/Gradient Boosting)
   - Provides confidence scores
   - Supports explainability

3. **Intent-Aware Prioritization**
   - Maps classes to QoS priorities
   - Enables differentiated handling
   - Supports security blocking

## Sample Data Format

The `sample_data.csv` contains these features:

| Feature | Description | Unit |
|---------|-------------|------|
| packet_size | Average packet size | bytes |
| duration | Flow duration | seconds |
| inter_arrival_time | Time between packets | milliseconds |
| protocol | Transport protocol | 0=TCP, 1=UDP, 2=ICMP |
| packet_count | Total packets | count |
| byte_count | Total bytes | bytes |

## Model Integration

The tool looks for trained models in:
1. `/models/trained_models/model.pkl` (project structure)
2. `models/model.pkl` (local fallback)
3. Any `.pkl` or `.joblib` file in the demo directory

If no model is found, it automatically creates a sample Random Forest model for demonstration purposes.

## Output Examples

### Prediction Result
```
============================================================
  PREDICTION RESULT - Record 1/4
============================================================
  Predicted Class: INTERACTIVE
  Priority Level: High
  Confidence Score: 92.45%

  Class Probabilities:
  --------------------------------------------------
  Interactive          |████████████████████████░░░| 92.5%
  Streaming            |████░░░░░░░░░░░░░░░░░░░░░░░░|  5.2%
  Background           |█░░░░░░░░░░░░░░░░░░░░░░░░░░|  1.8%
  Malicious            |░░░░░░░░░░░░░░░░░░░░░░░░░░░|  0.5%

  >>> Model Insight:
  Low latency (<100ms) | Moderate packet rate | Pattern matches interactive applications

  Input Features:
    • packet_size           : 150.0
    • duration              : 5.2
    • inter_arrival_time    : 45.0
    • protocol              : 0
    • packet_count          : 12
    • byte_count            : 1800
============================================================
```

### Feature Importance
```
============================================================
  FEATURE IMPORTANCE (How model makes decisions)
============================================================
  inter_arrival_time   |███████████████████████████░| 28.5%
  packet_size          |████████████████████░░░░░░░| 22.3%
  duration             |█████████████░░░░░░░░░░░░░░| 15.8%
  packet_count         |██████████░░░░░░░░░░░░░░░░░| 12.1%
  byte_count           |██████░░░░░░░░░░░░░░░░░░░░░|  8.4%
  protocol             |████░░░░░░░░░░░░░░░░░░░░░░░|  5.2%

  [i] Higher bars = More important for classification
============================================================
```

## For Your Viva

### Key Points to Explain

1. **Why ML for Network Traffic?**
   - Traditional port-based classification fails (dynamic ports, encryption)
   - ML can learn patterns from flow features
   - Enables real-time classification

2. **Why Random Forest/Gradient Boosting?**
   - Handle non-linear relationships well
   - Robust to overfitting
   - Provide feature importance
   - Fast prediction for real-time use

3. **What is Intent-Aware?**
   - Classification maps to user intent
   - Different QoS requirements per class
   - Enables intelligent network management

4. **Feature Selection Reasoning**
   - packet_size: Distinguishes bulk vs interactive
   - inter_arrival_time: Critical for latency-sensitive apps
   - duration: Differentiates streaming vs burst traffic

## Extending the Demo

### Adding Your Own Model

1. Train your model using scikit-learn
2. Save it using joblib:
   ```python
   import joblib
   joblib.dump(model, 'model.pkl')
   ```
3. Place the model file in the demo directory

### Adding More Features

1. Update `sample_data.csv` with new columns
2. Update the feature names in `model_loader.py`
3. Re-train your model with new features

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No trained model found" | The demo will auto-create a sample model |
| Import errors | Run `pip install scikit-learn pandas numpy joblib` |
| Colors not showing | Terminal may not support ANSI colors (normal) |
| Prediction fails | Check that input data has all required features |

## Technologies Used

- **Python 3.x**
- **scikit-learn** - ML models (Random Forest, Gradient Boosting)
- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **joblib** - Model serialization

## License

Academic project for educational purposes.

---

**Author:** K Chandan Jayasimha
**Course:** Intent-Aware Network Stack  
**Date:** April 2026
