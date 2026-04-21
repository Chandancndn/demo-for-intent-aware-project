#!/usr/bin/env python3
"""
Sample Model Generator
======================
Creates a sample RandomForest model for demonstration.
Run this if you want to generate a new sample model.
"""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

print("Creating sample RandomForest model...")

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=2
)

# Training data
# Features: [packet_size, duration, inter_arrival_time, protocol, packet_count, byte_count]
X_train = np.array([
    # Interactive (class 0): Small packets, low latency
    [100, 5.0, 45, 0, 12, 1200],
    [150, 8.0, 55, 0, 18, 2700],
    [80, 3.0, 35, 1, 8, 640],
    [200, 12.0, 60, 0, 25, 5000],
    [120, 6.0, 40, 1, 15, 1800],

    # Streaming (class 1): Large packets, regular intervals
    [500, 30.0, 80, 1, 45, 22500],
    [640, 45.0, 95, 1, 52, 33280],
    [768, 60.0, 110, 1, 68, 52224],
    [512, 35.0, 85, 0, 40, 20480],
    [896, 50.0, 100, 1, 58, 51968],

    # Background (class 2): Small packets, sparse
    [64, 300.0, 1200, 0, 8, 512],
    [48, 450.0, 1500, 0, 6, 288],
    [32, 600.0, 2000, 0, 4, 128],
    [80, 350.0, 1100, 1, 10, 800],
    [56, 500.0, 1800, 0, 5, 280],

    # Malicious (class 3): Large packets, aggressive
    [1024, 1.8, 15, 1, 89, 91136],
    [1536, 0.9, 8, 1, 156, 239616],
    [2048, 0.5, 5, 1, 200, 409600],
    [1280, 1.2, 12, 0, 120, 153600],
    [1792, 0.7, 7, 1, 180, 322560],
])

# Labels
y_train = np.array([
    0, 0, 0, 0, 0,  # Interactive
    1, 1, 1, 1, 1,  # Streaming
    2, 2, 2, 2, 2,  # Background
    3, 3, 3, 3, 3,  # Malicious
])

# Train the model
model.fit(X_train, y_train)

# Store feature names for reference
model.feature_names_ = [
    'packet_size',
    'duration',
    'inter_arrival_time',
    'protocol',
    'packet_count',
    'byte_count'
]

# Save the model
model_path = 'sample_model.pkl'
joblib.dump(model, model_path)

print(f"[+] Sample model saved to: {model_path}")
print(f"[+] Model type: {type(model).__name__}")
print(f"[+] Classes: {model.classes_}")
print(f"[+] Feature importances: {model.feature_importances_}")

# Test prediction
test_input = np.array([[150, 5.0, 45, 0, 12, 1800]])
prediction = model.predict(test_input)
proba = model.predict_proba(test_input)

print(f"\n[+] Test prediction: {prediction[0]}")
print(f"[+] Probabilities: {proba[0]}")
print("\nDone! You can now use this model with demo.py")
