#!/usr/bin/env python3
"""
Test script for demo application.
Runs demo components without interactive input.
"""

import sys
import os

# Add demo directory to path
sys.path.insert(0, os.path.dirname(__file__))

from model_loader import ModelLoader
from predictor import Predictor
from utils import Visualizer, Logger
import pandas as pd

print("=" * 60)
print("DEMO APPLICATION TEST")
print("=" * 60)

# Initialize components
print("\n[1] Initializing components...")
loader = ModelLoader()
visualizer = Visualizer()
logger = Logger()

# Load model
print("\n[2] Loading model...")
model = loader.load_model()
if model:
    logger.success("Model loaded successfully!")
else:
    logger.error("Failed to load model")
    sys.exit(1)

# Show model details
print("\n[3] Showing model details...")
visualizer.show_model_details(model)

# Load sample data
print("\n[4] Loading sample data...")
sample_path = os.path.join(os.path.dirname(__file__), 'sample_data.csv')
if os.path.exists(sample_path):
    data = pd.read_csv(sample_path)
    logger.success(f"Loaded {len(data)} records")
    print("\nPreview:")
    print(data.head())
else:
    logger.error("Sample data not found")
    sys.exit(1)

# Initialize predictor and run prediction
print("\n[5] Running predictions...")
predictor = Predictor(model)
results = predictor.predict(data)

# Show first 2 results
print("\n[6] Showing prediction results (first 2 records):")
for i, result in enumerate(results[:2]):
    visualizer.show_prediction_result(result, record_num=i+1, total=len(results))

# Show feature importance
print("\n[7] Showing feature importance...")
visualizer.show_feature_importance(model)

print("\n" + "=" * 60)
print("TEST COMPLETE - All components working correctly!")
print("=" * 60)
print("\nTo run the interactive demo:")
print("  cd demo")
print("  python3 demo.py")
print("\nTo run in demo mode:")
print("  python3 demo.py --demo")
