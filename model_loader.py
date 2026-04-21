#!/usr/bin/env python3
"""
Model Loader Module
===================
Handles loading and validation of trained machine learning models.
Supports both joblib and pickle formats.
"""

import os
import sys
import joblib
import pickle


class ModelLoader:
    """
    Responsible for loading trained ML models from disk.
    Handles path resolution and format detection.
    """

    def __init__(self):
        """Initialize the model loader with default paths."""
        # Default path where models are stored
        self.default_model_path = os.path.join(
            os.path.dirname(__file__),
            '..', 'models', 'trained_models', 'model.pkl'
        )
        # Fallback to local models directory
        self.fallback_path = os.path.join(
            os.path.dirname(__file__),
            'models', 'model.pkl'
        )

    def find_model_file(self):
        """
        Locate the model file using multiple strategies.

        Returns:
            str: Path to the model file, or None if not found
        """
        # Check default path first
        if os.path.exists(self.default_model_path):
            return self.default_model_path

        # Check fallback path
        if os.path.exists(self.fallback_path):
            return self.fallback_path

        # Search for any .pkl file in current directory
        current_dir = os.path.dirname(__file__)
        for file in os.listdir(current_dir):
            if file.endswith('.pkl') or file.endswith('.joblib'):
                return os.path.join(current_dir, file)

        return None

    def load_model(self, model_path=None):
        """
        Load a trained model from disk.

        Args:
            model_path: Optional path to model file.
                       If not provided, searches for model automatically.

        Returns:
            object: Loaded sklearn model, or None if loading fails
        """
        # Determine which path to use
        if model_path is None:
            model_path = self.find_model_file()

        if model_path is None:
            print("[!] No trained model found!")
            print("[i] Generating sample model for demonstration...")
            return self._create_sample_model()

        print(f"[i] Loading model from: {model_path}")

        try:
            # Try joblib first (recommended for sklearn models)
            if model_path.endswith('.joblib') or model_path.endswith('.pkl'):
                model = joblib.load(model_path)
                print("[+] Model loaded successfully (joblib format)")
                return model

        except Exception as e:
            print(f"[!] Joblib load failed: {e}")

        try:
            # Fallback to pickle
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
                print("[+] Model loaded successfully (pickle format)")
                return model

        except Exception as e:
            print(f"[!] Pickle load failed: {e}")
            print("[i] Falling back to sample model...")
            return self._create_sample_model()

    def _create_sample_model(self):
        """
        Create a sample RandomForest model for demonstration.

        This is used when no trained model is available,
        allowing the demo to still run with example data.

        Returns:
            RandomForestClassifier: A pre-configured sklearn model
        """
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np

        print("[+] Creating sample RandomForest model...")

        # Create a simple model with known parameters
        model = RandomForestClassifier(
            n_estimators=100,      # Number of trees
            max_depth=10,           # Maximum tree depth
            random_state=42,      # For reproducibility
            n_jobs=2
        )

        # Train with dummy data so it can make predictions
        # These features match our sample data format
        X_dummy = np.array([
            [100, 5.0, 50, 0, 10, 1000],
            [500, 30.0, 100, 1, 50, 25000],
            [50, 300.0, 1000, 0, 5, 250],
            [1000, 1.0, 10, 1, 100, 100000],
            [200, 10.0, 100, 0, 20, 4000],
            [600, 60.0, 200, 1, 60, 36000],
            [30, 600.0, 2000, 0, 3, 90],
            [1500, 0.5, 5, 1, 200, 300000],
        ])

        # Labels: 0=Interactive, 1=Streaming, 2=Background, 3=Malicious
        y_dummy = np.array([0, 1, 2, 3, 0, 1, 2, 3])

        model.fit(X_dummy, y_dummy)

        # Store feature names for later reference
        model.feature_names_ = [
            'packet_size',
            'duration',
            'inter_arrival_time',
            'protocol',
            'packet_count',
            'byte_count'
        ]

        print("[+] Sample model trained and ready!")
        return model

    def get_model_info(self, model):
        """
        Extract metadata from a loaded model.

        Args:
            model: Loaded sklearn model

        Returns:
            dict: Model metadata and configuration
        """
        info = {
            'type': type(model).__name__,
            'module': type(model).__module__,
        }

        # Extract parameters based on model type
        if hasattr(model, 'get_params'):
            params = model.get_params()
            info['parameters'] = params

        # Extract feature importances if available
        if hasattr(model, 'feature_importances_'):
            info['feature_importances'] = model.feature_importances_

        # Extract number of features
        if hasattr(model, 'n_features_in_'):
            info['n_features'] = model.n_features_in_

        # Extract number of classes
        if hasattr(model, 'n_classes_'):
            info['n_classes'] = model.n_classes_
            if hasattr(model, 'classes_'):
                info['classes'] = model.classes_

        return info
