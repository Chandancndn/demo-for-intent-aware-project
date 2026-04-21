#!/usr/bin/env python3
"""
Predictor Module
================
Handles prediction logic and result interpretation.
Converts raw model outputs into human-readable classifications.
"""

import numpy as np


class Predictor:
    """
    Manages prediction operations and result formatting.
    Provides explanations for why specific classifications were made.
    """

    # Class label mapping
    CLASS_LABELS = {
        0: 'Interactive',
        1: 'Streaming',
        2: 'Background',
        3: 'Malicious'
    }

    # Priority mapping for each class
    PRIORITY_MAP = {
        'Interactive': 'High',
        'Streaming': 'Medium',
        'Background': 'Low',
        'Malicious': 'Blocked'
    }

    def __init__(self, model):
        """
        Initialize predictor with a trained model.

        Args:
            model: Trained sklearn classifier
        """
        self.model = model
        self.feature_names = self._get_feature_names()

    def _get_feature_names(self):
        """
        Extract feature names from the model if available.

        Returns:
            list: Feature names for display
        """
        if hasattr(self.model, 'feature_names_'):
            return self.model.feature_names_

        # Default feature names matching our expected input
        return [
            'packet_size',
            'duration',
            'inter_arrival_time',
            'protocol',
            'packet_count',
            'byte_count'
        ]

    def predict(self, data):
        """
        Run prediction on input data.

        Args:
            data: pandas DataFrame or numpy array of features

        Returns:
            list: List of prediction result dictionaries
        """
        results = []

        # Get predictions
        predictions = self.model.predict(data)

        # Get probabilities if model supports it
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(data)
        else:
            # Fallback for models without probability
            probabilities = None

        # Process each record
        for idx in range(len(data)):
            pred_class = int(predictions[idx])
            class_name = self.CLASS_LABELS.get(pred_class, f"Class_{pred_class}")

            result = {
                'predicted_class': class_name,
                'class_code': pred_class,
                'priority': self.PRIORITY_MAP.get(class_name, 'Unknown'),
                'features': data.iloc[idx].to_dict() if hasattr(data, 'iloc') else data[idx],
            }

            # Add probabilities if available
            if probabilities is not None:
                prob = probabilities[idx]
                result['confidence'] = float(prob[pred_class]) * 100
                result['all_probabilities'] = {
                    self.CLASS_LABELS.get(i, f"Class_{i}"): float(p) * 100
                    for i, p in enumerate(prob)
                }
            else:
                result['confidence'] = 100.0

            # Generate explanation
            result['explanation'] = self._generate_explanation(
                result['features'],
                class_name
            )

            results.append(result)

        return results

    def _generate_explanation(self, features, predicted_class):
        """
        Generate human-readable explanation for the prediction.

        Args:
            features: Dictionary of feature values
            predicted_class: Predicted class name

        Returns:
            str: Explanation text
        """
        explanations = []

        # Extract key features
        packet_size = features.get('packet_size', 0)
        duration = features.get('duration', 0)
        iat = features.get('inter_arrival_time', 0)
        packet_count = features.get('packet_count', 0)

        # Calculate derived metrics
        packet_rate = packet_count / max(duration, 0.001)

        # Generate class-specific explanations
        if predicted_class == 'Interactive':
            if iat < 100:
                explanations.append("Low latency (<100ms)")
            if packet_rate < 20:
                explanations.append("Moderate packet rate")
            explanations.append("Pattern matches interactive applications")

        elif predicted_class == 'Streaming':
            if duration > 10:
                explanations.append("Long-duration flow")
            if packet_size > 300:
                explanations.append("Large packet sizes")
            if iat > 50:
                explanations.append("Regular packet intervals")
            explanations.append("Pattern matches video/audio streaming")

        elif predicted_class == 'Background':
            if iat > 500:
                explanations.append("Sparse communication")
            if packet_rate < 5:
                explanations.append("Low packet rate")
            if duration > 100:
                explanations.append("Very long duration")
            explanations.append("Pattern matches background updates")

        elif predicted_class == 'Malicious':
            if packet_rate > 100:
                explanations.append("High packet rate")
            if iat < 10:
                explanations.append("Aggressive timing")
            if packet_size > 800:
                explanations.append("Large payload")
            explanations.append("Pattern matches potential attack")

        return " | ".join(explanations) if explanations else "Based on overall feature patterns"

    def get_feature_importance_ranking(self):
        """
        Get feature importance from the model.

        Returns:
            list: Tuples of (feature_name, importance_score)
        """
        if not hasattr(self.model, 'feature_importances_'):
            return []

        importances = self.model.feature_importances_
        return list(zip(self.feature_names, importances))
