#!/usr/bin/env python3
"""
Utilities Module
================
Provides visualization, formatting, and logging utilities
for the demo application.
"""

import sys


class Visualizer:
    """
    Handles text-based visualization of data and results.
    Creates formatted terminal output with ASCII charts.
    """

    # Color codes for terminal output
    COLORS = {
        'reset': '\033[0m',
        'bold': '\033[1m',
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'magenta': '\033[95m',
        'cyan': '\033[96m',
    }

    # Class-specific colors
    CLASS_COLORS = {
        'Interactive': 'green',
        'Streaming': 'blue',
        'Background': 'yellow',
        'Malicious': 'red'
    }

    def __init__(self):
        """Initialize visualizer with color support detection."""
        self.use_colors = sys.stdout.isatty()

    def _color(self, text, color_name):
        """
        Apply color to text if terminal supports it.

        Args:
            text: Text to color
            color_name: Name of color from COLORS dict

        Returns:
            str: Colored text or plain text
        """
        if self.use_colors and color_name in self.COLORS:
            return f"{self.COLORS[color_name]}{text}{self.COLORS['reset']}"
        return text

    def _bar_chart(self, label, value, max_val, width=40):
        """
        Create an ASCII bar chart bar.

        Args:
            label: Label for the bar
            value: Numeric value
            max_val: Maximum value for scaling
            width: Width of the bar in characters

        Returns:
            str: Formatted bar chart line
        """
        bar_len = int((value / max_val) * width) if max_val > 0 else 0
        bar = '█' * bar_len + '░' * (width - bar_len)
        percentage = f"{value:.1f}%"
        return f"  {label:20s} |{bar}| {percentage:8s}"

    def show_prediction_result(self, result, record_num=1, total=1):
        """
        Display a prediction result with formatting.

        Args:
            result: Prediction result dictionary
            record_num: Current record number
            total: Total number of records
        """
        class_name = result['predicted_class']
        priority = result['priority']
        confidence = result.get('confidence', 0)

        # Get color for class
        color = self.CLASS_COLORS.get(class_name, 'reset')

        print("\n" + "=" * 60)
        print(f"  PREDICTION RESULT - Record {record_num}/{total}")
        print("=" * 60)

        # Main prediction display
        print(f"\n  {self._color('Predicted Class:', 'bold')} {self._color(class_name.upper(), color)}")
        print(f"  {self._color('Priority Level:', 'bold')} {self._color(priority, color)}")
        print(f"  {self._color('Confidence Score:', 'bold')} {confidence:.2f}%")

        # Show probability distribution
        if 'all_probabilities' in result:
            print(f"\n  {self._color('Class Probabilities:', 'bold')}")
            print("  " + "-" * 50)

            probs = result['all_probabilities']
            max_prob = max(probs.values())

            for cls, prob in probs.items():
                cls_color = self.CLASS_COLORS.get(cls, 'reset')
                bar_line = self._bar_chart(cls, prob, 100, 30)
                # Apply color to the bar
                if self.use_colors:
                    bar_line = bar_line.replace('|', f"{self.COLORS['cyan']}|{self.COLORS['reset']}")
                print(self._color(bar_line, cls_color))

        # Explanation
        print(f"\n  {self._color('>>> Model Insight:', 'magenta')}")
        print(f"  {result['explanation']}")

        # Feature values
        print(f"\n  {self._color('Input Features:', 'bold')}")
        for feature, value in result['features'].items():
            print(f"    • {feature:20s}: {value}")

        print("=" * 60)

    def show_feature_importance(self, model):
        """
        Display feature importance as ASCII bar chart.

        Args:
            model: Trained sklearn model
        """
        if not hasattr(model, 'feature_importances_'):
            print("\n[i] Model does not support feature importance")
            return

        # Get feature names
        feature_names = getattr(model, 'feature_names_', None)
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(model.feature_importances_))]

        importances = model.feature_importances_

        print("\n" + "=" * 60)
        print("  FEATURE IMPORTANCE (How model makes decisions)")
        print("=" * 60)

        # Sort by importance
        importance_data = list(zip(feature_names, importances))
        importance_data.sort(key=lambda x: x[1], reverse=True)

        max_importance = max(importances)

        for feature, importance in importance_data:
            bar = self._bar_chart(feature, importance * 100, max_importance * 100, 35)
            print(bar)

        print("\n  " + self._color("[i] Higher bars = More important for classification", 'cyan'))
        print("=" * 60)

    def show_model_details(self, model):
        """
        Display detailed model information.

        Args:
            model: Trained sklearn model
        """
        print("\n" + "=" * 60)
        print("  MODEL ARCHITECTURE DETAILS")
        print("=" * 60)

        model_type = type(model).__name__
        print(f"\n  {self._color('Model Type:', 'bold')} {model_type}")

        # Show parameters
        if hasattr(model, 'get_params'):
            params = model.get_params()
            print(f"\n  {self._color('Hyperparameters:', 'bold')}")
            for key, value in params.items():
                print(f"    • {key:25s}: {value}")

        # Show feature info
        if hasattr(model, 'n_features_in_'):
            print(f"\n  {self._color('Input Features:', 'bold')} {model.n_features_in_}")

        # Show number of classes
        if hasattr(model, 'n_classes_'):
            print(f"  {self._color('Output Classes:', 'bold')} {model.n_classes_}")
            if hasattr(model, 'classes_'):
                classes = [str(c) for c in model.classes_]
                print(f"    Classes: {', '.join(classes)}")

        # Algorithm explanation
        print(f"\n  {self._color('>>> Algorithm Explanation:', 'magenta')}")
        if 'RandomForest' in model_type:
            print("""    Random Forest is an ensemble learning method that operates
    by constructing multiple decision trees during training.
    The final prediction is based on majority voting across all trees.

    Key Benefits:
    • Reduces overfitting compared to single decision trees
    • Handles high-dimensional data well
    • Provides feature importance scores""")
        elif 'GradientBoosting' in model_type:
            print("""    Gradient Boosting builds trees sequentially, where each new
    tree corrects errors made by previous trees.
    This creates a strong predictive model from weak learners.

    Key Benefits:
    • High prediction accuracy
    • Handles mixed data types
    • Flexible loss functions""")

        print("=" * 60)


class Logger:
    """
    Provides formatted logging output for the demo.
    Shows step-by-step progress through the pipeline.
    """

    SYMBOLS = {
        'step': '[▶]',
        'success': '[✓]',
        'error': '[✗]',
        'info': '[i]',
        'warning': '[!]'
    }

    def step(self, message):
        """Log a step in progress."""
        print(f"{self.SYMBOLS['step']} {message}")

    def success(self, message):
        """Log successful completion."""
        print(f"{self.SYMBOLS['success']} {message}")

    def error(self, message):
        """Log an error."""
        print(f"{self.SYMBOLS['error']} {message}")

    def info(self, message):
        """Log informational message."""
        print(f"{self.SYMBOLS['info']} {message}")

    def warning(self, message):
        """Log a warning."""
        print(f"{self.SYMBOLS['warning']} {message}")
