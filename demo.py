#!/usr/bin/env python3
"""
Intent-Aware Network Stack - Demo Tool
======================================
A terminal-based CLI application for demonstrating network traffic
classification using machine learning models.

This tool helps explain how ML models classify network traffic into:
- Interactive
- Streaming
- Background
- Malicious

Author: Student Project
Date: 2026-04-19
"""

import sys
import os
import argparse

# Import our custom modules
from model_loader import ModelLoader
from predictor import Predictor
from utils import Visualizer, Logger


class DemoApp:
    """
    Main application class that handles the CLI menu system.
    Coordinates between model loading, prediction, and visualization.
    """

    def __init__(self):
        """Initialize the demo application with required components."""
        self.model_loader = ModelLoader()
        self.predictor = None
        self.visualizer = Visualizer()
        self.logger = Logger()
        self.current_data = None
        self.model = None

    def clear_screen(self):
        """Clear the terminal screen for better presentation."""
        os.system('cls' if os.name == 'nt' else 'clear')

    def print_header(self):
        """Display the application header with styling."""
        print("\n" + "=" * 60)
        print("   INTENT-AWARE NETWORK STACK - DEMO TOOL")
        print("=" * 60)
        print("   AI-Powered Network Traffic Classification")
        print("=" * 60 + "\n")

    def print_menu(self):
        """Display the main menu options."""
        print("\n" + "-" * 40)
        print("MAIN MENU")
        print("-" * 40)
        print("1. Load sample dataset")
        print("2. Enter custom input manually")
        print("3. Run prediction")
        print("4. Show model details")
        print("5. Run demo mode (auto-presentation)")
        print("6. Exit")
        print("-" * 40)

    def option_load_sample(self):
        """
        Option 1: Load sample data from CSV file.
        This demonstrates how the model receives input data.
        """
        self.logger.step("Loading sample dataset...")

        try:
            import pandas as pd
            # Load sample data
            sample_path = os.path.join(os.path.dirname(__file__), 'sample_data.csv')

            if not os.path.exists(sample_path):
                self.logger.error("Sample data file not found!")
                return

            self.current_data = pd.read_csv(sample_path)
            self.logger.success(f"Loaded {len(self.current_data)} records")

            print("\n>>> Sample Data Preview:")
            print(self.current_data.head().to_string())

            self.logger.info("Data ready for prediction")

        except Exception as e:
            self.logger.error(f"Failed to load data: {str(e)}")

    def option_custom_input(self):
        """
        Option 2: Accept manual feature input from user.
        Allows interactive testing with custom values.
        """
        self.logger.step("Collecting custom input...")

        print("\n>>> Enter Network Flow Features:")
        print("(These features represent a single network flow)\n")

        try:
            features = {}

            # Collect feature values from user
            features['packet_size'] = float(input("Packet Size (bytes): "))
            features['duration'] = float(input("Duration (seconds): "))
            features['inter_arrival_time'] = float(input("Inter-Arrival Time (ms): "))
            features['protocol'] = int(input("Protocol (0=TCP, 1=UDP, 2=ICMP): "))
            features['packet_count'] = int(input("Packet Count: "))
            features['byte_count'] = int(input("Byte Count: "))

            # Convert to DataFrame format
            import pandas as pd
            self.current_data = pd.DataFrame([features])

            print("\n>>> Input Record:")
            print(self.current_data.to_string())
            self.logger.success("Custom input recorded")

        except ValueError as e:
            self.logger.error(f"Invalid input: {str(e)}")
        except Exception as e:
            self.logger.error(f"Error: {str(e)}")

    def option_run_prediction(self):
        """
        Option 3: Execute prediction on loaded data.
        Shows classification results with explanations.
        """
        if self.current_data is None:
            self.logger.error("No data loaded! Use option 1 or 2 first.")
            return

        if self.model is None:
            self.logger.step("Loading model...")
            self.model = self.model_loader.load_model()
            if self.model is None:
                self.logger.error("Could not load model!")
                return
            self.predictor = Predictor(self.model)

        self.logger.step("Running prediction...")

        try:
            # Run prediction
            results = self.predictor.predict(self.current_data)

            # Display results for each record
            for idx, result in enumerate(results):
                self.visualizer.show_prediction_result(
                    result,
                    record_num=idx + 1,
                    total=len(results)
                )

            # Show model explainability
            self.visualizer.show_feature_importance(self.model)

            self.logger.success("Prediction complete!")

        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            import traceback
            traceback.print_exc()

    def option_model_details(self):
        """
        Option 4: Display detailed information about the loaded model.
        Helps explain the ML architecture to the project guide.
        """
        if self.model is None:
            self.model = self.model_loader.load_model()
            if self.model:
                self.predictor = Predictor(self.model)

        if self.model:
            self.visualizer.show_model_details(self.model)
        else:
            self.logger.error("No model available to display")

    def option_demo_mode(self):
        """
        Option 5: Automated demo mode for presentation.
        Runs through all features automatically with sample data.
        """
        self.logger.info("Starting DEMO MODE for presentation...")
        print("\n" + "=" * 60)
        print("  DEMO MODE - Automated Presentation")
        print("=" * 60)
        input("\nPress Enter to start the demo...")

        # Step 1: Load model
        self.clear_screen()
        self.print_header()
        print("\n>>> STEP 1: Loading ML Model")
        print("-" * 40)
        self.model = self.model_loader.load_model()
        if self.model:
            self.logger.success("Model loaded successfully!")
            self.predictor = Predictor(self.model)
        input("\nPress Enter to continue...")

        # Step 2: Load sample data
        self.clear_screen()
        self.print_header()
        print("\n>>> STEP 2: Loading Sample Network Flow Data")
        print("-" * 40)
        self.option_load_sample()
        input("\nPress Enter to continue...")

        # Step 3: Show model details
        self.clear_screen()
        self.print_header()
        print("\n>>> STEP 3: Model Architecture")
        print("-" * 40)
        self.visualizer.show_model_details(self.model)
        input("\nPress Enter to continue...")

        # Step 4: Run prediction
        self.clear_screen()
        self.print_header()
        print("\n>>> STEP 4: Running Classification")
        print("-" * 40)
        if self.current_data is not None and self.predictor:
            results = self.predictor.predict(self.current_data)
            for idx, result in enumerate(results):
                self.visualizer.show_prediction_result(
                    result,
                    record_num=idx + 1,
                    total=len(results)
                )
        input("\nPress Enter to continue...")

        # Step 5: Feature importance
        self.clear_screen()
        self.print_header()
        print("\n>>> STEP 5: Understanding Model Decisions")
        print("-" * 40)
        self.visualizer.show_feature_importance(self.model)
        input("\nPress Enter to finish...")

        # Summary
        self.clear_screen()
        self.print_header()
        print("\n" + "=" * 60)
        print("  DEMO COMPLETE!")
        print("=" * 60)
        print("\nThis tool demonstrates:")
        print("  [+] ML-based network traffic classification")
        print("  [+] Feature extraction from network flows")
        print("  [+] Model explainability and interpretability")
        print("  [+] Intent-aware prioritization")
        print("\n" + "=" * 60)

    def run(self):
        """Main application loop."""
        self.clear_screen()
        self.print_header()

        while True:
            self.print_menu()
            choice = input("\nEnter your choice (1-6): ").strip()

            if choice == '1':
                self.option_load_sample()
            elif choice == '2':
                self.option_custom_input()
            elif choice == '3':
                self.option_run_prediction()
            elif choice == '4':
                self.option_model_details()
            elif choice == '5':
                self.option_demo_mode()
            elif choice == '6':
                print("\nThank you for using Intent-Aware Network Stack Demo!")
                print("Goodbye!\n")
                break
            else:
                self.logger.error("Invalid choice. Please enter 1-6.")


def main():
    """
    Entry point for the application.
    Handles command-line arguments and starts the demo.
    """
    parser = argparse.ArgumentParser(
        description="Intent-Aware Network Stack - Demo Tool"
    )
    parser.add_argument(
        '--demo', '-d',
        action='store_true',
        help='Run in automated demo mode'
    )
    args = parser.parse_args()

    app = DemoApp()

    if args.demo:
        # Run directly in demo mode
        app.option_demo_mode()
    else:
        # Run interactive menu
        app.run()


if __name__ == "__main__":
    main()
