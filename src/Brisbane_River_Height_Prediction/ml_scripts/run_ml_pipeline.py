#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - ML Pipeline

This script runs the entire machine learning pipeline:
1. Generate synthetic data (optional)
2. Preprocess the data
3. Train and evaluate the linear regression model
4. Train and evaluate the random forest model
5. Train and evaluate the XGBoost model
6. Train and evaluate the TPOT AutoML model (optional)
7. Compare the models
"""

# ============== CONFIGURATION OPTIONS ==============
# Set to True to run data generation before ML pipeline
GENERATE_DATA = False

# Set to True to apply sample weights that emphasize flood events
WEIGHT_FLOOD_EVENTS = True
# Weighting factor for flood events (higher = more emphasis)
FLOOD_WEIGHT_FACTOR = 15
# Threshold for defining a flood event (in meters)
FLOOD_THRESHOLD = 1.7

# Set to True to use polynomial features for tide_height
USE_TIDE_POLYNOMIALS = False

# Set to True to use cross-validation (multiple train-test splits)
USE_CROSS_VALIDATION = False

# Date range filter for the dataset
# Options: 'full', 'post_dam' (1980+), 'modern' (2010+)
DATE_RANGE = 'modern'
# Custom date range (only used if DATE_RANGE = 'custom')
CUSTOM_START_DATE = '1980-01-01'
CUSTOM_END_DATE = '2023-12-31'

# Feature selection options
# Set to True to use iterative feature selection
USE_FEATURE_SELECTION = True
# Base features to always include (tide_height is the starting point)
BASE_FEATURES = ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 'Wivenhoe_Level', 'Rainfall3Day', 'API', 'Savages_Level_lag_2', 'Bremer_Level_lag_3']
# Minimum improvement in test R² required to keep a feature
MIN_R2_IMPROVEMENT = 0.01

# Set to False to skip TPOT (which can take a long time to run)
RUN_TPOT = False

# Set to True to save models for inference after pipeline completion
SAVE_MODELS_FOR_INFERENCE = False

# Data file option
# Options: 'standard' (with missing values), 'filled' (all missing values filled)
DATA_FILE_OPTION = 'filled'

# ==================================================

import os
import subprocess
import time
import sys

def run_script(script_path, description, args=None):
    """
    Run a Python script and print its output.
    
    Args:
        script_path: Path to the script
        description: Description of the script for display
        args: Additional command-line arguments to pass to the script
    """
    print(f"\n{'=' * 80}")
    print(f"Running {description}: {os.path.basename(script_path)}")
    print(f"{'=' * 80}\n")
    
    cmd = [sys.executable, script_path]
    if args:
        cmd.extend(args)
    
    start_time = time.time()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        bufsize=1
    )
    
    # Print output in real-time
    for line in process.stdout:
        print(line, end='')
    
    # Wait for the process to complete
    process.wait()
    
    # Print any errors
    for line in process.stderr:
        print(f"ERROR: {line}", end='')
    
    elapsed_time = time.time() - start_time
    
    print(f"\n{'-' * 80}")
    print(f"Completed in {elapsed_time:.2f} seconds with exit code {process.returncode}")
    print(f"{'-' * 80}\n")
    
    return process.returncode

def create_directories():
    """Create necessary directories for the ML pipeline."""
    # Define base directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Create directories
    directories = [
        os.path.join(base_dir, "ml_scripts", "processed_data"),
        os.path.join(base_dir, "ml_scripts", "model_results"),
        os.path.join(base_dir, "ml_scripts", "model_comparison")
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def main():
    """Main function to run the ML pipeline."""
    print("=== Brisbane River Water Level Prediction - ML Pipeline ===")
    
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(base_dir)  # Parent directory of ml_scripts
    data_dir = os.path.join(base_dir, "processed_data")
    model_results_dir = os.path.join(base_dir, "model_results")
    model_comparison_dir = os.path.join(base_dir, "model_comparison")
    
    # Create directories if they don't exist
    for directory in [data_dir, model_results_dir, model_comparison_dir]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")
    
    # Step 0 (Optional): Generate synthetic data
    if GENERATE_DATA:
        print("\n=== Step 0: Generating Synthetic Data ===")
        
        # First run the rainfall data merger to ensure all rainfall data is available
        rainfall_merger_script = os.path.join(project_dir, "merge_rainfall_data.py")
        rainfall_merger_exit_code = run_script(rainfall_merger_script, "Rainfall data merging")
        if rainfall_merger_exit_code != 0:
            print("Error running rainfall data merger. Stopping pipeline.")
            return
        print("Rainfall data merging completed successfully.")
        
        # Then run the data generator script
        data_generator_script = os.path.join(project_dir, "brisbane_river_generator.py")
        data_generator_exit_code = run_script(data_generator_script, "Data generation")
        if data_generator_exit_code != 0:
            print("Error running data generation. Stopping pipeline.")
            return
        print("Data generation completed successfully.")
    
    # Prepare flood weighting arguments
    flood_args = []
    if WEIGHT_FLOOD_EVENTS:
        flood_args = [
            "--weight_flood_events", "True",
            "--flood_weight_factor", str(FLOOD_WEIGHT_FACTOR),
            "--flood_threshold", str(FLOOD_THRESHOLD)
        ]
    
    # Step 1: Create model comparison script if it doesn't exist
    model_evaluation_script = os.path.join(base_dir, "model_evaluation.py")
    run_script(model_evaluation_script, "Creating model comparison script")
    
    # Step 2: Preprocess the data
    print("\n=== Step 2: Preprocessing Data ===")
    preprocess_script = os.path.join(base_dir, "preprocess_data.py")
    preprocess_args = [
        "--flood_threshold", str(FLOOD_THRESHOLD)
    ]
    if USE_TIDE_POLYNOMIALS:
        preprocess_args.extend(["--use_tide_polynomials"])
    if USE_CROSS_VALIDATION:
        preprocess_args.extend(["--use_cross_validation"])
    
    # Add date range parameters
    preprocess_args.extend(["--date_range", DATE_RANGE])
    if DATE_RANGE == 'custom':
        preprocess_args.extend(["--start_date", CUSTOM_START_DATE, "--end_date", CUSTOM_END_DATE])
    
    # Add data file option
    preprocess_args.extend(["--data_file_option", DATA_FILE_OPTION])
    
    # Add feature selection parameters
    if USE_FEATURE_SELECTION:
        preprocess_args.extend(["--use_feature_selection"])
        preprocess_args.extend(["--base_features"] + BASE_FEATURES)
        preprocess_args.extend(["--min_r2_improvement", str(MIN_R2_IMPROVEMENT)])
    
    preprocess_exit_code = run_script(preprocess_script, "Data preprocessing", preprocess_args)
    if preprocess_exit_code != 0:
        print("Error running Data preprocessing. Stopping pipeline.")
        return
    
    # Step 3: Train and evaluate linear regression model
    linear_regression_script = os.path.join(base_dir, "linear_regression_model.py")
    linear_regression_exit_code = run_script(linear_regression_script, "Linear regression model", flood_args)
    if linear_regression_exit_code != 0:
        print("Error running Linear regression model. Stopping pipeline.")
        return
    
    # Step 4: Train and evaluate random forest model
    random_forest_script = os.path.join(base_dir, "random_forest_model.py")
    random_forest_exit_code = run_script(random_forest_script, "Random forest model", flood_args)
    if random_forest_exit_code != 0:
        print("Error running Random forest model. Stopping pipeline.")
        return
    
    # Step 5: Train and evaluate XGBoost model
    xgboost_script = os.path.join(base_dir, "xgboost_model.py")
    xgboost_exit_code = run_script(xgboost_script, "XGBoost model", flood_args)
    if xgboost_exit_code != 0:
        print("Error running XGBoost model. Stopping pipeline.")
        return
    
    # Step 6 (Optional): Train and evaluate TPOT model
    if RUN_TPOT:
        tpot_script = os.path.join(base_dir, "tpot_model.py")
        tpot_exit_code = run_script(tpot_script, "TPOT AutoML model", flood_args)
        if tpot_exit_code != 0:
            print("Error running TPOT model. Stopping pipeline.")
            return
    
    # Step 7: Compare models
    compare_models_script = os.path.join(base_dir, "compare_models.py")
    compare_models_exit_code = run_script(compare_models_script, "Model comparison")
    if compare_models_exit_code != 0:
        print("Error running Model comparison. Stopping pipeline.")
        return

    # Print completion message
    print(f"\n{'=' * 80}")
    print(f"ML Pipeline completed")
    print(f"{'=' * 80}")
    print("\nResults are available in the following directories:")
    print("  - Processed data: ml_scripts/processed_data")
    print("  - Model results: ml_scripts/model_results")
    print("  - Model comparison: ml_scripts/model_comparison")
    
    # Step 8 (Optional): Save models for inference
    if SAVE_MODELS_FOR_INFERENCE:
        print("\n=== Step 8: Saving Models for Inference ===")
        save_models_script = os.path.join(base_dir, "save_models_for_inference.py")
        save_models_exit_code = run_script(save_models_script, "Saving models for inference")
        if save_models_exit_code != 0:
            print("Error saving models for inference.")
        else:
            print("Models saved successfully for inference.")
            print("Inference models are available in: inference/")

if __name__ == "__main__":
    main()
