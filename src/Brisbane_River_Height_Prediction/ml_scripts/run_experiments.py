#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Automated Experiments

This script runs a series of experiments with different configurations:
1. Different dataset splits (full, post_dam, modern)
2. Feature selection with various feature sets
3. Different flood weight factors (1, 3, 5, 10, 15)
4. Different data file options (standard, filled)

The script calculates both regular performance metrics and flood-specific metrics
for each experiment configuration. Results are saved to CSV files for analysis,
and a detailed recommendation is generated based on the best-performing models.

Command line options:
  --test       Run in test mode with only a few experiments
  --clean      Clean previous experiment results before running
  --logging    Output verbosity: 'normal' (default) or 'detailed'

Results are saved to the experiment_results directory.
"""

import os
import subprocess
import time
import sys
import pandas as pd
import numpy as np
import json
import argparse
from datetime import datetime

# Global constants
FLOOD_WEIGHT = 0.7  # Weight for flood metrics in the weighted score (0.7 means 70% weight on flood metrics)
PRIORITIZE_FLOOD_METRICS = True  # Whether to prioritize flood metrics when selecting the best model

# Base configuration
BASE_CONFIG = {
    "GENERATE_DATA": False,
    "WEIGHT_FLOOD_EVENTS": True,
    "FLOOD_WEIGHT_FACTOR": 10,
    "FLOOD_THRESHOLD": 1.7,
    "USE_TIDE_POLYNOMIALS": False,
    "USE_CROSS_VALIDATION": False,
    "DATE_RANGE": "full",
    "CUSTOM_START_DATE": "1980-01-01",
    "CUSTOM_END_DATE": "2023-12-31",
    "USE_FEATURE_SELECTION": True,
    "BASE_FEATURES": ["tide_height"],
    "MIN_R2_IMPROVEMENT": 0.01,
    "RUN_TPOT": False,  # Disable TPOT for faster experiments
    "SAVE_MODELS_FOR_INFERENCE": False,  # Disable saving models for faster experiments
    "DATA_FILE_OPTION": "standard"  # Options: 'standard' (with missing values), 'filled' (all missing values filled)
}

# Experiment settings
TEST_MODE = False  # Set to True to run only the first 20 experiments
MAX_TEST_EXPERIMENTS = 3  # Number of experiments to run in test mode
LOGGING_OUTPUT = "normal"  # Output verbosity: "normal" or "detailed"

def update_config_file(config):
    """
    Update the run_ml_pipeline.py file with the given configuration.
    
    Args:
        config: Dictionary of configuration options
    """
    print("Updating configuration file with:")
    print(f"  Date Range: {config['DATE_RANGE']}")
    print(f"  Flood Weight Factor: {config['FLOOD_WEIGHT_FACTOR']}")
    print(f"  Base Features: {config['BASE_FEATURES']}")
    print(f"  Use Feature Selection: {config['USE_FEATURE_SELECTION']}")
    print(f"  Data File Option: {config['DATA_FILE_OPTION']}")
    
    config_lines = []
    config_lines.append("# ============== CONFIGURATION OPTIONS ==============")
    config_lines.append(f"# Set to True to run data generation before ML pipeline")
    config_lines.append(f"GENERATE_DATA = {config['GENERATE_DATA']}")
    config_lines.append("")
    config_lines.append(f"# Set to True to apply sample weights that emphasize flood events")
    config_lines.append(f"WEIGHT_FLOOD_EVENTS = {config['WEIGHT_FLOOD_EVENTS']}")
    config_lines.append(f"# Weighting factor for flood events (higher = more emphasis)")
    config_lines.append(f"FLOOD_WEIGHT_FACTOR = {config['FLOOD_WEIGHT_FACTOR']}")
    config_lines.append(f"# Threshold for defining a flood event (in meters)")
    config_lines.append(f"FLOOD_THRESHOLD = {config['FLOOD_THRESHOLD']}")
    config_lines.append("")
    config_lines.append(f"# Set to True to use polynomial features for tide_height")
    config_lines.append(f"USE_TIDE_POLYNOMIALS = {config['USE_TIDE_POLYNOMIALS']}")
    config_lines.append("")
    config_lines.append(f"# Set to True to use cross-validation (multiple train-test splits)")
    config_lines.append(f"USE_CROSS_VALIDATION = {config['USE_CROSS_VALIDATION']}")
    config_lines.append("")
    config_lines.append(f"# Date range filter for the dataset")
    config_lines.append(f"# Options: 'full', 'post_dam' (1980+), 'modern' (2010+)")
    config_lines.append(f"DATE_RANGE = '{config['DATE_RANGE']}'")
    config_lines.append(f"# Custom date range (only used if DATE_RANGE = 'custom')")
    config_lines.append(f"CUSTOM_START_DATE = '{config['CUSTOM_START_DATE']}'")
    config_lines.append(f"CUSTOM_END_DATE = '{config['CUSTOM_END_DATE']}'")
    config_lines.append("")
    config_lines.append(f"# Feature selection options")
    config_lines.append(f"# Set to True to use iterative feature selection")
    config_lines.append(f"USE_FEATURE_SELECTION = {config['USE_FEATURE_SELECTION']}")
    config_lines.append(f"# Base features to always include (tide_height is the starting point)")
    config_lines.append(f"BASE_FEATURES = {config['BASE_FEATURES']}")
    config_lines.append(f"# Minimum improvement in test R² required to keep a feature")
    config_lines.append(f"MIN_R2_IMPROVEMENT = {config['MIN_R2_IMPROVEMENT']}")
    config_lines.append("")
    config_lines.append(f"# Set to False to skip TPOT (which can take a long time to run)")
    config_lines.append(f"RUN_TPOT = {config['RUN_TPOT']}")
    config_lines.append("")
    config_lines.append(f"# Set to True to save models for inference after pipeline completion")
    config_lines.append(f"SAVE_MODELS_FOR_INFERENCE = {config['SAVE_MODELS_FOR_INFERENCE']}")
    config_lines.append("")
    config_lines.append(f"# Data file option")
    config_lines.append(f"# Options: 'standard' (with missing values), 'filled' (all missing values filled)")
    config_lines.append(f"DATA_FILE_OPTION = '{config['DATA_FILE_OPTION']}'")
    config_lines.append("")
    config_lines.append("# ==================================================")
    
    # Read the original file
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_ml_pipeline.py")
    with open(script_path, 'r') as f:
        lines = f.readlines()
    
    # Find the start and end of the configuration section
    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        if "# ============== CONFIGURATION OPTIONS ==============" in line:
            start_idx = i
        elif start_idx is not None and "# ==================================================" in line:
            end_idx = i + 1
            break
    
    if start_idx is None or end_idx is None:
        raise ValueError("Could not find configuration section in run_ml_pipeline.py")
    
    # Replace the configuration section
    new_lines = lines[:start_idx] + [line + "\n" for line in config_lines] + lines[end_idx:]
    
    # Write the updated file
    with open(script_path, 'w') as f:
        f.writelines(new_lines)
    
    # Also clear the preprocessed data directory to ensure fresh preprocessing
    preprocessed_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessed_data")
    if os.path.exists(preprocessed_dir):
        for file in os.listdir(preprocessed_dir):
            file_path = os.path.join(preprocessed_dir, file)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception as e:
                print(f"Error removing file {file_path}: {e}")

def run_ml_pipeline(logging_output="normal"):
    """
    Run the ML pipeline and extract model metrics.
    
    Args:
        logging_output: Output verbosity level ("normal" or "detailed")
    
    Returns:
        Dictionary of results with metrics for all models
    """
    print("Running ML pipeline...")
    
    # Get the path to the run_ml_pipeline.py script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_pipeline_script = os.path.join(script_dir, "run_ml_pipeline.py")
    model_results_dir = os.path.join(script_dir, "model_results")
    
    # Run the script as a subprocess
    try:
        if logging_output == "detailed":
            # Show all output
            subprocess.run(["python", ml_pipeline_script], check=True, text=True)
        else:
            # Suppress output
            with open(os.devnull, 'w') as devnull:
                subprocess.run(["python", ml_pipeline_script], check=True, 
                              stdout=devnull, stderr=subprocess.STDOUT, text=True)
            print("ML pipeline completed successfully (output suppressed)")
    except subprocess.CalledProcessError as e:
        print(f"Error running ML pipeline: {e}")
        return None
    
    # Initialize results dictionary
    results = {}
    
    # Extract metrics from CSV files (more reliable than depending on JSON)
    model_types = ["linear_regression", "random_forest", "xgboost"]
    
    for model_type in model_types:
        metrics_file = os.path.join(model_results_dir, f"{model_type}_metrics.csv")
        if os.path.exists(metrics_file):
            try:
                metrics_df = pd.read_csv(metrics_file)
                # Extract R² (or R2)
                r2_row = metrics_df[metrics_df['Metric'].str.contains('R²|R2', regex=True)]
                if not r2_row.empty:
                    results[f"{model_type}_r2"] = r2_row['Testing'].values[0]
                
                # Extract RMSE
                rmse_row = metrics_df[metrics_df['Metric'] == 'RMSE']
                if not rmse_row.empty:
                    results[f"{model_type}_rmse"] = rmse_row['Testing'].values[0]
                
                # Extract MAE
                mae_row = metrics_df[metrics_df['Metric'] == 'MAE']
                if not mae_row.empty:
                    results[f"{model_type}_mae"] = mae_row['Testing'].values[0]
                
                print(f"Loaded {model_type} metrics")
            except Exception as e:
                print(f"Error loading {model_type} metrics: {e}")
    
    # Calculate flood metrics
    try:
        # Import functions from evaluate_flood_metrics.py
        sys.path.insert(0, script_dir)
        from evaluate_flood_metrics import load_model_predictions, evaluate_flood_metrics, evaluate_non_flood_metrics, calculate_weighted_score
        
        # Load predictions for all models
        predictions = load_model_predictions(model_results_dir)
        
        if predictions:
            flood_threshold = 1.7
            
            # Calculate flood metrics for each model
            for model, pred_df in predictions.items():
                if 'actual_waterlevel' not in pred_df.columns or 'predicted_waterlevel' not in pred_df.columns:
                    print(f"Warning: Missing required columns in {model} predictions")
                    continue
                
                y_true = pred_df['actual_waterlevel'].values
                y_pred = pred_df['predicted_waterlevel'].values
                
                # Calculate metrics
                flood_metrics = evaluate_flood_metrics(y_true, y_pred, flood_threshold)
                non_flood_metrics = evaluate_non_flood_metrics(y_true, y_pred, flood_threshold)
                weighted_score = calculate_weighted_score(flood_metrics, non_flood_metrics, FLOOD_WEIGHT)
                
                # Add metrics to results
                results[f"{model}_flood_rmse"] = flood_metrics["flood_rmse"]
                results[f"{model}_flood_r2"] = flood_metrics["flood_r2"]
                results[f"{model}_flood_detection"] = flood_metrics["flood_detection_rate"]
                results[f"{model}_flood_false_alarm"] = flood_metrics["flood_false_alarm_rate"]
                results[f"{model}_num_flood_days"] = flood_metrics["num_flood_days"]
                results[f"{model}_non_flood_rmse"] = non_flood_metrics["non_flood_rmse"]
                results[f"{model}_non_flood_r2"] = non_flood_metrics["non_flood_r2"]
                results[f"{model}_num_non_flood_days"] = non_flood_metrics["num_non_flood_days"]
                results[f"{model}_weighted_rmse"] = weighted_score["weighted_rmse"]
                results[f"{model}_weighted_r2"] = weighted_score["weighted_r2"]
        else:
            print("No prediction files found for flood metrics calculation")
    except Exception as e:
        print(f"Warning: Error calculating flood metrics: {e}")
    
    # Check if we have any results
    if not results:
        print("No metrics could be extracted from model outputs")
        return None
    
    return results

def cleanup_intermediate_files():
    """
    Clean up intermediate experiment result files while keeping the final summary.
    """
    print("\nCleaning up intermediate experiment files...")
    
    # Clean up intermediate experiment results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_results")
    if os.path.exists(results_dir):
        # Count files before cleanup
        before_count = len([f for f in os.listdir(results_dir) if f.endswith('.csv')])
        
        # Keep only the final results file
        for file in os.listdir(results_dir):
            if file.endswith('.csv') and file != "experiment_results_final.csv" and file != "experiment_results_intermediate.csv":
                try:
                    os.remove(os.path.join(results_dir, file))
                except Exception as e:
                    print(f"Error removing file {file}: {e}")
        
        # Count files after cleanup
        after_count = len([f for f in os.listdir(results_dir) if f.endswith('.csv')])
        print(f"Removed {before_count - after_count} intermediate CSV files")
        
        # If we have a final results file, mention it
        final_results_path = os.path.join(results_dir, "experiment_results_final.csv")
        if os.path.exists(final_results_path):
            print(f"Kept final results file: {final_results_path}")

def clean_previous_results():
    """
    Clean up previous experiment results files.
    """
    print("Cleaning up previous experiment results...")
    
    # Define the path to the experiment results directory
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_results")
    
    # Check if the directory exists
    if os.path.exists(results_dir):
        # List of files to remove
        files_to_remove = [
            "experiment_results_final.csv",
            "experiment_results_progress.csv",
            "model_recommendation.txt",
            "flood_metrics_summary.csv"
        ]
        
        # Remove each file if it exists
        for file in files_to_remove:
            file_path = os.path.join(results_dir, file)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    print(f"Removed: {file_path}")
                except Exception as e:
                    print(f"Error removing {file_path}: {e}")
        
        print("Cleanup completed.")
    else:
        print(f"Results directory not found: {results_dir}")
        print("No cleanup needed.")

def run_experiments(test_mode=False, logging_output="normal"):
    """
    Run experiments with different configurations.
    
    Args:
        test_mode: If True, only run a small subset of experiments for testing
        logging_output: Output verbosity level ("normal" or "detailed")
    """
    print("=== Running Brisbane River Flood Prediction Experiments ===")
    
    # Define experiment parameters to match the original 360 experiments
    date_ranges = [
        "full",       # Full date range
        "post_dam",   # After dam construction
        "modern"      # Recent data only
    ]
    
    flood_weight_factors = [
        1,  # No special weighting
        3,  # Triple weight for flood events
        5,  # Five times weight for flood events
        10, # Ten times weight for flood events
        15  # Fifteen times weight for flood events
    ]
    
    data_file_options = [
        "standard",  # Standard data file
        "filled"     # Data file with filled missing values
    ]
    
    # Define feature sets to test - match the original configuration
    feature_sets = [
        ["tide_height"],
        ["tide_height", "Savages_Level"],
        ["tide_height", "Savages_Level", "Bremer_Level"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level", "Wivenhoe_Level"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level", "Wivenhoe_Level", "Rainfall3Day"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level", "Wivenhoe_Level", "Rainfall3Day", "API"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Savages_Level_lag_2", "Bremer_Level_lag_3"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level", "Savages_Level_lag_2", "Bremer_Level_lag_3", "Lockyer_Level_lag_1"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Savages_Normalized", "Bremer_Normalized"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Savages_Discharge", "Bremer_Discharge", "Lockyer_Discharge"],
        ["tide_height", "Savages_Level", "Bremer_Level", "Lockyer_Level", "Wivenhoe_Level", "Rainfall3Day", "API", "Savages_Level_lag_2", "Bremer_Level_lag_3"]
    ]
    
    # Create all combinations of parameters
    experiments = []
    for date_range in date_ranges:
        for flood_weight in flood_weight_factors:
            for data_file in data_file_options:
                for base_features in feature_sets:
                    experiments.append({
                        'date_range': date_range,
                        'flood_weight_factor': flood_weight,
                        'data_file_option': data_file,
                        'base_features': base_features
                    })
    
    # Calculate expected number of experiments
    expected_count = len(date_ranges) * len(flood_weight_factors) * len(data_file_options) * len(feature_sets)
    print(f"Expected number of experiments: {expected_count}")
    print(f"Actual number of experiments: {len(experiments)}")
    
    # Determine how many experiments to run
    if test_mode:
        print("Running in TEST MODE - only a subset of experiments will be executed")
        # In test mode, just run a few experiments
        max_test = min(MAX_TEST_EXPERIMENTS, len(experiments))
        experiments = experiments[:max_test]
        print(f"Limited to first {max_test} experiments")
    
    total_experiments = len(experiments)
    print(f"Total experiments to run: {total_experiments}")
    
    # Create a DataFrame to store results
    results = []
    
    # Create a directory for experiment results if it doesn't exist
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Define the path to the configuration file
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    
    # Run experiments
    for i, experiment in enumerate(experiments):
        print(f"\n=== Running Experiment {i+1}/{total_experiments} ===")
        print(f"Configuration: {experiment}")
        
        # Update configuration file
        update_config_file({
            'GENERATE_DATA': False,
            'WEIGHT_FLOOD_EVENTS': True,
            'FLOOD_WEIGHT_FACTOR': experiment['flood_weight_factor'],
            'FLOOD_THRESHOLD': 1.7,
            'USE_TIDE_POLYNOMIALS': False,
            'USE_CROSS_VALIDATION': False,
            'DATE_RANGE': experiment['date_range'],
            'CUSTOM_START_DATE': '1980-01-01',
            'CUSTOM_END_DATE': '2023-12-31',
            'USE_FEATURE_SELECTION': True,
            'BASE_FEATURES': experiment['base_features'],  # This is now a list of features
            'MIN_R2_IMPROVEMENT': 0.01,
            'RUN_TPOT': False,
            'SAVE_MODELS_FOR_INFERENCE': False,
            'DATA_FILE_OPTION': experiment['data_file_option']
        })
        
        # Run ML pipeline
        experiment_results = run_ml_pipeline(logging_output=logging_output)
        
        if experiment_results:
            # Add experiment parameters to results
            experiment_results.update({
                'date_range': experiment['date_range'],
                'flood_weight_factor': experiment['flood_weight_factor'],
                'data_file_option': experiment['data_file_option'],
                'base_features': str(experiment['base_features'])  # Convert list to string for storage
            })
            
            # Add experiment index
            experiment_results['experiment_id'] = i + 1
            
            # Add to results list
            results.append(experiment_results)
            
            # Save intermediate results
            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(results_dir, "experiment_results_progress.csv"), index=False)
            
            print(f"Experiment {i+1} completed and results saved.")
        else:
            print(f"Warning: Experiment {i+1} failed to produce results.")
    
    # Save final results
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(results_dir, "experiment_results_final.csv"), index=False)
        print(f"\nAll experiments completed. Results saved to {os.path.join(results_dir, 'experiment_results_final.csv')}")
        
        # Analyze results
        metrics_present = analyze_results(results_df)
        
        print("\nExperiment suite completed successfully.")
        return results_df
    else:
        print("\nNo results were produced from any experiments.")
        return None

def analyze_results(results_df):
    """
    Analyze experiment results.
    
    Args:
        results_df: DataFrame of experiment results
    """
    print("\n=== Analyzing Results ===")
    
    # Check if we have flood metrics in the results
    flood_metrics_present = any(col for col in results_df.columns if 'flood_r2' in col)
    
    # Define metrics to analyze
    metrics = [
        ('linear_regression_r2', 'Linear Regression R²'),
        ('random_forest_r2', 'Random Forest R²'),
        ('xgboost_r2', 'XGBoost R²')
    ]
    
    flood_metrics = [
        ('linear_regression_flood_r2', 'Linear Regression Flood R²'),
        ('random_forest_flood_r2', 'Random Forest Flood R²'),
        ('xgboost_flood_r2', 'XGBoost Flood R²')
    ]
    
    weighted_metrics = [
        ('linear_regression_weighted_r2', 'Linear Regression Weighted R²'),
        ('random_forest_weighted_r2', 'Random Forest Weighted R²'),
        ('xgboost_weighted_r2', 'XGBoost Weighted R²')
    ]
    
    # Get metrics that are present in the results
    metrics_present = [m for m, _ in metrics if m in results_df.columns]
    flood_metrics_present = [m for m, _ in flood_metrics if m in results_df.columns]
    weighted_metrics_present = [m for m, _ in weighted_metrics if m in results_df.columns]
    
    # Print summary of results
    print("\n=== Summary of Results ===")
    
    # Check if we have any valid flood metrics
    has_valid_flood_data = False
    models_with_flood_data = 0
    total_models = len(results_df)
    
    if flood_metrics_present:
        # Count models with valid flood data
        for model_prefix in ['linear_regression', 'random_forest', 'xgboost']:
            flood_r2_col = f"{model_prefix}_flood_r2"
            
            if flood_r2_col in results_df.columns:
                valid_flood_df = results_df[~results_df[flood_r2_col].isna()]
                
                if not valid_flood_df.empty:
                    has_valid_flood_data = True
                    models_with_flood_data += len(valid_flood_df)
    
    print(f"Total experiments: {len(results_df)}")
    print(f"Date ranges tested: {results_df['date_range'].unique().tolist()}")
    print(f"Flood weight factors tested: {results_df['flood_weight_factor'].unique().tolist()}")
    print(f"Data file options tested: {results_df['data_file_option'].unique().tolist()}")
    print(f"Has valid flood data: {'Yes' if has_valid_flood_data else 'No'}")
    print(f"Models with flood data: {models_with_flood_data} out of {total_models} ({models_with_flood_data/total_models*100:.1f}%)")
    
    if has_valid_flood_data and models_with_flood_data < total_models:
        print("\nWARNING: Some models do not have flood data in their test sets.")
        print("These models will be excluded from flood-based selection criteria.")
    
    # Find best configurations for each model based on appropriate metrics
    print("\n=== Best Configurations ===")
    
    # Function to print configuration details
    def print_config(config, metric_name, metric_value):
        print(f"  Date Range: {config['date_range']}")
        print(f"  Flood Weight Factor: {config['flood_weight_factor']}")
        print(f"  Data File Option: {config['data_file_option']}")
        print(f"  Base Features: {config['base_features']}")
        print(f"  {metric_name}: {metric_value:.4f}")
        
        # Print flood metrics if available
        model_prefix = metric_name.split('_')[0]
        flood_r2_col = f"{model_prefix}_flood_r2"
        flood_rmse_col = f"{model_prefix}_flood_rmse"
        num_flood_days_col = f"{model_prefix}_num_flood_days"
        
        if flood_r2_col in config and not pd.isna(config[flood_r2_col]) and config[num_flood_days_col] > 0:
            print(f"  Flood R²: {config[flood_r2_col]:.4f}")
            print(f"  Flood RMSE: {config[flood_rmse_col]:.4f}")
            print(f"  Flood Days: {int(config[num_flood_days_col])}")
        elif num_flood_days_col in config:
            print(f"  Flood Days: {int(config[num_flood_days_col]) if not pd.isna(config[num_flood_days_col]) else 0}")
    
    # If we have valid flood data, prioritize flood metrics
    if has_valid_flood_data and PRIORITIZE_FLOOD_METRICS:
        print("\n--- Best Models Based on Flood Performance ---")
        print("(Only considering models with flood data in their test sets)")
        
        for metric, metric_name in flood_metrics:
            if metric in results_df.columns:
                # Filter to only include rows with valid flood data
                valid_flood_df = results_df[~results_df[metric].isna()]
                
                if not valid_flood_df.empty:
                    best_idx = valid_flood_df[metric].idxmax()
                    best_config = valid_flood_df.loc[best_idx]
                    
                    print(f"\nBest {metric_name}:")
                    print_config(best_config, metric_name, best_config[metric])
        
        # Also show best weighted metrics
        print("\n--- Best Models Based on Weighted Performance (Flood + Normal) ---")
        print("(Only considering models with flood data in their test sets)")
        
        for metric, metric_name in weighted_metrics:
            if metric in results_df.columns:
                # Get the corresponding flood metric to filter by
                model_prefix = metric.split('_')[0]
                flood_metric = f"{model_prefix}_flood_r2"
                
                # Filter to only include rows with valid flood data
                if flood_metric in results_df.columns:
                    valid_weighted_df = results_df[~results_df[flood_metric].isna()]
                    
                    if not valid_weighted_df.empty and metric in valid_weighted_df.columns:
                        best_idx = valid_weighted_df[metric].idxmax()
                        best_config = valid_weighted_df.loc[best_idx]
                        
                        print(f"\nBest {metric_name}:")
                        print_config(best_config, metric_name, best_config[metric])
    
    # Always show best overall performance
    print("\n--- Best Models Based on Overall Performance ---")
    print("(All models included, regardless of flood data availability)")
    
    for metric, metric_name in metrics:
        if metric in results_df.columns:
            best_idx = results_df[metric].idxmax()
            best_config = results_df.loc[best_idx]
            
            print(f"\nBest {metric_name}:")
            print_config(best_config, metric_name, best_config[metric])
    
    # Create a detailed recommendation file
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_results")
    os.makedirs(results_dir, exist_ok=True)
    recommendation_file = os.path.join(results_dir, "model_recommendation.txt")
    
    with open(recommendation_file, 'w') as f:
        f.write("=== BRISBANE RIVER FLOOD PREDICTION MODEL RECOMMENDATION ===\n\n")
        
        if has_valid_flood_data and PRIORITIZE_FLOOD_METRICS:
            f.write("RECOMMENDATIONS BASED ON FLOOD PERFORMANCE\n\n")
            
            if models_with_flood_data < total_models:
                f.write(f"Note: Only {models_with_flood_data} out of {total_models} models ({models_with_flood_data/total_models*100:.1f}%) had flood data in their test sets.\n")
                f.write("Models without flood data were excluded from flood-based selection criteria.\n\n")
            
            # Find best model for flood prediction
            best_flood_models = {}
            
            for model_prefix in ['linear_regression', 'random_forest', 'xgboost']:
                flood_r2_col = f"{model_prefix}_flood_r2"
                
                if flood_r2_col in results_df.columns and not results_df[flood_r2_col].isna().all():
                    # Filter to only include rows with valid flood data
                    valid_flood_df = results_df[~results_df[flood_r2_col].isna()]
                    
                    if not valid_flood_df.empty:
                        best_idx = valid_flood_df[flood_r2_col].idxmax()
                        best_config = valid_flood_df.loc[best_idx]
                        best_flood_models[model_prefix] = (best_config[flood_r2_col], best_config)
            
            if best_flood_models:
                # Find the best model across all types
                best_model_type = max(best_flood_models.items(), key=lambda x: x[1][0])[0]
                best_r2, best_config = best_flood_models[best_model_type]
                
                f.write(f"Best Model for Flood Prediction: {best_model_type.replace('_', ' ').title()}\n")
                f.write(f"Configuration:\n")
                f.write(f"  Date Range: {best_config['date_range']}\n")
                f.write(f"  Flood Weight Factor: {best_config['flood_weight_factor']}\n")
                f.write(f"  Data File Option: {best_config['data_file_option']}\n")
                f.write(f"  Base Features: {best_config['base_features']}\n\n")
                
                f.write(f"Performance Metrics:\n")
                f.write(f"  Flood R²: {best_config[f'{best_model_type}_flood_r2']:.4f}\n")
                f.write(f"  Flood RMSE: {best_config[f'{best_model_type}_flood_rmse']:.4f}\n")
                f.write(f"  Overall R²: {best_config[f'{best_model_type}_r2']:.4f}\n")
                f.write(f"  Weighted R²: {best_config[f'{best_model_type}_weighted_r2'] if f'{best_model_type}_weighted_r2' in best_config else 'N/A'}\n\n")
            else:
                f.write("No models with valid flood data found.\n\n")
        else:
            f.write("RECOMMENDATIONS BASED ON OVERALL PERFORMANCE\n\n")
            if has_valid_flood_data:
                f.write("Note: Flood data was available but not prioritized for model selection.\n\n")
            else:
                f.write("Note: No valid flood data was available for evaluation.\n")
                f.write("These recommendations are based solely on overall performance metrics.\n\n")
            
            # Find best model based on overall R²
            best_overall_models = {}
            
            for model_prefix in ['linear_regression', 'random_forest', 'xgboost']:
                r2_col = f"{model_prefix}_r2"
                
                if r2_col in results_df.columns:
                    best_idx = results_df[r2_col].idxmax()
                    best_config = results_df.loc[best_idx]
                    best_overall_models[model_prefix] = (best_config[r2_col], best_config)
            
            if best_overall_models:
                # Find the best model across all types
                best_model_type = max(best_overall_models.items(), key=lambda x: x[1][0])[0]
                best_r2, best_config = best_overall_models[best_model_type]
                
                f.write(f"Best Model Overall: {best_model_type.replace('_', ' ').title()}\n")
                f.write(f"Configuration:\n")
                f.write(f"  Date Range: {best_config['date_range']}\n")
                f.write(f"  Flood Weight Factor: {best_config['flood_weight_factor']}\n")
                f.write(f"  Data File Option: {best_config['data_file_option']}\n")
                f.write(f"  Base Features: {best_config['base_features']}\n\n")
                
                f.write(f"Performance Metrics:\n")
                f.write(f"  Overall R²: {best_config[f'{best_model_type}_r2']:.4f}\n")
                f.write(f"  Overall RMSE: {best_config[f'{best_model_type}_rmse']:.4f}\n\n")
        
        f.write("DETAILED RECOMMENDATIONS BY MODEL TYPE\n\n")
        
        # Add detailed recommendations for each model type
        for model_prefix in ['linear_regression', 'random_forest', 'xgboost']:
            f.write(f"{model_prefix.replace('_', ' ').title()}:\n")
            
            # Best for flood prediction (if available)
            flood_r2_col = f"{model_prefix}_flood_r2"
            if has_valid_flood_data and flood_r2_col in results_df.columns and not results_df[flood_r2_col].isna().all():
                valid_flood_df = results_df[~results_df[flood_r2_col].isna()]
                
                if not valid_flood_df.empty:
                    best_idx = valid_flood_df[flood_r2_col].idxmax()
                    best_config = valid_flood_df.loc[best_idx]
                    
                    f.write(f"  Best for Flood Prediction:\n")
                    f.write(f"    Configuration: {best_config['date_range']}, Weight={best_config['flood_weight_factor']}, Features={best_config['base_features']}\n")
                    f.write(f"    Flood R²: {best_config[flood_r2_col]:.4f}\n")
                    f.write(f"    Overall R²: {best_config[f'{model_prefix}_r2']:.4f}\n")
            
            # Best overall
            r2_col = f"{model_prefix}_r2"
            if r2_col in results_df.columns:
                best_idx = results_df[r2_col].idxmax()
                best_config = results_df.loc[best_idx]
                
                f.write(f"  Best Overall:\n")
                f.write(f"    Configuration: {best_config['date_range']}, Weight={best_config['flood_weight_factor']}")
                f.write(f", Features={best_config['base_features']}\n")
                f.write(f"    Overall R²: {best_config[r2_col]:.4f}\n")
                
                if flood_r2_col in best_config and not pd.isna(best_config[flood_r2_col]):
                    f.write(f"    Flood R²: {best_config[flood_r2_col]:.4f}\n")
                else:
                    f.write(f"    Flood R²: No flood data available\n")
            
            f.write("\n")
    
    print(f"\nDetailed recommendations saved to {recommendation_file}")
    
    # Return the metrics that are present in the results
    return metrics_present + flood_metrics_present + weighted_metrics_present

def evaluate_flood_performance(results_df, metrics_present, top_n=5):
    """
    Evaluate flood performance for all models and return enhanced results.
    
    Args:
        results_df: DataFrame of experiment results
        metrics_present: List of metrics present in the results
        top_n: Number of top configurations to evaluate for each model (not used in new implementation)
        
    Returns:
        DataFrame with enhanced results including flood metrics
    """
    print("\n=== Evaluating Flood Performance ===")
    
    # Get the flood metrics evaluation script path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_results_dir = os.path.join(base_dir, "model_results")
    
    # Check if we have prediction files to evaluate
    prediction_files = {
        "linear_regression": os.path.join(model_results_dir, "linear_regression_predictions.csv"),
        "random_forest": os.path.join(model_results_dir, "random_forest_predictions.csv"),
        "xgboost": os.path.join(model_results_dir, "xgboost_predictions.csv")
    }
    
    missing_files = [model for model, file_path in prediction_files.items() 
                    if not os.path.exists(file_path)]
    
    if missing_files:
        print(f"Warning: Missing prediction files for: {', '.join(missing_files)}")
        print("Running a single experiment to generate prediction files...")
        
        # Use the best configuration from results_df
        best_metric = None
        best_value = -float('inf')
        
        for metric in metrics_present:
            if metric in results_df.columns and not results_df[metric].isna().all():
                max_value = results_df[metric].max()
                if max_value > best_value:
                    best_value = max_value
                    best_metric = metric
        
        if best_metric:
            best_idx = results_df[best_metric].idxmax()
            config = results_df.loc[best_idx]
            
            # Update the configuration file with this configuration
            update_config_file({
                "GENERATE_DATA": False,
                "WEIGHT_FLOOD_EVENTS": True,
                "FLOOD_WEIGHT_FACTOR": config['flood_weight_factor'],
                "FLOOD_THRESHOLD": 1.7,
                "USE_TIDE_POLYNOMIALS": False,
                "USE_CROSS_VALIDATION": False,
                "DATE_RANGE": config['date_range'],
                "CUSTOM_START_DATE": "1980-01-01",
                "CUSTOM_END_DATE": "2023-12-31",
                "USE_FEATURE_SELECTION": True,
                "BASE_FEATURES": config['base_features'],
                "MIN_R2_IMPROVEMENT": 0.01,
                "RUN_TPOT": False,
                "SAVE_MODELS_FOR_INFERENCE": True,  # Enable saving models
                "DATA_FILE_OPTION": config['data_file_option']
            })
            
            # Run the ML pipeline
            run_ml_pipeline(logging_output=LOGGING_OUTPUT)
    
    # Now evaluate the flood metrics using the existing prediction files
    print("\nCalculating flood-specific metrics for all models...")
    
    # Import functions from evaluate_flood_metrics.py
    sys.path.insert(0, base_dir)
    try:
        from evaluate_flood_metrics import load_model_predictions, evaluate_flood_metrics, evaluate_non_flood_metrics, calculate_weighted_score
        
        # Load predictions for all models
        predictions = load_model_predictions(model_results_dir)
        
        if not predictions:
            print("No prediction files found. Please run the ML pipeline first.")
            return None
        
        # Calculate metrics for each model
        all_metrics = []
        flood_threshold = 1.7
        
        for model, pred_df in predictions.items():
            if 'actual_waterlevel' not in pred_df.columns or 'predicted_waterlevel' not in pred_df.columns:
                print(f"Warning: Missing required columns in {model} predictions")
                continue
                
            y_true = pred_df['actual_waterlevel'].values
            y_pred = pred_df['predicted_waterlevel'].values
            
            # Calculate overall metrics
            overall_mse = mean_squared_error(y_true, y_pred)
            overall_rmse = np.sqrt(overall_mse)
            overall_mae = mean_absolute_error(y_true, y_pred)
            overall_r2 = r2_score(y_true, y_pred)
            
            # Calculate flood-specific metrics
            flood_metrics = evaluate_flood_metrics(y_true, y_pred, flood_threshold)
            
            # Calculate non-flood metrics
            non_flood_metrics = evaluate_non_flood_metrics(y_true, y_pred, flood_threshold)
            
            # Calculate weighted score with higher weight for flood metrics
            weighted_score = calculate_weighted_score(flood_metrics, non_flood_metrics, FLOOD_WEIGHT)
            
            # Find the configuration that was used for this model
            # We need to match the model name to the metric name in results_df
            model_metric = None
            for metric in metrics_present:
                if model in metric:
                    model_metric = metric
                    break
            
            if model_metric and model_metric in results_df.columns:
                # Find the row with the highest value for this model
                best_idx = results_df[model_metric].idxmax()
                config = results_df.loc[best_idx]
                
                # Combine all metrics with configuration
                model_metrics = {
                    "model": model,
                    "date_range": config['date_range'],
                    "flood_weight_factor": config['flood_weight_factor'],
                    "data_file_option": config['data_file_option'],
                    "base_features": config['base_features'],
                    "overall_mse": overall_mse,
                    "overall_rmse": overall_rmse,
                    "overall_mae": overall_mae,
                    "overall_r2": overall_r2,
                    **flood_metrics,
                    **non_flood_metrics,
                    **weighted_score
                }
                
                all_metrics.append(model_metrics)
        
        # Create DataFrame with all metrics
        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)
            
            # Save metrics to CSV
            results_dir = os.path.join(base_dir, "experiment_results")
            os.makedirs(results_dir, exist_ok=True)
            metrics_file = os.path.join(results_dir, "flood_metrics_summary.csv")
            metrics_df.to_csv(metrics_file, index=False)
            print(f"Saved flood metrics to {metrics_file}")
            
            # Print summary
            print("\n=== Flood Metrics Summary ===")
            
            # Count models with flood data
            models_with_flood_data = sum(1 for _, row in metrics_df.iterrows() if row['num_flood_days'] > 0)
            total_models = len(metrics_df)
            
            print(f"\nModels with flood data: {models_with_flood_data} out of {total_models} ({models_with_flood_data/total_models*100:.1f}%)")
            
            # Format the results for display (with flood metrics)
            for _, row in metrics_df.iterrows():
                model = row['model'].replace("_", " ").title()
                print(f"\n{model}:")
                print(f"  Overall RMSE:   {row['overall_rmse']:.4f} m")
                print(f"  Overall R²:      {row['overall_r2']:.4f}")
                print(f"  Normal RMSE:    {row['non_flood_rmse']:.4f} m ({row['num_non_flood_days']} days)")
                print(f"  Normal R²:       {row['non_flood_r2']:.4f}")
                
                # Show flood metrics (even if NaN)
                print(f"  Flood RMSE:     {row['flood_rmse']} m ({row['num_flood_days']} days)")
                print(f"  Flood R²:        {row['flood_r2']}")
                print(f"  Flood Detection: {row['flood_detection_rate']*100 if not pd.isna(row['flood_detection_rate']) else 'nan'}%")
                print(f"  False Alarms:    {row['flood_false_alarm_rate']*100 if not pd.isna(row['flood_false_alarm_rate']) else 'nan'}%")
                print(f"  Weighted RMSE:  {row['weighted_rmse']} m")
                print(f"  Weighted R²:     {row['weighted_r2']}")
            
            # Only show best model configurations if we have models with flood data
            if models_with_flood_data > 0:
                print("\n=== Best Model Configurations Based on Flood Performance ===")
                
                # Filter to only include models with flood data
                flood_metrics_df = metrics_df[metrics_df['num_flood_days'] > 0].copy()
                
                # Find best model based on flood R²
                if not flood_metrics_df.empty:
                    best_flood_r2_idx = flood_metrics_df['flood_r2'].idxmax()
                    best_flood_r2 = flood_metrics_df.loc[best_flood_r2_idx]
                    
                    print(f"\nBest Flood R² Model:")
                    print(f"  Model: {best_flood_r2['model'].replace('_', ' ').title()}")
                    print(f"  Configuration: {best_flood_r2['date_range']}, Weight={best_flood_r2['flood_weight_factor']}")
                    print(f"  Base Features: {best_flood_r2['base_features']}")
                    print(f"  Flood R²: {best_flood_r2['flood_r2']:.4f}")
                    print(f"  Flood RMSE: {best_flood_r2['flood_rmse']:.4f} m")
                    print(f"  Flood Detection Rate: {best_flood_r2['flood_detection_rate']*100:.1f}%")
                    print(f"  Overall R²: {best_flood_r2['overall_r2']:.4f}")
                
                # Save recommendation with flood-specific metrics
                recommendation_file = os.path.join(results_dir, "model_recommendation.txt")
                with open(recommendation_file, 'w') as f:
                    f.write("=== BRISBANE RIVER FLOOD PREDICTION MODEL RECOMMENDATION ===\n\n")
                    
                    if not flood_metrics_df.empty:
                        f.write(f"Best Model for Flood Prediction: {best_flood_r2['model'].replace('_', ' ').title()}\n")
                        f.write(f"Configuration: {best_flood_r2['date_range']}, Weight={best_flood_r2['flood_weight_factor']}\n")
                        f.write(f"Base Features: {best_flood_r2['base_features']}\n\n")
                        f.write(f"Flood R²: {best_flood_r2['flood_r2']:.4f}\n")
                        f.write(f"Flood RMSE: {best_flood_r2['flood_rmse']:.4f} m\n")
                        f.write(f"Flood Detection Rate: {best_flood_r2['flood_detection_rate']*100:.1f}%\n")
                        f.write(f"Overall R²: {best_flood_r2['overall_r2']:.4f}\n")
                    else:
                        f.write("No models with flood data available for recommendation.\n")
            else:
                print("\n=== No Models with Flood Data Available ===")
                print("Cannot determine best model for flood prediction.")
                print("All models were evaluated only on normal (non-flood) conditions.")
                print("For flood prediction, models must be evaluated on flood events.")
                print("\nConsider:")
                print("1. Using a test dataset that includes flood events")
                print("2. Implementing time-based validation with known flood periods")
                print("3. Testing specifically on historical flood events (2011, 2013, 2022)")
                
                # Save recommendation with appropriate warning
                recommendation_file = os.path.join(results_dir, "model_recommendation.txt")
                with open(recommendation_file, 'w') as f:
                    f.write("=== BRISBANE RIVER FLOOD PREDICTION MODEL RECOMMENDATION ===\n\n")
                    f.write("⚠️ WARNING: No flood events in test data. Cannot recommend a model for flood prediction.\n\n")
                    f.write("All models were evaluated only on normal (non-flood) conditions.\n")
                    f.write("For flood prediction, models must be evaluated on flood events.\n\n")
                    f.write("Consider:\n")
                    f.write("1. Using a test dataset that includes flood events\n")
                    f.write("2. Implementing time-based validation with known flood periods\n")
                    f.write("3. Testing specifically on historical flood events (2011, 2013, 2022)\n")
        else:
            # If we don't have any models with flood data, return None
            return None
        
        # Return the enhanced results
        return metrics_df
        
    except ImportError as e:
        print(f"Error importing from evaluate_flood_metrics.py: {e}")
        print("Please ensure the evaluate_flood_metrics.py script is available.")
    except Exception as e:
        print(f"Error evaluating flood metrics: {e}")
    
    print("\nFlood performance evaluation complete!")
    return None

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run Brisbane River flood prediction experiments')
    parser.add_argument('--test', action='store_true', help='Run in test mode with fewer experiments')
    parser.add_argument('--clean', action='store_true', help='Clean previous experiment results before running')
    parser.add_argument('--logging', choices=['normal', 'detailed'], default='normal',
                      help='Output verbosity level: normal (default) or detailed')
    args = parser.parse_args()
    
    # Set logging output level
    logging_output = args.logging
    print(f"Logging output level: {logging_output}")
    
    # Clean previous results if requested
    if args.clean:
        clean_previous_results()
    
    # Run experiments - use command line argument to override global TEST_MODE
    test_mode = args.test if args.test else TEST_MODE
    print(f"Running in {'TEST' if test_mode else 'FULL'} mode")
    
    # Run experiments only once
    run_experiments(test_mode=test_mode, logging_output=logging_output)
    
    # Exit after running experiments
    print("Script execution complete.")
    sys.exit(0)
