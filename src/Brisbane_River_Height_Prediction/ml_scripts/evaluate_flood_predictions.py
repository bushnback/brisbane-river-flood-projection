#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Flood Event Evaluation

This script evaluates model performance specifically on flood events.
It calculates specialized metrics to determine which models perform best
during actual flood periods, which is more important than overall performance.

Key features:
1. Focuses on specific historical flood events
2. Calculates flood-specific metrics
3. Compares models based on flood prediction accuracy
4. Evaluates flood category prediction accuracy
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from datetime import datetime, timedelta
import glob
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Define flood categories based on Bureau of Meteorology (BOM) classifications
FLOOD_CATEGORIES = {
    'No Flooding': (0, 1.7),
    'Minor Flooding': (1.7, 2.6),
    'Moderate Flooding': (2.6, 3.5),
    'Major Flooding': (3.5, float('inf'))
}

# Define key historical flood events to focus on
HISTORICAL_FLOODS = [
    {
        'name': '2011 Brisbane Flood',
        'start_date': '2011-01-10',
        'end_date': '2011-01-15',
        'peak_height': 4.46,  # meters
        'category': 'Major Flooding'
    },
    {
        'name': '2013 ex-TC Oswald',
        'start_date': '2013-01-27',
        'end_date': '2013-01-29',
        'peak_height': 2.3,  # meters
        'category': 'Minor Flooding'
    },
    {
        'name': '2022 February Floods',
        'start_date': '2022-02-25',
        'end_date': '2022-03-01',
        'peak_height': 3.85,  # meters
        'category': 'Major Flooding'
    }
]

def get_flood_category(height):
    """
    Determine the flood category based on water height.
    
    Args:
        height: Water height in meters
        
    Returns:
        Flood category string
    """
    for category, (min_height, max_height) in FLOOD_CATEGORIES.items():
        if min_height <= height < max_height:
            return category
    return 'Unknown'

def calculate_flood_metrics(y_true, y_pred, dates=None, threshold=1.7):
    """
    Calculate specialized metrics for flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions (optional)
        threshold: Flood threshold in meters (default: 1.7m, BOM minor flooding threshold)
        
    Returns:
        Dictionary of flood-specific metrics
    """
    # Create flood masks
    true_flood_mask = y_true >= threshold
    pred_flood_mask = y_pred >= threshold
    
    # Calculate basic metrics
    flood_mse = np.mean((y_true[true_flood_mask] - y_pred[true_flood_mask])**2) if np.any(true_flood_mask) else np.nan
    flood_rmse = np.sqrt(flood_mse) if not np.isnan(flood_mse) else np.nan
    flood_mae = np.mean(np.abs(y_true[true_flood_mask] - y_pred[true_flood_mask])) if np.any(true_flood_mask) else np.nan
    
    # Calculate peak error
    if np.any(true_flood_mask):
        true_peak_idx = np.argmax(y_true[true_flood_mask])
        true_peak = y_true[true_flood_mask][true_peak_idx]
        pred_peak = y_pred[true_flood_mask][true_peak_idx]
        peak_error = abs(true_peak - pred_peak)
    else:
        peak_error = np.nan
    
    # Calculate flood detection metrics
    true_positives = np.sum(true_flood_mask & pred_flood_mask)
    false_positives = np.sum((~true_flood_mask) & pred_flood_mask)
    false_negatives = np.sum(true_flood_mask & (~pred_flood_mask))
    true_negatives = np.sum((~true_flood_mask) & (~pred_flood_mask))
    
    # Calculate flood detection rates
    total_samples = len(y_true)
    flood_detection_rate = true_positives / np.sum(true_flood_mask) if np.sum(true_flood_mask) > 0 else np.nan
    false_alarm_rate = false_positives / np.sum(pred_flood_mask) if np.sum(pred_flood_mask) > 0 else np.nan
    
    # Calculate category prediction accuracy
    true_categories = [get_flood_category(h) for h in y_true]
    pred_categories = [get_flood_category(h) for h in y_pred]
    category_accuracy = np.mean(np.array(true_categories) == np.array(pred_categories))
    
    # Calculate category-specific accuracy
    category_metrics = {}
    for category in set(true_categories):
        category_mask = np.array(true_categories) == category
        if np.sum(category_mask) > 0:
            category_metrics[category] = {
                'count': np.sum(category_mask),
                'accuracy': np.mean(np.array(true_categories)[category_mask] == np.array(pred_categories)[category_mask]),
                'mse': np.mean((y_true[category_mask] - y_pred[category_mask])**2),
                'mae': np.mean(np.abs(y_true[category_mask] - y_pred[category_mask]))
            }
    
    # Compile all metrics
    metrics = {
        'flood_mse': flood_mse,
        'flood_rmse': flood_rmse,
        'flood_mae': flood_mae,
        'peak_error': peak_error,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'true_negatives': true_negatives,
        'flood_detection_rate': flood_detection_rate,
        'false_alarm_rate': false_alarm_rate,
        'category_accuracy': category_accuracy,
        'category_metrics': category_metrics,
        'flood_days': np.sum(true_flood_mask),
        'total_days': total_samples
    }
    
    return metrics

def calculate_non_flood_metrics(y_true, y_pred, dates=None, flood_threshold=1.7):
    """
    Calculate metrics for non-flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions (optional)
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of non-flood metrics
    """
    # Create a mask for non-flood events
    non_flood_mask = y_true < flood_threshold
    
    # If no non-flood events in the test data, return empty metrics
    if not non_flood_mask.any():
        print("No non-flood events found in the test data.")
        return {
            "non_flood_rmse": float('nan'),
            "non_flood_mae": float('nan'),
            "non_flood_category_accuracy": float('nan'),
            "non_flood_days": 0
        }
    
    # Extract non-flood events
    non_flood_true = y_true[non_flood_mask]
    non_flood_pred = y_pred[non_flood_mask]
    
    # Calculate basic metrics for non-flood events
    non_flood_mse = np.mean((non_flood_true - non_flood_pred)**2)
    non_flood_rmse = np.sqrt(non_flood_mse)
    non_flood_mae = np.mean(np.abs(non_flood_true - non_flood_pred))
    
    # Calculate non-flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true]
    pred_categories = [get_flood_category(h) for h in y_pred]
    non_flood_category_accuracy = np.mean(np.array(true_categories)[non_flood_mask] == np.array(pred_categories)[non_flood_mask])
    
    # Count number of non-flood days
    non_flood_days = np.sum(non_flood_mask)
    
    # Print summary
    print(f"\nNon-Flood Events Summary:")
    print(f"  Number of non-flood days: {non_flood_days}")
    print(f"  Non-flood RMSE: {non_flood_rmse:.4f}")
    print(f"  Non-flood MAE: {non_flood_mae:.4f}")
    print(f"  Non-flood category accuracy: {non_flood_category_accuracy:.2%}")
    
    # Return metrics
    return {
        "non_flood_rmse": non_flood_rmse,
        "non_flood_mae": non_flood_mae,
        "non_flood_category_accuracy": non_flood_category_accuracy,
        "non_flood_days": non_flood_days
    }

def evaluate_flood_events(y_true, y_pred, dates, flood_threshold=1.7):
    """
    Evaluate model performance specifically on flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of flood-specific metrics
    """
    # Create a mask for flood events
    flood_mask = y_true >= flood_threshold
    
    # If no flood events in the test data, return empty metrics
    if not flood_mask.any():
        print("No flood events found in the test data.")
        return {
            "flood_rmse": float('nan'),
            "flood_mae": float('nan'),
            "flood_detection_rate": float('nan'),
            "flood_false_alarm_rate": float('nan'),
            "flood_category_accuracy": float('nan'),
            "num_flood_days": 0
        }
    
    # Extract flood events
    flood_true = y_true[flood_mask]
    flood_pred = y_pred[flood_mask]
    flood_dates = dates[flood_mask]
    
    # Calculate basic metrics for flood events
    flood_rmse = np.sqrt(mean_squared_error(flood_true, flood_pred))
    flood_mae = mean_absolute_error(flood_true, flood_pred)
    
    # Calculate flood detection rate (binary classification metrics)
    pred_flood_mask = y_pred >= flood_threshold
    true_positives = np.sum(flood_mask & pred_flood_mask)
    false_negatives = np.sum(flood_mask & ~pred_flood_mask)
    false_positives = np.sum(~flood_mask & pred_flood_mask)
    
    flood_detection_rate = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    flood_false_alarm_rate = false_positives / (false_positives + true_positives) if (false_positives + true_positives) > 0 else 0
    
    # Calculate flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true]
    pred_categories = [get_flood_category(h) for h in y_pred]
    flood_category_accuracy = np.mean(np.array(true_categories)[flood_mask] == np.array(pred_categories)[flood_mask])
    
    # Count number of flood days
    num_flood_days = np.sum(flood_mask)
    
    # Print summary
    print(f"\nFlood Events Summary:")
    print(f"  Number of flood days: {num_flood_days}")
    print(f"  Flood RMSE: {flood_rmse:.4f}")
    print(f"  Flood MAE: {flood_mae:.4f}")
    print(f"  Flood detection rate: {flood_detection_rate:.2%}")
    print(f"  Flood false alarm rate: {flood_false_alarm_rate:.2%}")
    print(f"  Flood category accuracy: {flood_category_accuracy:.2%}")
    
    # Return metrics
    return {
        "flood_rmse": flood_rmse,
        "flood_mae": flood_mae,
        "flood_detection_rate": flood_detection_rate,
        "flood_false_alarm_rate": flood_false_alarm_rate,
        "flood_category_accuracy": flood_category_accuracy,
        "num_flood_days": num_flood_days
    }

def load_model_predictions(models_dir=None):
    """
    Load model predictions from CSV files.
    
    Args:
        models_dir: Directory containing model prediction files
        
    Returns:
        Dictionary with model names as keys and predictions as values
    """
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_results")
    else:
        # If a relative path is provided, make it absolute
        if not os.path.isabs(models_dir):
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), models_dir)
    
    print(f"Looking for prediction files in: {models_dir}")
    
    # Find all prediction CSV files
    prediction_files = glob.glob(os.path.join(models_dir, "*_predictions.csv"))
    
    if not prediction_files:
        print(f"No prediction files found in {models_dir}")
        # List all files in the directory for debugging
        if os.path.exists(models_dir):
            all_files = os.listdir(models_dir)
            print(f"Files in directory: {all_files}")
        else:
            print(f"Directory does not exist: {models_dir}")
        return None
    
    print(f"Found prediction files: {prediction_files}")
    
    # Dictionary to store all predictions
    all_predictions = {}
    
    # Load each prediction file
    for file_path in prediction_files:
        # Extract model name from file name
        file_name = os.path.basename(file_path)
        model_name = file_name.replace("_predictions.csv", "")
        
        # Load predictions
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded predictions for {model_name}")
            
            # Handle different column name formats (uppercase or lowercase)
            date_col = 'Date' if 'Date' in df.columns else 'date'
            actual_col = 'Actual' if 'Actual' in df.columns else 'actual'
            pred_col = 'Predicted' if 'Predicted' in df.columns else 'predicted'
            
            # Print columns for debugging
            print(f"Columns in {file_name}: {df.columns.tolist()}")
            
            # Store actual values and dates if not already stored
            if 'actual' not in all_predictions:
                all_predictions['actual'] = df[actual_col].values
                all_predictions['dates'] = pd.to_datetime(df[date_col]).values
            
            # Store model predictions
            all_predictions[model_name] = df[pred_col].values
            
        except Exception as e:
            print(f"Error loading predictions for {model_name}: {e}")
    
    return all_predictions

def main():
    """Main function to evaluate flood predictions."""
    print("=== Brisbane River Flood Event Evaluation ===\n")
    
    # Load model predictions
    print("Loading model predictions...")
    # Use absolute path to model_results directory
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "model_results"))
    print(f"Using absolute path: {models_dir}")
    
    # Directly check if the prediction files exist
    prediction_files = [
        os.path.join(models_dir, "linear_regression_predictions.csv"),
        os.path.join(models_dir, "random_forest_predictions.csv"),
        os.path.join(models_dir, "xgboost_predictions.csv")
    ]
    
    for file_path in prediction_files:
        if os.path.exists(file_path):
            print(f"Found: {file_path}")
        else:
            print(f"Missing: {file_path}")
    
    predictions = load_model_predictions(models_dir)
    
    if predictions is None:
        print("No prediction data available. Please run the ML pipeline first.")
        return
    
    # Create a directory for flood evaluation results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flood_evaluation_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Evaluate flood events in test data
    print("\nEvaluating flood events in test data...")
    
    # Dictionary to store results for each model
    flood_results = {}
    non_flood_results = {}
    comprehensive_results = {}
    
    # Get actual values and dates
    y_true = predictions['actual']
    dates = predictions['dates']
    
    # Process each model's predictions
    for model_name, y_pred in predictions.items():
        if model_name in ['actual', 'dates']:
            continue
            
        print(f"\n--- {model_name.replace('_', ' ').title()} ---")
        
        # Evaluate flood events
        flood_metrics = evaluate_flood_events(y_true, y_pred, dates)
        flood_results[model_name] = flood_metrics
        
        # Evaluate non-flood events
        non_flood_metrics = calculate_non_flood_metrics(y_true, y_pred, dates)
        non_flood_results[model_name] = non_flood_metrics
        
        # Create comprehensive comparison
        comprehensive_metrics = {
            "flood_rmse": flood_metrics["flood_rmse"],
            "flood_mae": flood_metrics["flood_mae"],
            "non_flood_rmse": non_flood_metrics["non_flood_rmse"],
            "non_flood_mae": non_flood_metrics["non_flood_mae"],
            "flood_detection_rate": flood_metrics["flood_detection_rate"],
            "flood_false_alarm_rate": flood_metrics["flood_false_alarm_rate"],
            "flood_category_accuracy": flood_metrics["flood_category_accuracy"],
            "non_flood_category_accuracy": non_flood_metrics["non_flood_category_accuracy"],
            "num_flood_days": flood_metrics["num_flood_days"],
            "num_non_flood_days": non_flood_metrics["non_flood_days"]
        }
        comprehensive_results[model_name] = comprehensive_metrics
    
    # Create summary tables
    print("\nCreating flood event summary...")
    
    # Create flood summary DataFrame
    flood_summary = pd.DataFrame(flood_results).T
    flood_summary.index.name = "Model"
    flood_summary.to_csv(os.path.join(results_dir, "flood_summary.csv"))
    
    # Create non-flood summary DataFrame
    non_flood_summary = pd.DataFrame(non_flood_results).T
    non_flood_summary.index.name = "Model"
    non_flood_summary.to_csv(os.path.join(results_dir, "non_flood_summary.csv"))
    
    # Create comprehensive summary DataFrame
    comprehensive_summary = pd.DataFrame(comprehensive_results).T
    comprehensive_summary.index.name = "Model"
    comprehensive_summary.to_csv(os.path.join(results_dir, "comprehensive_model_comparison.csv"))
    
    print("\nFlood event evaluation complete!")
    print(f"Results saved to {results_dir}")

if __name__ == "__main__":
    main()
