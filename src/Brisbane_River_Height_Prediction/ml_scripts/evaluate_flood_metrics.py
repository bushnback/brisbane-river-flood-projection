#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Flood Metrics Evaluation

This script evaluates model performance specifically on flood events.
It calculates specialized metrics to determine which models perform best
during actual flood periods, which is more important than overall performance.

Key features:
1. Separates evaluation for flood vs. non-flood events
2. Calculates flood-specific metrics (RMSE, detection rate, etc.)
3. Creates a weighted score that prioritizes flood prediction
4. Configurable to balance between flood and normal accuracy
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import argparse
import joblib

# Define flood categories based on Bureau of Meteorology (BOM) classifications
FLOOD_CATEGORIES = {
    'No Flooding': (0, 1.7),
    'Minor Flooding': (1.7, 2.6),
    'Moderate Flooding': (2.6, 3.5),
    'Major Flooding': (3.5, float('inf'))
}

def get_flood_category(height):
    """Get the flood category for a given water level height."""
    for category, (min_height, max_height) in FLOOD_CATEGORIES.items():
        if min_height <= height < max_height:
            return category
    return 'Unknown'

def load_model_predictions(model_results_dir):
    """
    Load model predictions from the model_results directory.
    
    Args:
        model_results_dir: Directory containing model prediction files
        
    Returns:
        Dictionary of model predictions
    """
    prediction_files = {
        "linear_regression": os.path.join(model_results_dir, "linear_regression_predictions.csv"),
        "random_forest": os.path.join(model_results_dir, "random_forest_predictions.csv"),
        "xgboost": os.path.join(model_results_dir, "xgboost_predictions.csv"),
        "tpot": os.path.join(model_results_dir, "tpot_predictions.csv")
    }
    
    predictions = {}
    for model, file_path in prediction_files.items():
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, parse_dates=['Date'])
            
            # Standardize column names (handle case differences)
            df.columns = [col.lower() for col in df.columns]
            if 'actual' in df.columns:
                df = df.rename(columns={'actual': 'actual_waterlevel'})
            if 'predicted' in df.columns:
                df = df.rename(columns={'predicted': 'predicted_waterlevel'})
                
            predictions[model] = df
            print(f"Loaded predictions for {model}: {len(df)} records")
    
    return predictions

def evaluate_flood_metrics(y_true, y_pred, flood_threshold=1.7):
    """
    Evaluate model performance specifically on flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of flood-specific metrics
    """
    # Create a mask for flood events
    flood_mask = y_true >= flood_threshold
    
    # If no flood events in the data, return empty metrics
    if not flood_mask.any():
        return {
            "flood_mse": float('nan'),
            "flood_rmse": float('nan'),
            "flood_mae": float('nan'),
            "flood_r2": float('nan'),
            "flood_detection_rate": float('nan'),
            "flood_false_alarm_rate": float('nan'),
            "flood_category_accuracy": float('nan'),
            "num_flood_days": 0
        }
    
    # Extract flood events
    flood_true = y_true[flood_mask]
    flood_pred = y_pred[flood_mask]
    
    # Calculate basic metrics for flood events
    flood_mse = mean_squared_error(flood_true, flood_pred)
    flood_rmse = np.sqrt(flood_mse)
    flood_mae = mean_absolute_error(flood_true, flood_pred)
    
    # Calculate R² for flood events
    # Note: R² can be negative if the model performs worse than a horizontal line
    flood_r2 = r2_score(flood_true, flood_pred)
    
    # Calculate flood detection rate (binary classification metrics)
    pred_flood_mask = y_pred >= flood_threshold
    true_positives = np.sum(flood_mask & pred_flood_mask)
    false_negatives = np.sum(flood_mask & ~pred_flood_mask)
    false_positives = np.sum(~flood_mask & pred_flood_mask)
    
    flood_detection_rate = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    flood_false_alarm_rate = false_positives / (false_positives + true_positives) if (false_positives + true_positives) > 0 else 0
    
    # Calculate flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true[flood_mask]]
    pred_categories = [get_flood_category(h) for h in y_pred[flood_mask]]
    flood_category_accuracy = np.mean(np.array(true_categories) == np.array(pred_categories))
    
    # Count number of flood days
    num_flood_days = np.sum(flood_mask)
    
    # Return metrics
    return {
        "flood_mse": flood_mse,
        "flood_rmse": flood_rmse,
        "flood_mae": flood_mae,
        "flood_r2": flood_r2,
        "flood_detection_rate": flood_detection_rate,
        "flood_false_alarm_rate": flood_false_alarm_rate,
        "flood_category_accuracy": flood_category_accuracy,
        "num_flood_days": num_flood_days
    }

def evaluate_non_flood_metrics(y_true, y_pred, flood_threshold=1.7):
    """
    Calculate metrics for non-flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of non-flood metrics
    """
    # Create a mask for non-flood events
    non_flood_mask = y_true < flood_threshold
    
    # If no non-flood events in the data, return empty metrics
    if not non_flood_mask.any():
        return {
            "non_flood_mse": float('nan'),
            "non_flood_rmse": float('nan'),
            "non_flood_mae": float('nan'),
            "non_flood_r2": float('nan'),
            "non_flood_category_accuracy": float('nan'),
            "num_non_flood_days": 0
        }
    
    # Extract non-flood events
    non_flood_true = y_true[non_flood_mask]
    non_flood_pred = y_pred[non_flood_mask]
    
    # Calculate basic metrics for non-flood events
    non_flood_mse = mean_squared_error(non_flood_true, non_flood_pred)
    non_flood_rmse = np.sqrt(non_flood_mse)
    non_flood_mae = mean_absolute_error(non_flood_true, non_flood_pred)
    
    # Calculate R² for non-flood events
    non_flood_r2 = r2_score(non_flood_true, non_flood_pred)
    
    # Calculate non-flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true[non_flood_mask]]
    pred_categories = [get_flood_category(h) for h in y_pred[non_flood_mask]]
    non_flood_category_accuracy = np.mean(np.array(true_categories) == np.array(pred_categories))
    
    # Count number of non-flood days
    num_non_flood_days = np.sum(non_flood_mask)
    
    # Return metrics
    return {
        "non_flood_mse": non_flood_mse,
        "non_flood_rmse": non_flood_rmse,
        "non_flood_mae": non_flood_mae,
        "non_flood_r2": non_flood_r2,
        "non_flood_category_accuracy": non_flood_category_accuracy,
        "num_non_flood_days": num_non_flood_days
    }

def calculate_weighted_score(flood_metrics, non_flood_metrics, flood_weight=0.7):
    """
    Calculate a weighted score that balances flood and non-flood performance.
    
    Args:
        flood_metrics: Dictionary of flood metrics
        non_flood_metrics: Dictionary of non-flood metrics
        flood_weight: Weight to give to flood metrics (0-1)
        
    Returns:
        Dictionary with weighted scores
    """
    # Check if we have valid metrics
    if (np.isnan(flood_metrics["flood_rmse"]) or 
        np.isnan(non_flood_metrics["non_flood_rmse"])):
        return {
            "weighted_mse": float('nan'),
            "weighted_rmse": float('nan'),
            "weighted_mae": float('nan'),
            "weighted_r2": float('nan'),
            "overall_category_accuracy": float('nan')
        }
    
    # Calculate weighted metrics
    weighted_mse = (flood_metrics["flood_mse"] * flood_weight) + (non_flood_metrics["non_flood_mse"] * (1 - flood_weight))
    weighted_rmse = (flood_metrics["flood_rmse"] * flood_weight) + (non_flood_metrics["non_flood_rmse"] * (1 - flood_weight))
    weighted_mae = (flood_metrics["flood_mae"] * flood_weight) + (non_flood_metrics["non_flood_mae"] * (1 - flood_weight))
    
    # For R², we need to be careful because it can be negative
    # We'll use a weighted average if both are positive, otherwise use the minimum
    if flood_metrics["flood_r2"] > 0 and non_flood_metrics["non_flood_r2"] > 0:
        weighted_r2 = (flood_metrics["flood_r2"] * flood_weight) + (non_flood_metrics["non_flood_r2"] * (1 - flood_weight))
    else:
        weighted_r2 = min(flood_metrics["flood_r2"], non_flood_metrics["non_flood_r2"])
    
    # Calculate overall category accuracy (weighted by number of days)
    flood_days = flood_metrics["num_flood_days"]
    non_flood_days = non_flood_metrics["num_non_flood_days"]
    total_days = flood_days + non_flood_days
    
    if total_days > 0:
        overall_category_accuracy = (
            (flood_metrics["flood_category_accuracy"] * flood_days) + 
            (non_flood_metrics["non_flood_category_accuracy"] * non_flood_days)
        ) / total_days
    else:
        overall_category_accuracy = float('nan')
    
    return {
        "weighted_mse": weighted_mse,
        "weighted_rmse": weighted_rmse,
        "weighted_mae": weighted_mae,
        "weighted_r2": weighted_r2,
        "overall_category_accuracy": overall_category_accuracy
    }

def create_visualizations(predictions, metrics_df, output_dir):
    """
    Create visualizations to help understand model performance.
    
    Args:
        predictions: Dictionary of model predictions
        metrics_df: DataFrame with evaluation metrics
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Bar chart of RMSE by model and condition
    plt.figure(figsize=(12, 6))
    models = metrics_df['model'].tolist()
    x = np.arange(len(models))
    width = 0.25
    
    plt.bar(x - width, metrics_df['non_flood_rmse'], width, label='Normal Conditions')
    plt.bar(x, metrics_df['flood_rmse'], width, label='Flood Events')
    plt.bar(x + width, metrics_df['weighted_rmse'], width, label='Weighted Score')
    
    plt.xlabel('Model')
    plt.ylabel('RMSE (meters)')
    plt.title('Height Prediction Error by Model and Condition')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(os.path.join(output_dir, 'rmse_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Bar chart of R² by model and condition
    plt.figure(figsize=(12, 6))
    
    plt.bar(x - width, metrics_df['non_flood_r2'], width, label='Normal Conditions')
    plt.bar(x, metrics_df['flood_r2'], width, label='Flood Events')
    plt.bar(x + width, metrics_df['weighted_r2'], width, label='Weighted Score')
    
    plt.xlabel('Model')
    plt.ylabel('R² Score')
    plt.title('R² Score by Model and Condition')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(os.path.join(output_dir, 'r2_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Bar chart of flood detection metrics
    plt.figure(figsize=(12, 6))
    
    plt.bar(x - width, metrics_df['flood_detection_rate'] * 100, width, label='Detection Rate (%)')
    plt.bar(x, metrics_df['flood_false_alarm_rate'] * 100, width, label='False Alarm Rate (%)')
    plt.bar(x + width, metrics_df['flood_category_accuracy'] * 100, width, label='Category Accuracy (%)')
    
    plt.xlabel('Model')
    plt.ylabel('Percentage (%)')
    plt.title('Flood Prediction Performance by Model')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(os.path.join(output_dir, 'flood_detection_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Scatter plots for each model
    for model, df in predictions.items():
        if 'actual_waterlevel' not in df.columns or 'predicted_waterlevel' not in df.columns:
            continue
        
        plt.figure(figsize=(10, 8))
        
        # Get actual and predicted values
        actual = df['actual_waterlevel'].values
        predicted = df['predicted_waterlevel'].values
        
        # Create masks for flood and normal conditions
        flood_mask = actual >= 1.7
        normal_mask = actual < 1.7
        
        # Plot normal conditions
        plt.scatter(actual[normal_mask], predicted[normal_mask], 
                   alpha=0.5, label='Normal Conditions', color='blue')
        
        # Plot flood events
        plt.scatter(actual[flood_mask], predicted[flood_mask], 
                   alpha=0.7, label='Flood Events', color='red')
        
        # Add perfect prediction line
        max_val = max(actual.max(), predicted.max()) + 0.5
        plt.plot([0, max_val], [0, max_val], 'k--', label='Perfect Prediction')
        
        # Add flood threshold line
        plt.axhline(y=1.7, color='orange', linestyle='-', alpha=0.5, label='Flood Threshold (1.7m)')
        plt.axvline(x=1.7, color='orange', linestyle='-', alpha=0.5)
        
        plt.xlabel('Actual Water Level (m)')
        plt.ylabel('Predicted Water Level (m)')
        plt.title(f'{model.replace("_", " ").title()} - Actual vs. Predicted Height')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        plt.savefig(os.path.join(output_dir, f'{model}_scatter.png'), dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main function to evaluate flood metrics."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Evaluate flood-specific metrics for Brisbane River prediction models')
    parser.add_argument('--flood_threshold', type=float, default=1.7, help='Threshold for defining a flood event (in meters)')
    parser.add_argument('--flood_weight', type=float, default=0.7, help='Weight to give flood metrics in the weighted score (0-1)')
    parser.add_argument('--prioritize_r2', action='store_true', help='If set, prioritize R² score over RMSE for model ranking')
    args = parser.parse_args()
    
    print("=== Brisbane River Flood Metrics Evaluation ===")
    print(f"Flood threshold: {args.flood_threshold} meters")
    print(f"Flood weight: {args.flood_weight * 100:.0f}%")
    print(f"Prioritize metric: {'R²' if args.prioritize_r2 else 'RMSE'}")
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_results_dir = os.path.join(base_dir, "ml_scripts", "model_results")
    output_dir = os.path.join(base_dir, "ml_scripts", "flood_metrics")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model predictions
    predictions = load_model_predictions(model_results_dir)
    
    if not predictions:
        print("No model predictions found. Please run the ML pipeline first.")
        return
    
    # Evaluate metrics for each model
    all_metrics = []
    
    for model, df in predictions.items():
        if 'actual_waterlevel' not in df.columns or 'predicted_waterlevel' not in df.columns:
            print(f"Warning: Missing required columns in {model} predictions")
            continue
        
        # Get actual and predicted values
        y_true = df['actual_waterlevel'].values
        y_pred = df['predicted_waterlevel'].values
        
        # Calculate overall metrics
        overall_mse = mean_squared_error(y_true, y_pred)
        overall_rmse = np.sqrt(overall_mse)
        overall_mae = mean_absolute_error(y_true, y_pred)
        overall_r2 = r2_score(y_true, y_pred)
        
        # Calculate flood-specific metrics
        flood_metrics = evaluate_flood_metrics(y_true, y_pred, args.flood_threshold)
        
        # Calculate non-flood metrics
        non_flood_metrics = evaluate_non_flood_metrics(y_true, y_pred, args.flood_threshold)
        
        # Calculate weighted score
        weighted_score = calculate_weighted_score(flood_metrics, non_flood_metrics, args.flood_weight)
        
        # Combine all metrics
        model_metrics = {
            "model": model,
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
    metrics_df = pd.DataFrame(all_metrics)
    
    # Save metrics to CSV
    metrics_file = os.path.join(output_dir, "flood_metrics.csv")
    metrics_df.to_csv(metrics_file, index=False)
    print(f"Saved flood metrics to {metrics_file}")
    
    # Create visualizations
    create_visualizations(predictions, metrics_df, output_dir)
    
    # Print summary
    print("\n=== Flood Metrics Summary ===")
    
    # Format the results for display
    for _, row in metrics_df.iterrows():
        model = row['model'].replace("_", " ").title()
        print(f"\n{model}:")
        print(f"  Overall RMSE:   {row['overall_rmse']:.4f} m")
        print(f"  Overall R²:      {row['overall_r2']:.4f}")
        print(f"  Normal RMSE:    {row['non_flood_rmse']:.4f} m ({row['num_non_flood_days']} days)")
        print(f"  Normal R²:       {row['non_flood_r2']:.4f}")
        print(f"  Flood RMSE:     {row['flood_rmse']:.4f} m ({row['num_flood_days']} days)")
        print(f"  Flood R²:        {row['flood_r2']:.4f}")
        print(f"  Flood Detection: {row['flood_detection_rate']*100:.1f}%")
        print(f"  False Alarms:    {row['flood_false_alarm_rate']*100:.1f}%")
        print(f"  Weighted RMSE:  {row['weighted_rmse']:.4f} m")
        print(f"  Weighted R²:     {row['weighted_r2']:.4f}")
    
    # Find best models based on different criteria
    if not metrics_df.empty:
        # Determine which metric to prioritize
        if args.prioritize_r2:
            best_overall = metrics_df.loc[metrics_df['overall_r2'].idxmax()]
            best_normal = metrics_df.loc[metrics_df['non_flood_r2'].idxmax()]
            best_flood = metrics_df.loc[metrics_df['flood_r2'].idxmax()]
            best_weighted = metrics_df.loc[metrics_df['weighted_r2'].idxmax()]
            metric_name = "R²"
            best_overall_value = best_overall['overall_r2']
            best_normal_value = best_normal['non_flood_r2']
            best_flood_value = best_flood['flood_r2']
            best_weighted_value = best_weighted['weighted_r2']
        else:
            best_overall = metrics_df.loc[metrics_df['overall_rmse'].idxmin()]
            best_normal = metrics_df.loc[metrics_df['non_flood_rmse'].idxmin()]
            best_flood = metrics_df.loc[metrics_df['flood_rmse'].idxmin()]
            best_weighted = metrics_df.loc[metrics_df['weighted_rmse'].idxmin()]
            metric_name = "RMSE"
            best_overall_value = best_overall['overall_rmse']
            best_normal_value = best_normal['non_flood_rmse']
            best_flood_value = best_flood['flood_rmse']
            best_weighted_value = best_weighted['weighted_rmse']
        
        print("\n=== Best Models ===")
        print(f"  Best Overall:  {best_overall['model'].replace('_', ' ').title()} ({metric_name}: {best_overall_value:.4f})")
        print(f"  Best Normal:   {best_normal['model'].replace('_', ' ').title()} ({metric_name}: {best_normal_value:.4f})")
        print(f"  Best Flood:    {best_flood['model'].replace('_', ' ').title()} ({metric_name}: {best_flood_value:.4f})")
        print(f"  Best Weighted: {best_weighted['model'].replace('_', ' ').title()} ({metric_name}: {best_weighted_value:.4f})")
        
        # Recommendation
        print(f"\nRecommendation: Use {best_weighted['model'].replace('_', ' ').title()} for the best balance of flood and normal prediction accuracy.")
    
    print("\nFlood metrics evaluation complete!")

if __name__ == "__main__":
    main()
