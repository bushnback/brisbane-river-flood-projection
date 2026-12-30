#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Height Accuracy Evaluation

This script evaluates model performance on river height prediction accuracy,
with separate analysis for normal conditions and flood events.

It prioritizes flood prediction accuracy while still considering normal conditions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import glob

def load_model_predictions():
    """Load model predictions from the model_results directory."""
    model_results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_results")
    
    prediction_files = {
        "linear_regression": os.path.join(model_results_dir, "linear_regression_predictions.csv"),
        "random_forest": os.path.join(model_results_dir, "random_forest_predictions.csv"),
        "xgboost": os.path.join(model_results_dir, "xgboost_predictions.csv")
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

def evaluate_height_accuracy(predictions, flood_threshold=1.7, flood_weight=0.7):
    """
    Evaluate height prediction accuracy, with separate analysis for normal and flood conditions.
    Prioritizes flood prediction accuracy using a weighted score.
    
    Args:
        predictions: Dictionary of model predictions
        flood_threshold: Threshold for defining a flood event (in meters)
        flood_weight: Weight to give flood accuracy in the combined score (0-1)
    
    Returns:
        DataFrame with accuracy metrics
    """
    results = []
    
    for model, df in predictions.items():
        # Ensure we have the required columns
        if 'actual_waterlevel' not in df.columns or 'predicted_waterlevel' not in df.columns:
            print(f"Warning: Missing required columns in {model} predictions")
            continue
        
        # Get actual and predicted values
        y_true = df['actual_waterlevel'].values
        y_pred = df['predicted_waterlevel'].values
        
        # Calculate overall metrics
        overall_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        overall_mae = mean_absolute_error(y_true, y_pred)
        
        # Create masks for flood and normal conditions
        flood_mask = y_true >= flood_threshold
        normal_mask = y_true < flood_threshold
        
        # Calculate metrics for flood events
        if flood_mask.any():
            flood_rmse = np.sqrt(mean_squared_error(y_true[flood_mask], y_pred[flood_mask]))
            flood_mae = mean_absolute_error(y_true[flood_mask], y_pred[flood_mask])
            num_flood_days = np.sum(flood_mask)
        else:
            flood_rmse = np.nan
            flood_mae = np.nan
            num_flood_days = 0
        
        # Calculate metrics for normal conditions
        if normal_mask.any():
            normal_rmse = np.sqrt(mean_squared_error(y_true[normal_mask], y_pred[normal_mask]))
            normal_mae = mean_absolute_error(y_true[normal_mask], y_pred[normal_mask])
            num_normal_days = np.sum(normal_mask)
        else:
            normal_rmse = np.nan
            normal_mae = np.nan
            num_normal_days = 0
        
        # Calculate weighted score (prioritizing flood accuracy)
        if not np.isnan(flood_rmse) and not np.isnan(normal_rmse):
            weighted_rmse = (flood_rmse * flood_weight) + (normal_rmse * (1 - flood_weight))
            weighted_mae = (flood_mae * flood_weight) + (normal_mae * (1 - flood_weight))
        else:
            weighted_rmse = np.nan
            weighted_mae = np.nan
        
        # Store results
        results.append({
            'model': model,
            'overall_rmse': overall_rmse,
            'overall_mae': overall_mae,
            'flood_rmse': flood_rmse,
            'flood_mae': flood_mae,
            'normal_rmse': normal_rmse,
            'normal_mae': normal_mae,
            'weighted_rmse': weighted_rmse,
            'weighted_mae': weighted_mae,
            'num_flood_days': num_flood_days,
            'num_normal_days': num_normal_days,
            'total_days': len(y_true)
        })
    
    return pd.DataFrame(results)

def plot_height_accuracy(predictions, results_df, output_dir):
    """
    Create plots to visualize height prediction accuracy.
    
    Args:
        predictions: Dictionary of model predictions
        results_df: DataFrame with accuracy metrics
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Bar chart of RMSE by model and condition
    plt.figure(figsize=(10, 6))
    models = results_df['model'].tolist()
    x = np.arange(len(models))
    width = 0.25
    
    plt.bar(x - width, results_df['normal_rmse'], width, label='Normal Conditions')
    plt.bar(x, results_df['flood_rmse'], width, label='Flood Events')
    plt.bar(x + width, results_df['weighted_rmse'], width, label='Weighted Score')
    
    plt.xlabel('Model')
    plt.ylabel('RMSE (meters)')
    plt.title('Height Prediction Error by Model and Condition')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(os.path.join(output_dir, 'rmse_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Scatter plots of actual vs. predicted heights
    for model, df in predictions.items():
        if 'actual_waterlevel' not in df.columns or 'predicted_waterlevel' not in df.columns:
            continue
        
        plt.figure(figsize=(8, 8))
        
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
        
        # 3. Plot error distribution by water level
        plt.figure(figsize=(10, 6))
        
        # Calculate errors
        errors = predicted - actual
        
        # Create scatter plot of errors vs. actual water level
        plt.scatter(actual[normal_mask], errors[normal_mask], 
                   alpha=0.5, label='Normal Conditions', color='blue')
        plt.scatter(actual[flood_mask], errors[flood_mask], 
                   alpha=0.7, label='Flood Events', color='red')
        
        # Add reference line at zero error
        plt.axhline(y=0, color='k', linestyle='--', label='Zero Error')
        
        # Add flood threshold line
        plt.axvline(x=1.7, color='orange', linestyle='-', alpha=0.5, label='Flood Threshold (1.7m)')
        
        plt.xlabel('Actual Water Level (m)')
        plt.ylabel('Prediction Error (m)')
        plt.title(f'{model.replace("_", " ").title()} - Error by Water Level')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(output_dir, f'{model}_error_by_level.png'), dpi=300, bbox_inches='tight')
        plt.close()

def analyze_flood_predictions(predictions, flood_threshold=1.7):
    """
    Analyze model predictions specifically for flood events.
    
    Args:
        predictions: Dictionary of model predictions
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        DataFrame with flood prediction analysis
    """
    flood_analysis = []
    
    for model, df in predictions.items():
        if 'actual_waterlevel' not in df.columns or 'predicted_waterlevel' not in df.columns:
            continue
        
        # Get actual and predicted values
        actual = df['actual_waterlevel'].values
        predicted = df['predicted_waterlevel'].values
        
        # Create masks for actual and predicted flood events
        actual_flood = actual >= flood_threshold
        predicted_flood = predicted >= flood_threshold
        
        # Calculate flood prediction metrics
        true_positives = np.sum(actual_flood & predicted_flood)
        false_positives = np.sum(~actual_flood & predicted_flood)
        false_negatives = np.sum(actual_flood & ~predicted_flood)
        true_negatives = np.sum(~actual_flood & ~predicted_flood)
        
        # Calculate rates
        if np.sum(actual_flood) > 0:
            detection_rate = true_positives / np.sum(actual_flood)
        else:
            detection_rate = np.nan
            
        if (true_positives + false_positives) > 0:
            false_alarm_rate = false_positives / (true_positives + false_positives)
        else:
            false_alarm_rate = np.nan
        
        # Calculate error during flood events
        if np.sum(actual_flood) > 0:
            flood_rmse = np.sqrt(mean_squared_error(actual[actual_flood], predicted[actual_flood]))
            flood_mae = mean_absolute_error(actual[actual_flood], predicted[actual_flood])
            # Calculate average error at flood peaks
            # This is a simplification - in a real implementation we would identify continuous flood events
            flood_peak_idx = np.argmax(actual[actual_flood])
            flood_peak_error = abs(predicted[actual_flood][flood_peak_idx] - actual[actual_flood][flood_peak_idx])
        else:
            flood_rmse = np.nan
            flood_mae = np.nan
            flood_peak_error = np.nan
        
        flood_analysis.append({
            'model': model,
            'flood_detection_rate': detection_rate,
            'false_alarm_rate': false_alarm_rate,
            'flood_rmse': flood_rmse,
            'flood_mae': flood_mae,
            'flood_peak_error': flood_peak_error,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'true_negatives': true_negatives
        })
    
    return pd.DataFrame(flood_analysis)

def main():
    """Main function to evaluate height accuracy."""
    print("=== Brisbane River Height Prediction Accuracy Evaluation ===\n")
    
    # Create output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "height_accuracy_results")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model predictions
    predictions = load_model_predictions()
    
    if not predictions:
        print("No model predictions found. Please run the ML pipeline first.")
        return
    
    # Evaluate height accuracy
    flood_weight = 0.7  # Prioritize flood accuracy (70% weight)
    results_df = evaluate_height_accuracy(predictions, flood_weight=flood_weight)
    
    # Analyze flood predictions
    flood_analysis_df = analyze_flood_predictions(predictions)
    
    # Save results to CSV
    results_file = os.path.join(output_dir, "height_accuracy_metrics.csv")
    results_df.to_csv(results_file, index=False)
    
    flood_analysis_file = os.path.join(output_dir, "flood_prediction_analysis.csv")
    flood_analysis_df.to_csv(flood_analysis_file, index=False)
    
    print(f"Saved height accuracy metrics to {results_file}")
    print(f"Saved flood prediction analysis to {flood_analysis_file}")
    
    # Create visualizations
    print("Creating visualizations...")
    plot_height_accuracy(predictions, results_df, output_dir)
    print(f"Saved visualizations to {output_dir}")
    
    # Print summary
    print(f"\n=== Height Prediction Accuracy Summary (Flood Weight: {flood_weight*100:.0f}%) ===")
    
    # Format the results for display
    for _, row in results_df.iterrows():
        model = row['model'].replace("_", " ").title()
        print(f"\n{model}:")
        print(f"  Normal RMSE:   {row['normal_rmse']:.4f} m ({row['num_normal_days']} days)")
        print(f"  Flood RMSE:    {row['flood_rmse']:.4f} m ({row['num_flood_days']} days)")
        print(f"  Weighted RMSE: {row['weighted_rmse']:.4f} m (prioritizing flood accuracy)")
    
    # Print flood analysis
    print("\n=== Flood Prediction Analysis ===")
    
    for _, row in flood_analysis_df.iterrows():
        model = row['model'].replace("_", " ").title()
        print(f"\n{model}:")
        print(f"  Flood Detection Rate: {row['flood_detection_rate']*100:.1f}% (correctly predicted {row['true_positives']} of {row['true_positives'] + row['false_negatives']} flood days)")
        print(f"  False Alarm Rate:     {row['false_alarm_rate']*100:.1f}% ({row['false_positives']} false alarms out of {row['true_positives'] + row['false_positives']} flood predictions)")
        print(f"  Flood RMSE:           {row['flood_rmse']:.4f} m")
    
    # Find best model for each metric
    if not results_df.empty:
        best_normal = results_df.loc[results_df['normal_rmse'].idxmin()]
        best_flood = results_df.loc[results_df['flood_rmse'].idxmin()]
        best_weighted = results_df.loc[results_df['weighted_rmse'].idxmin()]
        
        print("\n=== Best Models ===")
        print(f"  Best Normal Conditions: {best_normal['model'].replace('_', ' ').title()} (RMSE: {best_normal['normal_rmse']:.4f} m)")
        print(f"  Best Flood Events:      {best_flood['model'].replace('_', ' ').title()} (RMSE: {best_flood['flood_rmse']:.4f} m)")
        print(f"  Best Weighted Score:    {best_weighted['model'].replace('_', ' ').title()} (RMSE: {best_weighted['weighted_rmse']:.4f} m)")
        
        # Recommendation
        print(f"\nRecommendation: Use {best_weighted['model'].replace('_', ' ').title()} for the best balance of flood and normal prediction accuracy.")
    
    print("\nHeight accuracy evaluation complete!")

if __name__ == "__main__":
    main()
