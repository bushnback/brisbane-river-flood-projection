#!/usr/bin/env python

"""
Brisbane River Water Level Prediction - Model Comparison (Simple)

This script compares the performance of different models for predicting
Brisbane River water levels.
"""

import os
import pandas as pd
import numpy as np

def main():
    """Main function to compare models."""
    print("=== Brisbane River Water Level Prediction - Model Comparison ===")
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "ml_scripts", "model_results")
    output_dir = os.path.join(base_dir, "ml_scripts", "model_comparison")
    os.makedirs(output_dir, exist_ok=True)
    
    # Model names and metric files
    models = [
        {"name": "Linear Regression", "metrics_file": "linear_regression_metrics.csv"},
        {"name": "Random Forest", "metrics_file": "random_forest_metrics.csv"},
        {"name": "XGBoost", "metrics_file": "xgboost_metrics.csv"},
        {"name": "TPOT AutoML", "metrics_file": "tpot_metrics.csv"}
    ]
    
    # Load metrics for each model
    all_metrics = []
    
    for model in models:
        metrics_file = os.path.join(results_dir, model["metrics_file"])
        if os.path.exists(metrics_file):
            metrics_df = pd.read_csv(metrics_file)
            model_metrics = {"name": model["name"]}
            
            # Extract RMSE
            rmse_row = metrics_df[metrics_df['Metric'] == 'RMSE']
            if not rmse_row.empty:
                model_metrics["train_rmse"] = rmse_row['Training'].values[0]
                model_metrics["test_rmse"] = rmse_row['Testing'].values[0]
            
            # Extract MAE
            mae_row = metrics_df[metrics_df['Metric'] == 'MAE']
            if not mae_row.empty:
                model_metrics["train_mae"] = mae_row['Training'].values[0]
                model_metrics["test_mae"] = mae_row['Testing'].values[0]
            
            # Extract R2 - avoid using special characters
            for r2_label in ['R2', 'R^2', 'R²']:
                r2_row = metrics_df[metrics_df['Metric'] == r2_label]
                if not r2_row.empty:
                    model_metrics["train_r2"] = r2_row['Training'].values[0]
                    model_metrics["test_r2"] = r2_row['Testing'].values[0]
                    break
            
            all_metrics.append(model_metrics)
            print(f"Loaded metrics for {model['name']}")
        else:
            print(f"Warning: Metrics file not found for {model['name']}")
    
    if len(all_metrics) < 2:
        print("Not enough models to compare. Train at least two models first.")
        return
    
    # Print comparison
    print("\n=== Model Comparison ===")
    print("\nRMSE (lower is better):")
    for model in all_metrics:
        name = model["name"]
        train_rmse = model.get("train_rmse", "N/A")
        test_rmse = model.get("test_rmse", "N/A")
        if isinstance(train_rmse, (int, float)) and isinstance(test_rmse, (int, float)):
            print(f"  {name}: Training={train_rmse:.6f}, Testing={test_rmse:.6f}")
        else:
            print(f"  {name}: Training={train_rmse}, Testing={test_rmse}")
    
    print("\nMAE (lower is better):")
    for model in all_metrics:
        name = model["name"]
        train_mae = model.get("train_mae", "N/A")
        test_mae = model.get("test_mae", "N/A")
        if isinstance(train_mae, (int, float)) and isinstance(test_mae, (int, float)):
            print(f"  {name}: Training={train_mae:.6f}, Testing={test_mae:.6f}")
        else:
            print(f"  {name}: Training={train_mae}, Testing={test_mae}")
    
    print("\nR2 (higher is better):")
    for model in all_metrics:
        name = model["name"]
        train_r2 = model.get("train_r2", "N/A")
        test_r2 = model.get("test_r2", "N/A")
        if isinstance(train_r2, (int, float)) and isinstance(test_r2, (int, float)):
            print(f"  {name}: Training={train_r2:.6f}, Testing={test_r2:.6f}")
        else:
            print(f"  {name}: Training={train_r2}, Testing={test_r2}")
    
    # Save comparison to CSV
    comparison_df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(output_dir, "model_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"\nComparison saved to {csv_path}")
    
    print("\nModel comparison complete!")

if __name__ == "__main__":
    main()
