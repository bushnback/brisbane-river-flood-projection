#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Model Evaluation

This module contains common evaluation functions for assessing
the performance of different regression models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

def evaluate_model(y_train, y_pred_train, y_test, y_pred_test, model_name):
    """
    Evaluate a regression model using multiple metrics.
    
    Args:
        y_train: True training target values
        y_pred_train: Predicted training target values
        y_test: True testing target values
        y_pred_test: Predicted testing target values
        model_name: Name of the model for display
        
    Returns:
        train_metrics: Dictionary of training metrics
        test_metrics: Dictionary of testing metrics
    """
    # Calculate metrics for training data
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)
    
    # Calculate metrics for testing data
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)
    
    # Store metrics in dictionaries
    train_metrics = {
        'MSE': train_mse,
        'RMSE': train_rmse,
        'MAE': train_mae,
        'R²': train_r2
    }
    
    test_metrics = {
        'MSE': test_mse,
        'RMSE': test_rmse,
        'MAE': test_mae,
        'R²': test_r2
    }
    
    # Print metrics
    print(f"\n=== {model_name} Model Evaluation ===")
    print("\nTraining Metrics:")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nTesting Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    return train_metrics, test_metrics

def plot_feature_importance(feature_importance, title, save_path=None):
    """
    Plot feature importance.
    
    Args:
        feature_importance: DataFrame with feature names and importance scores or a list of (feature, importance) tuples
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    # Convert to DataFrame if it's a list of tuples
    if isinstance(feature_importance, list):
        feature_importance_df = pd.DataFrame(feature_importance, columns=['Feature', 'Importance'])
    else:
        feature_importance_df = feature_importance
    
    # Get top 15 features
    top_features = feature_importance_df.head(15)
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Create horizontal bar plot
    plt.barh(top_features['Feature'][::-1], top_features['Importance'][::-1])
    
    # Add labels and title
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title(title)
    
    # Add grid
    plt.grid(alpha=0.3)
    
    # Tight layout
    plt.tight_layout()
    
    # Save if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Feature importance plot saved to {save_path}")
    
    # Show plot
    plt.close()

def plot_predictions(y_true, y_pred, title, save_path=None):
    """
    Plot true vs predicted values.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Create scatter plot
    plt.scatter(y_true, y_pred, alpha=0.5)
    
    # Add perfect prediction line
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    # Add labels and title
    plt.xlabel('True Water Level (m)')
    plt.ylabel('Predicted Water Level (m)')
    plt.title(title)
    
    # Add grid
    plt.grid(alpha=0.3)
    
    # Add flood level lines
    flood_levels = {
        'Minor': 1.70,
        'Moderate': 2.60,
        'Major': 3.50
    }
    
    for level_name, level_value in flood_levels.items():
        plt.axhline(y=level_value, color='g' if level_name == 'Minor' else 'y' if level_name == 'Moderate' else 'r', 
                   linestyle='--', alpha=0.7, label=f'{level_name} Flood ({level_value}m)')
        plt.axvline(x=level_value, color='g' if level_name == 'Minor' else 'y' if level_name == 'Moderate' else 'r', 
                   linestyle='--', alpha=0.7)
    
    # Add legend
    plt.legend()
    
    # Tight layout
    plt.tight_layout()
    
    # Save if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Predictions plot saved to {save_path}")
    
    # Show plot
    plt.close()

def plot_model_comparison(metrics_dfs, model_names, save_path=None):
    """
    Plot comparison of model metrics.
    
    Args:
        metrics_dfs: List of DataFrames with metrics for each model
        model_names: List of model names
        save_path: Path to save the plot (optional)
    """
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    # Metrics to plot
    metrics = ['RMSE', 'MAE', 'MSE', 'R²']
    
    # Colors for each model
    colors = ['blue', 'green', 'red', 'purple', 'orange']
    
    # Plot each metric
    for i, metric in enumerate(metrics):
        train_values = []
        test_values = []
        
        for df in metrics_dfs:
            metric_row = df[df['Metric'] == metric]
            train_values.append(metric_row['Training'].values[0])
            test_values.append(metric_row['Testing'].values[0])
        
        # Create bar positions
        x = np.arange(len(model_names))
        width = 0.35
        
        # Create bars
        axes[i].bar(x - width/2, train_values, width, label='Training', color=[colors[j] for j in range(len(model_names))])
        axes[i].bar(x + width/2, test_values, width, label='Testing', color=[colors[j] for j in range(len(model_names))], alpha=0.7)
        
        # Add labels and title
        axes[i].set_xlabel('Model')
        axes[i].set_ylabel(metric)
        axes[i].set_title(f'{metric} Comparison')
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(model_names)
        axes[i].legend()
        axes[i].grid(alpha=0.3)
        
        # For R², higher is better, so invert y-axis for visual consistency
        if metric == 'R²':
            axes[i].invert_yaxis()
    
    # Adjust layout
    plt.tight_layout()
    
    # Save if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Model comparison plot saved to {save_path}")
    
    # Show plot
    plt.close()

def plot_residuals(y_true, y_pred, title, save_path=None):
    """
    Plot residuals.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Create scatter plot
    plt.scatter(y_pred, residuals, alpha=0.5)
    
    # Add horizontal line at y=0
    plt.axhline(y=0, color='r', linestyle='--')
    
    # Add labels and title
    plt.xlabel('Predicted Water Level (m)')
    plt.ylabel('Residual (True - Predicted)')
    plt.title(title)
    
    # Add grid
    plt.grid(alpha=0.3)
    
    # Tight layout
    plt.tight_layout()
    
    # Save if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Residuals plot saved to {save_path}")
    
    # Show plot
    plt.close()

def save_predictions_to_csv(y_true, y_pred, dates, model_name, save_dir):
    """
    Save model predictions to CSV for later analysis.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        dates: Dates corresponding to the predictions
        model_name: Name of the model
        save_dir: Directory to save the CSV file
    """
    # Create DataFrame with predictions
    predictions_df = pd.DataFrame({
        'Date': dates,
        'Actual': y_true,
        'Predicted': y_pred
    })
    
    # Save to CSV
    csv_path = os.path.join(save_dir, f"{model_name}_predictions.csv")
    predictions_df.to_csv(csv_path, index=False)
    print(f"Predictions saved to {csv_path}")

def create_model_comparison_script():
    """
    Create a script to compare different models.
    
    This function generates a standalone script that can be run
    after all models have been trained to compare their performance.
    """
    # Define the path for the script
    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "compare_models.py"
    )
    
    # Check if the file already exists
    if os.path.exists(script_path):
        print(f"Model comparison script already exists at {script_path}")
        return script_path
        
    script_content = """#!/usr/bin/env python
# -*- coding: utf-8 -*-

\"\"\"
Brisbane River Water Level Prediction - Model Comparison (Simplified)

This script compares the performance of different models for predicting
Brisbane River water levels.
\"\"\"

import os
import pandas as pd
import numpy as np

def main():
    \"\"\"Main function to compare models.\"\"\"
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
        {"name": "XGBoost", "metrics_file": "xgboost_metrics.csv"}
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
            
            # Extract R2
            r2_row = metrics_df[metrics_df['Metric'] == 'R²']
            if not r2_row.empty:
                model_metrics["train_r2"] = r2_row['Training'].values[0]
                model_metrics["test_r2"] = r2_row['Testing'].values[0]
            
            all_metrics.append(model_metrics)
            print(f"Loaded metrics for {model['name']}")
        else:
            print(f"Warning: Metrics file not found for {model['name']}")
    
    if len(all_metrics) < 2:
        print("Not enough models to compare. Train at least two models first.")
        return
    
    # Print comparison
    print("\\n=== Model Comparison ===")
    print("\\nRMSE (lower is better):")
    for model in all_metrics:
        name = model["name"]
        train_rmse = model.get("train_rmse", "N/A")
        test_rmse = model.get("test_rmse", "N/A")
        print(f"  {name}: Training={train_rmse:.6f}, Testing={test_rmse:.6f}")
    
    print("\\nMAE (lower is better):")
    for model in all_metrics:
        name = model["name"]
        train_mae = model.get("train_mae", "N/A")
        test_mae = model.get("test_mae", "N/A")
        print(f"  {name}: Training={train_mae:.6f}, Testing={test_mae:.6f}")
    
    print("\\nR² (higher is better):")
    for model in all_metrics:
        name = model["name"]
        train_r2 = model.get("train_r2", "N/A")
        test_r2 = model.get("test_r2", "N/A")
        print(f"  {name}: Training={train_r2:.6f}, Testing={test_r2:.6f}")
    
    # Save comparison to CSV
    comparison_df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(output_dir, "model_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"\\nComparison saved to {csv_path}")
    
    print("\\nModel comparison complete!")

if __name__ == \\"__main__\\":
    main()
"""
    
    # Write the script
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"Model comparison script created at {script_path}")
    
    return script_path

# Create model comparison script when this module is imported
if __name__ == "__main__":
    create_model_comparison_script()
