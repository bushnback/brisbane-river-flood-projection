#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Cross Validation

This script performs cross-validation on the Brisbane River flood prediction models
using the TimeSeriesSplit folds created during preprocessing.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time
import sys
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

# Add parent directory to path to import model modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_scripts.linear_regression_model import train_linear_regression
from ml_scripts.random_forest_model import train_random_forest
from ml_scripts.xgboost_model import train_xgboost
from ml_scripts.model_evaluation import evaluate_model

def cross_validate_models(data_dir=None, output_dir=None, weight_flood_events=True, flood_weight_factor=10):
    """
    Perform cross-validation on all models using TimeSeriesSplit folds.
    
    Args:
        data_dir: Directory containing the processed data
        output_dir: Directory to save the cross-validation results
        weight_flood_events: Whether to apply sample weights that emphasize flood events
        flood_weight_factor: Weighting factor for flood events
    """
    print("\n=== Brisbane River Water Level Prediction - Cross Validation ===")
    
    # Set default directories
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_results")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load the full normalized dataset
    print("Loading preprocessed data...")
    X_normalized = np.load(os.path.join(data_dir, "X_normalized.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    print(f"Loaded data with shape {X_normalized.shape}")
    
    # Get the number of folds by counting directories in cv_folds
    fold_dir = os.path.join(data_dir, "cv_folds")
    fold_paths = [os.path.join(fold_dir, f) for f in os.listdir(fold_dir) if f.startswith("fold_")]
    n_folds = len(fold_paths)
    
    print(f"Found {n_folds} cross-validation folds")
    
    # Initialize results dictionaries
    models = ["Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest", "XGBoost"]
    metrics = ["MSE", "RMSE", "MAE", "R²"]
    
    # Create nested dictionaries to store results
    results = {model: {metric: {"train": [], "test": []} for metric in metrics} for model in models}
    
    # Loop through each fold
    for fold_idx in range(1, n_folds + 1):
        fold_path = os.path.join(fold_dir, f"fold_{fold_idx}")
        print(f"\n--- Processing Fold {fold_idx}/{n_folds} ---")
        
        # Load train/test indices for this fold
        train_indices = np.load(os.path.join(fold_path, "train_indices.npy"))
        test_indices = np.load(os.path.join(fold_path, "test_indices.npy"))
        
        # Create train/test sets for this fold
        X_train = X_normalized[train_indices]
        y_train = y[train_indices]
        X_test = X_normalized[test_indices]
        y_test = y[test_indices]
        
        # Load flood masks for sample weighting
        flood_mask_train = np.load(os.path.join(fold_path, "flood_mask_train.npy"))
        flood_mask_test = np.load(os.path.join(fold_path, "flood_mask_test.npy"))
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Testing set: {X_test.shape[0]} samples")
        print(f"Flood events in training: {flood_mask_train.sum()} ({flood_mask_train.mean()*100:.2f}%)")
        print(f"Flood events in testing: {flood_mask_test.sum()} ({flood_mask_test.mean()*100:.2f}%)")
        
        # Create sample weights if requested
        sample_weights = None
        if weight_flood_events:
            # Create sample weights (default weight 1.0)
            sample_weights = np.ones(len(y_train))
            
            # Apply higher weight to flood events
            sample_weights[flood_mask_train] = flood_weight_factor
            
            flood_count = flood_mask_train.sum()
            print(f"Applied {flood_weight_factor}x weight to {flood_count} flood events ({flood_count/len(y_train)*100:.2f}% of training data)")
        
        # Train and evaluate Linear Regression models
        print("\nTraining Linear Regression models...")
        
        # Standard Linear Regression
        std_model = train_linear_regression(X_train, y_train, sample_weights, alpha=0.0, model_type='standard')
        std_pred_train = std_model.predict(X_train)
        std_pred_test = std_model.predict(X_test)
        std_train_metrics, std_test_metrics = evaluate_model(
            y_train, std_pred_train, y_test, std_pred_test, "Standard Linear Regression"
        )
        
        # Store results
        for metric in metrics:
            results["Linear Regression"][metric]["train"].append(std_train_metrics[metric])
            results["Linear Regression"][metric]["test"].append(std_test_metrics[metric])
        
        # Ridge Regression
        ridge_model = train_linear_regression(X_train, y_train, sample_weights, alpha=1.0, model_type='ridge')
        ridge_pred_train = ridge_model.predict(X_train)
        ridge_pred_test = ridge_model.predict(X_test)
        ridge_train_metrics, ridge_test_metrics = evaluate_model(
            y_train, ridge_pred_train, y_test, ridge_pred_test, "Ridge Regression"
        )
        
        # Store results
        for metric in metrics:
            results["Ridge Regression"][metric]["train"].append(ridge_train_metrics[metric])
            results["Ridge Regression"][metric]["test"].append(ridge_test_metrics[metric])
        
        # Lasso Regression
        lasso_model = train_linear_regression(X_train, y_train, sample_weights, alpha=0.01, model_type='lasso')
        lasso_pred_train = lasso_model.predict(X_train)
        lasso_pred_test = lasso_model.predict(X_test)
        lasso_train_metrics, lasso_test_metrics = evaluate_model(
            y_train, lasso_pred_train, y_test, lasso_pred_test, "Lasso Regression"
        )
        
        # Store results
        for metric in metrics:
            results["Lasso Regression"][metric]["train"].append(lasso_train_metrics[metric])
            results["Lasso Regression"][metric]["test"].append(lasso_test_metrics[metric])
        
        # Random Forest
        print("\nTraining Random Forest model...")
        rf_model = train_random_forest(X_train, y_train, sample_weights)
        rf_pred_train = rf_model.predict(X_train)
        rf_pred_test = rf_model.predict(X_test)
        rf_train_metrics, rf_test_metrics = evaluate_model(
            y_train, rf_pred_train, y_test, rf_pred_test, "Random Forest"
        )
        
        # Store results
        for metric in metrics:
            results["Random Forest"][metric]["train"].append(rf_train_metrics[metric])
            results["Random Forest"][metric]["test"].append(rf_test_metrics[metric])
        
        # XGBoost
        print("\nTraining XGBoost model...")
        xgb_model = train_xgboost(X_train, y_train, sample_weights=sample_weights)
        # Create DMatrix objects for prediction
        dtrain = xgb.DMatrix(X_train)
        dtest = xgb.DMatrix(X_test)
        xgb_pred_train = xgb_model.predict(dtrain)
        xgb_pred_test = xgb_model.predict(dtest)
        xgb_train_metrics, xgb_test_metrics = evaluate_model(
            y_train, xgb_pred_train, y_test, xgb_pred_test, "XGBoost"
        )
        
        # Store results
        for metric in metrics:
            results["XGBoost"][metric]["train"].append(xgb_train_metrics[metric])
            results["XGBoost"][metric]["test"].append(xgb_test_metrics[metric])
    
    # Calculate average metrics across folds
    print("\n=== Cross-Validation Results ===")
    
    # Create summary dataframes
    summary_train = pd.DataFrame(index=models, columns=metrics)
    summary_test = pd.DataFrame(index=models, columns=metrics)
    std_dev_test = pd.DataFrame(index=models, columns=metrics)
    
    for model in models:
        print(f"\n{model}:")
        for metric in metrics:
            train_values = results[model][metric]["train"]
            test_values = results[model][metric]["test"]
            
            train_mean = np.mean(train_values)
            test_mean = np.mean(test_values)
            test_std = np.std(test_values)
            
            summary_train.loc[model, metric] = train_mean
            summary_test.loc[model, metric] = test_mean
            std_dev_test.loc[model, metric] = test_std
            
            print(f"  {metric}: Train={train_mean:.4f}, Test={test_mean:.4f} (±{test_std:.4f})")
            
            # Print per-fold test metrics
            print(f"    Test values by fold: {', '.join([f'{v:.4f}' for v in test_values])}")
    
    # Save summary to CSV
    summary_train.to_csv(os.path.join(output_dir, "cv_summary_train.csv"))
    summary_test.to_csv(os.path.join(output_dir, "cv_summary_test.csv"))
    std_dev_test.to_csv(os.path.join(output_dir, "cv_std_dev_test.csv"))
    
    # Create visualization of cross-validation results
    plt.figure(figsize=(15, 10))
    
    # Plot R² across folds for each model
    plt.subplot(2, 2, 1)
    for model in models:
        plt.plot(range(1, n_folds + 1), results[model]["R²"]["test"], marker='o', label=model)
    plt.xlabel("Fold")
    plt.ylabel("R² (Test)")
    plt.title("R² Across Folds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot RMSE across folds for each model
    plt.subplot(2, 2, 2)
    for model in models:
        plt.plot(range(1, n_folds + 1), results[model]["RMSE"]["test"], marker='o', label=model)
    plt.xlabel("Fold")
    plt.ylabel("RMSE (Test)")
    plt.title("RMSE Across Folds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot average metrics by model
    plt.subplot(2, 2, 3)
    x = np.arange(len(models))
    width = 0.35
    plt.bar(x - width/2, summary_test["R²"], width, label="R²")
    plt.bar(x + width/2, 1 - summary_test["RMSE"]/summary_test["RMSE"].max(), width, label="1-RMSE (normalized)")
    plt.xticks(x, models, rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Average Test Metrics by Model")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot training vs testing R²
    plt.subplot(2, 2, 4)
    x = np.arange(len(models))
    width = 0.35
    plt.bar(x - width/2, summary_train["R²"], width, label="Training")
    plt.bar(x + width/2, summary_test["R²"], width, label="Testing")
    plt.xticks(x, models, rotation=45, ha="right")
    plt.ylabel("R²")
    plt.title("Training vs Testing R²")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cross_validation_results.png"), dpi=300)
    plt.close()
    
    print(f"\nCross-validation results saved to {output_dir}")
    
    # Identify the best model based on average test R²
    best_model = summary_test["R²"].idxmax()
    best_r2 = summary_test.loc[best_model, "R²"]
    print(f"\nBest model based on average test R²: {best_model} (R²={best_r2:.4f})")
    
    # Identify the best fold for each model
    print("\nBest fold for each model (based on test R²):")
    for model in models:
        best_fold_idx = np.argmax(results[model]["R²"]["test"])
        best_fold_r2 = results[model]["R²"]["test"][best_fold_idx]
        print(f"  {model}: Fold {best_fold_idx+1} (R²={best_fold_r2:.4f})")

if __name__ == "__main__":
    cross_validate_models()
