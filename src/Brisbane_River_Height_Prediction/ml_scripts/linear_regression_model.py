#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Linear Regression Model

This script trains and evaluates a linear regression model for predicting
Brisbane River water levels using the preprocessed data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import sys

# Add parent directory to path to import model_evaluation
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_scripts.model_evaluation import evaluate_model, plot_feature_importance, plot_predictions, plot_residuals, save_predictions_to_csv

def train_linear_regression(X_train, y_train, sample_weights=None, alpha=1.0, model_type='standard'):
    """
    Train a linear regression model with regularization.
    
    Args:
        X_train: Training feature matrix
        y_train: Training target vector
        sample_weights: Sample weights for training data
        alpha: Regularization strength (higher values mean more regularization)
        model_type: Type of linear model ('standard', 'ridge', 'lasso', or 'elasticnet')
        
    Returns:
        Trained linear regression model
    """
    print(f"Training {model_type} regression model with alpha={alpha}...")
    start_time = time.time()
    
    # Initialize the model based on type
    if model_type == 'standard':
        model = LinearRegression()
    elif model_type == 'ridge':
        model = Ridge(alpha=alpha, random_state=42)
    elif model_type == 'lasso':
        model = Lasso(alpha=alpha, random_state=42, max_iter=10000)
    elif model_type == 'elasticnet':
        model = ElasticNet(alpha=alpha, l1_ratio=0.5, random_state=42, max_iter=10000)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train the model
    model.fit(X_train, y_train, sample_weight=sample_weights)
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def get_feature_importance(model, feature_names):
    """
    Get feature importance from linear regression coefficients.
    
    Args:
        model: Trained linear regression model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature names and importance scores
    """
    # Get coefficients
    coefficients = model.coef_
    
    # Create DataFrame with feature names and coefficients
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': np.abs(coefficients)  # Use absolute values for importance
    })
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    return feature_importance

def main(data_dir=None, output_dir=None, weight_flood_events=False, flood_weight_factor=10):
    """
    Train and evaluate a linear regression model.
    
    Args:
        data_dir: Directory containing the processed data
        output_dir: Directory to save the model and results
        weight_flood_events: Whether to apply sample weights that emphasize flood events
        flood_weight_factor: Weighting factor for flood events
    """
    print("\n=== Brisbane River Water Level Prediction - Linear Regression Model ===")
    
    # Set default directories
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml_scripts", "processed_data")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml_scripts", "model_results")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load the processed data
    print("Loading preprocessed data...")
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    print(f"Loaded training data with shape {X_train.shape}")
    print(f"Loaded testing data with shape {X_test.shape}")
    
    # Check if tide_height is in the feature names
    if 'tide_height' in feature_names:
        tide_idx = feature_names.index('tide_height')
        print(f"Found tide_height feature at index {tide_idx}")
        
        # Check if polynomial tide features exist
        tide_squared_exists = 'tide_height_squared' in feature_names
        tide_cubed_exists = 'tide_height_cubed' in feature_names
        
        if tide_squared_exists:
            print(f"Found tide_height_squared feature at index {feature_names.index('tide_height_squared')}")
        if tide_cubed_exists:
            print(f"Found tide_height_cubed feature at index {feature_names.index('tide_height_cubed')}")
    else:
        print("Warning: tide_height feature not found in feature names")
    
    # Create sample weights if requested
    sample_weights = None
    if weight_flood_events:
        # Load flood mask
        flood_mask_train = np.load(os.path.join(data_dir, "flood_mask_train.npy"))
        
        # Create sample weights (default weight 1.0)
        sample_weights = np.ones(len(y_train))
        
        # Apply higher weight to flood events
        sample_weights[flood_mask_train] = flood_weight_factor
        
        flood_count = flood_mask_train.sum()
        print(f"Applied {flood_weight_factor}x weight to {flood_count} flood events ({flood_count/len(y_train)*100:.2f}% of training data)")
    
    # Try different model types and regularization strengths
    models = []
    model_names = []
    model_metrics = []
    
    # Standard linear regression (no regularization)
    print("\nTraining standard linear regression model...")
    std_model = train_linear_regression(X_train, y_train, sample_weights, alpha=0.0, model_type='standard')
    std_pred_train = std_model.predict(X_train)
    std_pred_test = std_model.predict(X_test)
    std_train_metrics, std_test_metrics = evaluate_model(
        y_train, std_pred_train, y_test, std_pred_test, "Standard Linear Regression"
    )
    models.append(std_model)
    model_names.append("Standard Linear Regression")
    model_metrics.append((std_train_metrics, std_test_metrics))
    
    # Lasso regression for feature selection with original alpha
    print("\nTraining Lasso regression model...")
    lasso_model = train_linear_regression(X_train, y_train, sample_weights, alpha=0.01, model_type='lasso')
    lasso_pred_train = lasso_model.predict(X_train)
    lasso_pred_test = lasso_model.predict(X_test)
    lasso_train_metrics, lasso_test_metrics = evaluate_model(
        y_train, lasso_pred_train, y_test, lasso_pred_test, "Lasso Regression"
    )
    models.append(lasso_model)
    model_names.append("Lasso Regression")
    model_metrics.append((lasso_train_metrics, lasso_test_metrics))
    
    # Find the best model based on test R²
    best_idx = np.argmax([metrics[1]['R²'] for metrics in model_metrics])
    best_model = models[best_idx]
    best_model_name = model_names[best_idx]
    best_train_metrics, best_test_metrics = model_metrics[best_idx]
    
    print(f"\nBest model: {best_model_name} with test R² = {best_test_metrics['R²']:.4f}")
    
    # Get feature importance for the best model
    if best_model_name == "Lasso Regression":
        # For Lasso, we can directly use the coefficients
        coefficients = best_model.coef_
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': np.abs(coefficients)
        })
    else:
        # For other models, use the standard approach
        feature_importance = get_feature_importance(best_model, feature_names)
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    # Print top 10 features
    print("\nTop 10 important features:")
    for i, (feature, importance) in enumerate(zip(feature_importance['Feature'].head(10), 
                                                feature_importance['Importance'].head(10))):
        print(f"{i+1}. {feature}: {importance:.6f}")
    
    # Evaluate the best model
    train_metrics, test_metrics = evaluate_model(
        y_train, best_model.predict(X_train),
        y_test, best_model.predict(X_test),
        best_model_name
    )
    
    # Get predictions for plotting
    y_pred_train = best_model.predict(X_train)
    y_pred_test = best_model.predict(X_test)
    
    # Plot feature importance
    plot_feature_importance(feature_importance, f"{best_model_name} Feature Importance", 
                           os.path.join(output_dir, "linear_regression_feature_importance.png"))
    
    # Plot predictions
    plot_predictions(y_test, y_pred_test, f"{best_model_name} Predictions", 
                    os.path.join(output_dir, "linear_regression_predictions.png"))
    
    # Plot residuals
    plot_residuals(y_test, y_pred_test, f"{best_model_name} Residuals", 
                  os.path.join(output_dir, "linear_regression_residuals.png"))
    
    # Save predictions to CSV for later analysis
    # Get dates from the original dataset if available
    dates_file = os.path.join(data_dir, "dates.npy")
    if os.path.exists(dates_file):
        dates = np.load(dates_file, allow_pickle=True)
        # Get only test dates
        test_dates = dates[-len(y_test):]
    else:
        # If dates are not available, create dummy dates
        test_dates = pd.date_range(start='2020-01-01', periods=len(y_test), freq='D')
    
    # Save predictions
    save_predictions_to_csv(y_test, y_pred_test, test_dates, "linear_regression", output_dir)
    
    # Save the model
    joblib.dump(best_model, os.path.join(output_dir, "linear_regression_model.pkl"))
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'Metric': list(best_train_metrics.keys()),
        'Training': list(best_train_metrics.values()),
        'Testing': list(best_test_metrics.values())
    })
    metrics_df.to_csv(os.path.join(output_dir, "linear_regression_metrics.csv"), index=False)
    
    print(f"\nLinear Regression model training and evaluation complete!")
    print(f"Best model ({best_model_name}) saved to {output_dir}")

if __name__ == "__main__":
    main()
