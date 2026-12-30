#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Random Forest Model

This script trains and evaluates a random forest regression model for predicting
Brisbane River water levels using the preprocessed data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import time
import sys

# Import evaluation functions from common module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_scripts.model_evaluation import evaluate_model, plot_feature_importance, plot_predictions, plot_residuals, save_predictions_to_csv

def train_random_forest(X_train, y_train, sample_weights=None):
    """
    Train a Random Forest regression model.
    
    Args:
        X_train: Training feature matrix
        y_train: Training target vector
        sample_weights: Sample weights for training data
        
    Returns:
        Trained Random Forest model
    """
    print("Training Random Forest model...")
    start_time = time.time()
    
    # Create and train the model with regularization to prevent overfitting
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,          # Limit tree depth to prevent overfitting
        min_samples_split=5,   # Require more samples to split a node
        min_samples_leaf=2,    # Require more samples in leaf nodes
        max_features='sqrt',   # Use square root of features for each split
        bootstrap=True,        # Use bootstrapping
        random_state=42,
        n_jobs=-1               # Use all available cores
    )
    
    model.fit(X_train, y_train, sample_weight=sample_weights)
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def get_feature_importance(model, feature_names):
    """
    Get feature importance from random forest model.
    
    Args:
        model: Trained random forest model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature names and importance scores
    """
    # Get feature importances
    importances = model.feature_importances_
    
    # Create DataFrame with feature names and importances
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    return feature_importance

def main(data_dir=None, output_dir=None, weight_flood_events=False, flood_weight_factor=10):
    """
    Main function to train and evaluate the random forest model.
    
    Args:
        data_dir: Directory containing the processed data
        output_dir: Directory to save the model and results
        weight_flood_events: Whether to apply sample weights that emphasize flood events
        flood_weight_factor: Weighting factor for flood events
    """
    print("\n=== Brisbane River Water Level Prediction - Random Forest Model ===")
    
    # Set default directories
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml_scripts", "processed_data")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml_scripts", "model_results")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Load preprocessed data
    print("Loading preprocessed data...")
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    print(f"Loaded training data with shape {X_train.shape}")
    print(f"Loaded testing data with shape {X_test.shape}")
    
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
    
    # Train the model
    model = train_random_forest(X_train, y_train, sample_weights)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Evaluate the model
    train_metrics, test_metrics = evaluate_model(
        y_train, y_pred_train, y_test, y_pred_test, "Random Forest"
    )
    
    # Get feature importance
    feature_importance = get_feature_importance(model, feature_names)
    
    # Plot feature importance
    plot_feature_importance(
        feature_importance, 
        "Random Forest Feature Importance", 
        os.path.join(output_dir, "random_forest_feature_importance.png")
    )
    
    # Plot predictions
    plot_predictions(
        y_test, y_pred_test, 
        "Random Forest Predictions", 
        os.path.join(output_dir, "random_forest_predictions.png")
    )
    
    # Plot residuals
    plot_residuals(
        y_test, y_pred_test, 
        "Random Forest Residuals", 
        os.path.join(output_dir, "random_forest_residuals.png")
    )
    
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
    save_predictions_to_csv(y_test, y_pred_test, test_dates, "random_forest", output_dir)
    
    # Save model and results
    joblib.dump(model, os.path.join(output_dir, "random_forest_model.pkl"))
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'Metric': list(train_metrics.keys()),
        'Training': list(train_metrics.values()),
        'Testing': list(test_metrics.values())
    })
    metrics_df.to_csv(os.path.join(output_dir, "random_forest_metrics.csv"), index=False)
    
    print("Random Forest model training and evaluation complete!")
    print(f"Model and results saved to {output_dir}")

if __name__ == "__main__":
    main()
