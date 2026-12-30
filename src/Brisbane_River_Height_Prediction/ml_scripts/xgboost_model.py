#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - XGBoost Model

This script trains and evaluates an XGBoost regression model for predicting
Brisbane River water levels using the preprocessed data.

XGBoost often excels at time series prediction tasks due to its ability to:
1. Handle non-linear relationships between features and target
2. Capture complex interactions between features
3. Manage both short-term and long-term temporal dependencies
4. Deal with missing values effectively
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import sys

# Add parent directory to path to import model_evaluation
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_scripts.model_evaluation import evaluate_model, plot_feature_importance, plot_predictions, plot_residuals, save_predictions_to_csv

def train_xgboost(X_train, y_train, params=None, early_stopping_rounds=50, sample_weights=None):
    """
    Train an XGBoost regression model.
    
    Args:
        X_train: Training feature matrix
        y_train: Training target vector
        params: XGBoost parameters (optional)
        early_stopping_rounds: Number of rounds for early stopping
        sample_weights: Sample weights for training data
        
    Returns:
        Trained XGBoost model
    """
    start_time = time.time()
    
    # Default parameters with regularization
    if params is None:
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'learning_rate': 0.05,     # Lower learning rate for better generalization
            'max_depth': 5,            # Limit depth to prevent overfitting
            'min_child_weight': 3,     # Require more observations per node
            'subsample': 0.8,          # Use 80% of data per tree
            'colsample_bytree': 0.8,   # Use 80% of features per tree
            'gamma': 0.1,              # Minimum loss reduction for split
            'alpha': 0.1,              # L1 regularization
            'lambda': 1.0,             # L2 regularization
            'seed': 42
        }
    
    # Create DMatrix objects for XGBoost
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weights)
    
    # We'll use 20% of training data as validation set
    split_idx = int(len(X_train) * 0.8)
    X_train_sub = X_train[:split_idx]
    y_train_sub = y_train[:split_idx]
    X_valid = X_train[split_idx:]
    y_valid = y_train[split_idx:]
    
    # Handle sample weights for the split datasets
    if sample_weights is not None:
        train_weights = sample_weights[:split_idx]
        valid_weights = sample_weights[split_idx:]
        dtrain_sub = xgb.DMatrix(X_train_sub, label=y_train_sub, weight=train_weights)
        dvalid = xgb.DMatrix(X_valid, label=y_valid, weight=valid_weights)
    else:
        dtrain_sub = xgb.DMatrix(X_train_sub, label=y_train_sub)
        dvalid = xgb.DMatrix(X_valid, label=y_valid)
    
    # Set up evaluation list
    evallist = [(dtrain_sub, 'train'), (dvalid, 'eval')]
    
    # Train the model
    model = xgb.train(
        params=params,
        dtrain=dtrain_sub,
        num_boost_round=500,
        evals=evallist,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=100
    )
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def get_feature_importance(model, feature_names):
    """
    Get feature importance from XGBoost model.
    
    Args:
        model: Trained XGBoost model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature names and importance scores
    """
    # Get feature importances (gain)
    importance_dict = model.get_score(importance_type='gain')
    
    # Convert to DataFrame
    feature_importance = pd.DataFrame({
        'Feature': list(importance_dict.keys()),
        'Importance': list(importance_dict.values())
    })
    
    # Map feature indices to names if needed
    # Check if features are in format 'f0', 'f1', etc.
    # First convert to string to avoid errors with .str accessor
    feature_importance['Feature'] = feature_importance['Feature'].astype(str)
    
    if feature_importance['Feature'].str.match(r'^f\d+$').all():
        # Features are in format 'f0', 'f1', etc.
        feature_map = {f'f{i}': name for i, name in enumerate(feature_names)}
        feature_importance['Feature'] = feature_importance['Feature'].map(feature_map)
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    return feature_importance

def main():
    """
    Main function to train and evaluate the XGBoost model.
    """
    print("\n=== Brisbane River Water Level Prediction - XGBoost Model ===")
    
    # Set paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(script_dir, "processed_data")
    output_dir = os.path.join(script_dir, "model_results")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load preprocessed data
    print("Loading preprocessed data...")
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    print(f"Loaded training data with shape {X_train.shape}")
    print(f"Loaded testing data with shape {X_test.shape}")
    
    # Apply sample weights to emphasize flood events
    sample_weights = None
    if os.path.exists(os.path.join(data_dir, "sample_weights.npy")):
        sample_weights = np.load(os.path.join(data_dir, "sample_weights.npy"))
        flood_weight_factor = np.max(sample_weights)
        flood_count = np.sum(sample_weights > 1)
        print(f"Applied {flood_weight_factor}x weight to {flood_count} flood events ({flood_count/len(y_train)*100:.2f}% of training data)")
    
    # Train the model
    model = train_xgboost(X_train, y_train, sample_weights=sample_weights)
    
    # Make predictions
    dtrain = xgb.DMatrix(X_train)
    dtest = xgb.DMatrix(X_test)
    y_pred_train = model.predict(dtrain)
    y_pred_test = model.predict(dtest)
    
    # Evaluate the model
    train_metrics, test_metrics = evaluate_model(
        y_train, y_pred_train, y_test, y_pred_test, "XGBoost"
    )
    
    # Get feature importance
    importance_scores = model.get_score(importance_type='gain')
    
    # Convert to a list of (feature, importance) tuples and sort
    importance_tuples = [(feature_names[int(f.split('f')[1])], importance) 
                          for f, importance in importance_scores.items()]
    importance_tuples.sort(key=lambda x: x[1], reverse=True)
    
    # Plot feature importance
    plot_feature_importance(importance_tuples, "XGBoost", output_dir)
    
    # Plot predictions
    plot_predictions(y_test, y_pred_test, "XGBoost", output_dir)
    
    # Plot residuals
    plot_residuals(y_test, y_pred_test, "XGBoost", output_dir)
    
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
    save_predictions_to_csv(y_test, y_pred_test, test_dates, "xgboost", output_dir)
    
    # Save the model
    model_path = os.path.join(output_dir, "xgboost_model.json")
    model.save_model(model_path)
    print(f"XGBoost model training and evaluation complete!")
    print(f"Model and results saved to {output_dir}")
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'Metric': list(train_metrics.keys()),
        'Training': list(train_metrics.values()),
        'Testing': list(test_metrics.values())
    })
    metrics_df.to_csv(os.path.join(output_dir, "xgboost_metrics.csv"), index=False)
    
    return 0

if __name__ == "__main__":
    main()
