#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - TPOT AutoML Model

This script uses TPOT (Tree-based Pipeline Optimization Tool) to automatically
discover the best machine learning pipeline for predicting Brisbane River water levels.

TPOT uses genetic programming to optimize machine learning pipelines, exploring
various preprocessing steps, model types, and hyperparameters.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time

# Import TPOT - you may need to install it with: pip install tpot
try:
    from tpot import TPOTRegressor
except ImportError:
    print("TPOT not installed. Installing now...")
    import subprocess
    subprocess.check_call(["pip", "install", "tpot"])
    from tpot import TPOTRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import evaluation functions from common module
from model_evaluation import evaluate_model, plot_predictions, plot_residuals

def train_tpot(X_train, y_train, generations=5, population_size=50, max_time_mins=5):
    """
    Train a TPOT AutoML model.
    
    Args:
        X_train: Training feature matrix
        y_train: Training target vector
        generations: Number of generations to evolve the pipeline
        population_size: Number of pipelines in each generation
        max_time_mins: Maximum time in minutes to optimize the pipeline
        
    Returns:
        Trained TPOT model
    """
    print("Training TPOT AutoML model...")
    print(f"This may take some time (max {max_time_mins} minutes)...")
    start_time = time.time()
    
    # Initialize TPOT with conservative settings for runtime
    tpot = TPOTRegressor(
        generations=generations,
        population_size=population_size,
        verbosity=2,
        random_state=42,
        max_time_mins=max_time_mins,
        n_jobs=-1,  # Use all available cores
        config_dict='TPOT sparse',  # Use a smaller search space for faster results
    )
    
    # Fit TPOT to find the best pipeline
    tpot.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    print(f"TPOT optimization completed in {training_time:.2f} seconds")
    print(f"Best pipeline: {tpot.fitted_pipeline_}")
    
    # Export the best pipeline to a Python script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    export_path = os.path.join(script_dir, "tpot_exported_pipeline.py")
    tpot.export(export_path)
    print(f"Best pipeline exported to {export_path}")
    
    return tpot

def get_feature_importance(model, feature_names):
    """
    Get feature importance from the TPOT model if available.
    
    Args:
        model: Trained TPOT model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature names and importance scores, or None if not available
    """
    # Try to extract feature importance if the final estimator supports it
    try:
        # Get the final estimator from the TPOT pipeline
        final_estimator = model.fitted_pipeline_[-1]
        
        # Check if it has feature_importances_ attribute
        if hasattr(final_estimator, 'feature_importances_'):
            importances = final_estimator.feature_importances_
            
            # Create DataFrame
            feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            })
            
            # Sort by importance
            feature_importance = feature_importance.sort_values('Importance', ascending=False)
            
            return feature_importance
    except:
        pass
    
    # Return None if feature importance is not available
    print("Feature importance not available for this pipeline")
    return None

def main():
    """Main function to train and evaluate the TPOT model."""
    print("=== Brisbane River Water Level Prediction - TPOT AutoML Model ===")
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "ml_scripts", "processed_data")
    output_dir = os.path.join(base_dir, "ml_scripts", "model_results")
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
    
    # Train the model
    # Note: Using conservative settings to limit runtime
    # Increase generations and population_size for better results
    tpot_model = train_tpot(
        X_train, 
        y_train, 
        generations=5,
        population_size=20,
        max_time_mins=10
    )
    
    # Make predictions
    y_pred_train = tpot_model.predict(X_train)
    y_pred_test = tpot_model.predict(X_test)
    
    # Evaluate the model
    train_metrics, test_metrics = evaluate_model(
        y_train, y_pred_train, y_test, y_pred_test, "TPOT AutoML"
    )
    
    # Get feature importance if available
    feature_importance = get_feature_importance(tpot_model, feature_names)
    if feature_importance is not None:
        # Save feature importance to CSV
        feature_importance.to_csv(os.path.join(output_dir, "tpot_feature_importance.csv"), index=False)
        
        # Plot feature importance (top 15 features)
        plt.figure(figsize=(12, 8))
        plt.barh(feature_importance['Feature'].head(15)[::-1], feature_importance['Importance'].head(15)[::-1])
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.title('TPOT Feature Importance (Top 15)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "tpot_feature_importance.png"), dpi=300)
        plt.close()
        print(f"Feature importance plot saved to {os.path.join(output_dir, 'tpot_feature_importance.png')}")
    
    # Plot predictions
    plot_predictions(
        y_test, y_pred_test, 
        "TPOT AutoML Predictions", 
        os.path.join(output_dir, "tpot_predictions.png")
    )
    
    # Plot residuals
    plot_residuals(
        y_test, y_pred_test,
        "TPOT AutoML Residuals Analysis",
        os.path.join(output_dir, "tpot_residuals.png")
    )
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'Metric': list(train_metrics.keys()),
        'Training': list(train_metrics.values()),
        'Testing': list(test_metrics.values())
    })
    metrics_df.to_csv(os.path.join(output_dir, "tpot_metrics.csv"), index=False)
    
    # Save model
    joblib.dump(tpot_model, os.path.join(output_dir, "tpot_model.pkl"))
    
    print("TPOT AutoML model training and evaluation complete!")
    print(f"Model and results saved to {output_dir}")

if __name__ == "__main__":
    main()
