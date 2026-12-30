#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Save Models for Inference

This script prepares and saves the trained models for inference mode,
along with the necessary preprocessing components (scaler, feature names).
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

# Define XGBoost prediction function outside the main function
def xgb_predict_fn(model_path, X):
    """
    Prediction function for XGBoost model.
    
    Args:
        model_path: Path to the XGBoost model file
        X: Input features
        
    Returns:
        Predictions
    """
    model = xgb.Booster()
    model.load_model(model_path)
    dmatrix = xgb.DMatrix(X)
    return model.predict(dmatrix)

def main():
    """Main function to save models for inference."""
    print("=== Brisbane River Water Level Prediction - Save Models for Inference ===")
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_results_dir = os.path.join(base_dir, "ml_scripts", "model_results")
    inference_dir = os.path.join(base_dir, "inference")
    os.makedirs(inference_dir, exist_ok=True)
    
    # Load preprocessing components
    data_dir = os.path.join(base_dir, "ml_scripts", "processed_data")
    scaler = joblib.load(os.path.join(data_dir, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    # Save preprocessing components for inference
    joblib.dump(scaler, os.path.join(inference_dir, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(inference_dir, "feature_names.pkl"))
    
    # Load and save models
    models = {
        "linear_regression": os.path.join(model_results_dir, "linear_regression_model.pkl"),
        "random_forest": os.path.join(model_results_dir, "random_forest_model.pkl"),
        "xgboost": os.path.join(model_results_dir, "xgboost_model.json")
    }
    
    # Create a metadata dictionary to store information about each model
    model_metadata = {}
    
    for model_name, model_path in models.items():
        if os.path.exists(model_path):
            print(f"Processing {model_name} model...")
            
            if model_name == "xgboost":
                # For XGBoost, we need to load and save differently
                model = xgb.Booster()
                model.load_model(model_path)
                model.save_model(os.path.join(inference_dir, f"{model_name}_model.json"))
                
                # Save the model path for the prediction function
                model_file_path = os.path.join(inference_dir, f"{model_name}_model.json")
                
                # Save the model path for later use
                joblib.dump(model_file_path, os.path.join(inference_dir, f"{model_name}_model_path.pkl"))
                
                model_metadata[model_name] = {
                    "type": "xgboost",
                    "model_file": f"{model_name}_model.json",
                    "model_path_file": f"{model_name}_model_path.pkl"
                }
            else:
                # For scikit-learn models
                model = joblib.load(model_path)
                joblib.dump(model, os.path.join(inference_dir, f"{model_name}_model.pkl"))
                
                model_metadata[model_name] = {
                    "type": "sklearn",
                    "model_file": f"{model_name}_model.pkl"
                }
            
            print(f"Saved {model_name} model for inference")
        else:
            print(f"Warning: {model_name} model not found at {model_path}")
    
    # Save metadata
    joblib.dump(model_metadata, os.path.join(inference_dir, "model_metadata.pkl"))
    
    # Save a sample input for testing
    sample_input = {
        "rainfall_3day": 25.0,         # mm of rain in last 3 days
        "bremer_level": 5.0,           # meters
        "savages_level": 4.5,          # meters
        "wivenhoe_level": 75.0         # percent full
    }
    
    # Save sample input
    joblib.dump(sample_input, os.path.join(inference_dir, "sample_input.pkl"))
    
    # Create a README file with instructions
    readme_content = """# Brisbane River Height Prediction - Inference Models

This directory contains the trained models and preprocessing components needed for making
Brisbane River height predictions.

## Files

- `scaler.pkl`: StandardScaler for normalizing input features
- `feature_names.pkl`: Names of features expected by the models
- `linear_regression_model.pkl`: Trained Linear Regression model
- `random_forest_model.pkl`: Trained Random Forest model
- `xgboost_model.json`: Trained XGBoost model
- `model_metadata.pkl`: Metadata about the models
- `sample_input.pkl`: Sample input for testing

## Input Features

To make predictions, you need to provide the following features:

1. `rainfall_3day`: Rainfall in Brisbane in the last 3 days (mm)
2. `bremer_level`: Current Bremer River level (m)
3. `savages_level`: Current Savages Crossing level (m)
4. `wivenhoe_level`: Current Wivenhoe Dam level (% capacity)

## Making Predictions

See the `prediction_app.py` script for an example of how to use these models for making predictions.
"""
    
    with open(os.path.join(inference_dir, "README.md"), "w") as f:
        f.write(readme_content)
    
    print(f"\nAll models and components saved to {inference_dir}")
    print("You can now use these for inference in the prediction app.")

if __name__ == "__main__":
    main()
