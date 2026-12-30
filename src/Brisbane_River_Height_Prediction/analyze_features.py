#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analyze feature importance for Brisbane River flood prediction models
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
ml_dir = os.path.join(base_dir, "ml_scripts")
processed_data_dir = os.path.join(ml_dir, "processed_data")
model_results_dir = os.path.join(ml_dir, "model_results")

# Load feature names
feature_names = joblib.load(os.path.join(processed_data_dir, "feature_names.pkl"))
print(f"Loaded {len(feature_names)} features")

# Load models
rf_model_path = os.path.join(model_results_dir, "random_forest_model.pkl")
xgb_model_path = os.path.join(model_results_dir, "xgboost_model.json")
lr_model_path = os.path.join(model_results_dir, "linear_regression_model.pkl")

# Analyze Random Forest feature importance
if os.path.exists(rf_model_path):
    print("\nRandom Forest Feature Importance:")
    rf_model = joblib.load(rf_model_path)
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Create DataFrame for easier analysis
    rf_importance_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices],
        'Importance': importances[indices]
    })
    
    # Print top 20 features
    print(rf_importance_df.head(20).to_string())
    
    # Save to CSV
    rf_importance_df.to_csv(os.path.join(base_dir, "rf_feature_importance.csv"), index=False)
    
    # Check tide_height importance
    tide_idx = feature_names.index('tide_height') if 'tide_height' in feature_names else -1
    if tide_idx >= 0:
        tide_rank = list(indices).index(tide_idx) + 1
        print(f"\nTide height rank: {tide_rank} of {len(feature_names)} (Importance: {importances[tide_idx]:.4f})")
else:
    print("Random Forest model not found")

# Analyze Linear Regression feature importance
if os.path.exists(lr_model_path):
    print("\nLinear Regression Feature Importance:")
    lr_model = joblib.load(lr_model_path)
    coeffs = np.abs(lr_model.coef_)
    indices = np.argsort(coeffs)[::-1]
    
    # Create DataFrame for easier analysis
    lr_importance_df = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices],
        'Importance': coeffs[indices]
    })
    
    # Print top 20 features
    print(lr_importance_df.head(20).to_string())
    
    # Save to CSV
    lr_importance_df.to_csv(os.path.join(base_dir, "lr_feature_importance.csv"), index=False)
    
    # Check tide_height importance
    tide_idx = feature_names.index('tide_height') if 'tide_height' in feature_names else -1
    if tide_idx >= 0:
        tide_rank = list(indices).index(tide_idx) + 1
        print(f"\nTide height rank: {tide_rank} of {len(feature_names)} (Coefficient: {coeffs[tide_idx]:.4f})")
else:
    print("Linear Regression model not found")

print("\nAnalysis complete. Feature importance saved to CSV files.")
