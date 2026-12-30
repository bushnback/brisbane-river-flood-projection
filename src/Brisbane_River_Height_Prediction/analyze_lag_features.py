#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analyze lag features in the Brisbane River flood prediction model
and determine which ones are most important.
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

# Load Random Forest model (best generalizing model)
try:
    rf_model = joblib.load(os.path.join(model_results_dir, "random_forest_model.pkl"))
    importances = rf_model.feature_importances_
    
    # Create DataFrame with feature importance
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    # Print overall feature importance
    print("Top 15 features by importance:")
    print(feature_importance.head(15).to_string(index=False))
    
    # Filter for lag features
    lag_features = feature_importance[feature_importance['Feature'].str.contains('lag')]
    print("\nLag features by importance:")
    print(lag_features.to_string(index=False))
    
    # Group lag features by type
    lag_types = {
        'Rainfall': lag_features[lag_features['Feature'].str.contains('Rainfall')],
        'Tributary Levels': lag_features[lag_features['Feature'].str.contains('Level') & ~lag_features['Feature'].str.contains('Normalized')],
        'Normalized Levels': lag_features[lag_features['Feature'].str.contains('Normalized')],
        'Dam Levels': lag_features[lag_features['Feature'].str.contains('Dam')],
        'API': lag_features[lag_features['Feature'].str.contains('API')]
    }
    
    print("\nLag features by type:")
    for lag_type, features in lag_types.items():
        print(f"\n{lag_type}:")
        print(features.to_string(index=False))
    
    # Identify redundant lag features
    print("\nRecommended lag features to keep (based on importance and hydrological relevance):")
    
    # For each type, keep only the most important lag for each variable
    keep_features = []
    
    # For rainfall, keep the most important lag for each location
    for location in ['Rainfall', 'Ipswich_Rainfall', 'Wivenhoe_Rainfall']:
        location_lags = lag_features[lag_features['Feature'].str.contains(location)]
        if not location_lags.empty:
            top_lag = location_lags.iloc[0]['Feature']
            keep_features.append(top_lag)
            print(f"  - {top_lag} (most important rainfall lag for this location)")
    
    # For tributary levels, keep the most important lag for each tributary
    for tributary in ['Bremer_Level', 'Savages_Level', 'Lockyer_Level']:
        tributary_lags = lag_features[lag_features['Feature'].str.contains(tributary) & ~lag_features['Feature'].str.contains('Normalized')]
        if not tributary_lags.empty:
            top_lag = tributary_lags.iloc[0]['Feature']
            keep_features.append(top_lag)
            print(f"  - {top_lag} (most important level lag for this tributary)")
    
    # For dam levels, keep the most important lag
    dam_lags = lag_features[lag_features['Feature'].str.contains('Dam')]
    if not dam_lags.empty:
        top_lag = dam_lags.iloc[0]['Feature']
        keep_features.append(top_lag)
        print(f"  - {top_lag} (most important dam level lag)")
    
    # For API, keep the most important lag
    api_lags = lag_features[lag_features['Feature'].str.contains('API')]
    if not api_lags.empty:
        top_lag = api_lags.iloc[0]['Feature']
        keep_features.append(top_lag)
        print(f"  - {top_lag} (most important API lag)")
    
    # Identify features to remove
    remove_features = lag_features[~lag_features['Feature'].isin(keep_features)]['Feature'].tolist()
    
    # Also remove all normalized lag features (redundant with level lags)
    normalized_lags = lag_features[lag_features['Feature'].str.contains('Normalized')]['Feature'].tolist()
    for feature in normalized_lags:
        if feature not in remove_features:
            remove_features.append(feature)
    
    print("\nRecommended lag features to remove:")
    for feature in remove_features:
        print(f"  - {feature}")
    
    print(f"\nTotal lag features: {len(lag_features)}")
    print(f"Lag features to keep: {len(keep_features)}")
    print(f"Lag features to remove: {len(remove_features)}")
    
    # Save the results to a file for reference
    with open(os.path.join(base_dir, "lag_feature_analysis.txt"), "w") as f:
        f.write("Lag Feature Analysis for Brisbane River Flood Prediction\n\n")
        f.write("Lag features to keep:\n")
        for feature in keep_features:
            f.write(f"  - {feature}\n")
        f.write("\nLag features to remove:\n")
        for feature in remove_features:
            f.write(f"  - {feature}\n")
    
    print(f"\nAnalysis saved to {os.path.join(base_dir, 'lag_feature_analysis.txt')}")
    
except FileNotFoundError:
    print("Random Forest model not found. Please run the ML pipeline first.")
    exit(1)
