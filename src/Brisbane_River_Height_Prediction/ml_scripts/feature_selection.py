#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Feature Selection

This script provides functions to select relevant features for the models
by filtering out redundant or low-importance features.
"""

import os
import numpy as np
import pandas as pd
import joblib

def filter_features(X_train, X_test, feature_names, exclude_patterns=None):
    """
    Filter features based on patterns to exclude.
    
    Args:
        X_train: Training feature matrix
        X_test: Testing feature matrix
        feature_names: List of feature names
        exclude_patterns: List of patterns to exclude (e.g., '_filled', '_Available')
        
    Returns:
        X_train_filtered: Filtered training features
        X_test_filtered: Filtered testing features
        filtered_feature_names: Filtered feature names
    """
    if exclude_patterns is None:
        exclude_patterns = ['_filled', '_Available']
    
    # Create mask for features to keep
    keep_mask = np.ones(len(feature_names), dtype=bool)
    
    # Identify features to exclude
    for i, feature in enumerate(feature_names):
        for pattern in exclude_patterns:
            if pattern in feature:
                keep_mask[i] = False
                break
    
    # Filter features
    X_train_filtered = X_train[:, keep_mask]
    X_test_filtered = X_test[:, keep_mask]
    filtered_feature_names = [feature_names[i] for i in range(len(feature_names)) if keep_mask[i]]
    
    # Print summary
    excluded_features = [feature_names[i] for i in range(len(feature_names)) if not keep_mask[i]]
    print(f"Excluded {len(excluded_features)} features: {', '.join(excluded_features)}")
    print(f"Kept {len(filtered_feature_names)} features")
    
    return X_train_filtered, X_test_filtered, filtered_feature_names

def main(data_dir=None, output_dir=None):
    """
    Apply feature selection to preprocessed data.
    
    Args:
        data_dir: Directory containing the processed data
        output_dir: Directory to save the filtered data
    """
    print("\n=== Brisbane River Water Level Prediction - Feature Selection ===")
    
    # Set default directories
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                               "ml_scripts", "processed_data")
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                 "ml_scripts", "processed_data")
    
    # Load the processed data
    print("Loading preprocessed data...")
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    feature_names = joblib.load(os.path.join(data_dir, "feature_names.pkl"))
    
    print(f"Loaded training data with shape {X_train.shape}")
    print(f"Loaded testing data with shape {X_test.shape}")
    
    # Define patterns to exclude
    exclude_patterns = ['_Level_filled', '_Available']
    
    # Filter features
    X_train_filtered, X_test_filtered, filtered_feature_names = filter_features(
        X_train, X_test, feature_names, exclude_patterns
    )
    
    # Save filtered data
    print(f"Saving filtered data to {output_dir}")
    np.save(os.path.join(output_dir, "X_train_filtered.npy"), X_train_filtered)
    np.save(os.path.join(output_dir, "X_test_filtered.npy"), X_test_filtered)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)  # Keep original y values
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)    # Keep original y values
    
    # Save filtered feature names
    joblib.dump(filtered_feature_names, os.path.join(output_dir, "filtered_feature_names.pkl"))
    
    print("Feature selection complete!")
    print(f"Original features: {len(feature_names)}")
    print(f"Filtered features: {len(filtered_feature_names)}")
    print(f"All files saved to {output_dir}")

if __name__ == "__main__":
    main()
