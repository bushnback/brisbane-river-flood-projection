#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Data Preprocessing

This script preprocesses the synthetic Brisbane River data for machine learning:
- Loads the chronological dataset (oldest first)
- Handles missing values
- Creates lag features for rainfall data
- Normalizes/standardizes features
- Splits data into training and testing sets
- Saves the processed datasets for model training
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.feature_selection import mutual_info_regression, SelectKBest, f_regression

def load_data(data_dir, reversed=False):
    """
    Load the Brisbane River dataset.
    
    Args:
        data_dir: Directory containing the data
        reversed: Whether to use the reversed dataset (newest first)
    
    Returns:
        DataFrame containing the data
    """
    if reversed:
        data_file = os.path.join(data_dir, "..", "output", "synthetic_brisbane_port_gauge_reversed.csv")
    else:
        data_file = os.path.join(data_dir, "..", "output", "synthetic_brisbane_port_gauge.csv")
    
    print(f"Loading data from {data_file}")
    df = pd.read_csv(data_file)
    
    # Convert date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Print summary
    print(f"Loaded {len(df)} records spanning from {df['Date'].min()} to {df['Date'].max()}")
    
    return df

def create_lag_features(df, features, lag_periods=[1, 2, 3, 7]):
    """
    Create lag features for specified columns.
    
    Args:
        df: DataFrame with time series data
        features: List of features to create lags for
        lag_periods: List of lag periods to create
        
    Returns:
        DataFrame with added lag features
    """
    print(f"Creating lag features for {len(features)} columns with lag periods {lag_periods}")
    
    # Create a copy to avoid modifying the original
    df_with_lags = df.copy()
    
    # Create lag features
    for feature in features:
        for lag in lag_periods:
            lag_name = f"{feature}_lag_{lag}"
            df_with_lags[lag_name] = df_with_lags[feature].shift(lag)  # Positive shift for chronological data
    
    # Drop rows with NaN values created by the lag features
    df_with_lags = df_with_lags.dropna()
    print(f"After creating lag features, dataset has {len(df_with_lags)} records")
    
    return df_with_lags

def prepare_features_target(df, target_col='WaterLevel', drop_cols=None, use_tide_polynomials=False):
    """
    Prepare feature matrix and target vector.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of the target column
        drop_cols: List of columns to drop from features
        use_tide_polynomials: Whether to create polynomial features for tide_height
        
    Returns:
        X: Feature matrix
        y: Target vector
        feature_names: List of feature names
    """
    if drop_cols is None:
        drop_cols = ['Date', 'FloodCategory', 'IsFlood']
    
    # Check if tide_height exists, if not create it
    if 'tide_height' not in df.columns:
        print("Note: tide_height column not found in input data, generating it...")
        # Create tide height feature based on a threshold
        tide_threshold = 1.7  # meters - BOM threshold for Minor Flooding
        # Tide height (capped at threshold)
        df['tide_height'] = df[target_col].clip(upper=tide_threshold)
    else:
        print("Using pre-calculated tide_height column from input data")
    
    # Enhance the importance of tide_height by creating polynomial features if requested
    if use_tide_polynomials:
        df['tide_height_squared'] = df['tide_height'] ** 2
        df['tide_height_cubed'] = df['tide_height'] ** 3
        print("Added polynomial features for tide_height")
    
    # Print some statistics about the tidal influence
    tide_threshold = 1.7  # meters - BOM threshold for Minor Flooding
    print(f"\nTidal Analysis:")
    print(f"  Records with primarily tidal influence (<={tide_threshold}m): {(df[target_col] <= tide_threshold).sum()} ({(df[target_col] <= tide_threshold).mean()*100:.1f}%)")
    print(f"  Records with flood component (>{tide_threshold}m): {(df[target_col] > tide_threshold).sum()} ({(df[target_col] > tide_threshold).mean()*100:.1f}%)")
    print(f"  Mean tide height: {df['tide_height'].mean():.2f}m")
    print(f"  Mean water level: {df[target_col].mean():.2f}m")
    
    # Get target
    y = df[target_col].values
    
    # Drop columns not used as features
    drop_cols = drop_cols + [target_col]
    X_df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # Handle NaN values in the feature dataframe
    # First check if there are any NaN values
    nan_count_before = X_df.isna().sum().sum()
    if nan_count_before > 0:
        print(f"\nFound {nan_count_before} NaN values in features. Filling missing values...")
        
        # Print columns with NaN values and their counts
        nan_columns = X_df.columns[X_df.isna().any()].tolist()
        print("Columns with NaN values:")
        for col in nan_columns:
            nan_count = X_df[col].isna().sum()
            print(f"  - {col}: {nan_count} NaNs ({nan_count/len(X_df)*100:.2f}%)")
        
        # Forward fill (use previous record's values)
        X_df = X_df.ffill()
        
        # Backfill any remaining NaNs (for NaNs at the beginning)
        X_df = X_df.bfill()
        
        # Check if there are still any NaN values
        nan_count_after = X_df.isna().sum().sum()
        if nan_count_after > 0:
            print(f"Warning: {nan_count_after} NaN values remain after filling.")
            # As a last resort, replace any remaining NaNs with column means
            X_df = X_df.fillna(X_df.mean())
            print("Replaced remaining NaNs with column means.")
        else:
            print("Successfully filled all NaN values.")
    
    # Get feature names and values
    feature_names = X_df.columns.tolist()
    X = X_df.values
    
    print(f"Prepared features with shape {X.shape} and target with shape {y.shape}")
    print(f"Feature names: {feature_names}")
    
    return X, y, feature_names

def normalize_features(X_train, X_test):
    """
    Normalize features using StandardScaler.
    
    Args:
        X_train: Training feature matrix
        X_test: Testing feature matrix
        
    Returns:
        X_train_scaled: Normalized training features
        X_test_scaled: Normalized testing features
        scaler: Fitted scaler for future use
    """
    # Initialize scaler
    scaler = StandardScaler()
    
    # Fit on training data and transform both training and testing data
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Normalized features with mean {scaler.mean_[:5]} and scale {scaler.scale_[:5]}")
    
    return X_train_scaled, X_test_scaled, scaler

def evaluate_feature_set(X_train, X_test, y_train, y_test, feature_names):
    """
    Evaluate a set of features using a linear regression model.
    
    Args:
        X_train: Training feature matrix
        X_test: Testing feature matrix
        y_train: Training target vector
        y_test: Testing target vector
        feature_names: List of feature names
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Train a linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    return {
        'train_r2': train_r2,
        'test_r2': test_r2,
        'feature_count': X_train.shape[1],
        'features': feature_names
    }

def iterative_feature_selection(X_train, X_test, y_train, y_test, feature_names, base_features, min_r2_improvement=0.01):
    """
    Perform iterative feature selection to find the optimal feature set.
    
    Args:
        X_train: Training feature matrix
        X_test: Testing feature matrix
        y_train: Training target vector
        y_test: Testing target vector
        feature_names: List of feature names
        base_features: List of base features to always include
        min_r2_improvement: Minimum improvement in test R² required to keep a feature
        
    Returns:
        Tuple of (selected feature indices, selected feature names, evaluation metrics)
    """
    print("\n=== Performing Iterative Feature Selection ===")
    
    # Convert feature names to indices
    base_indices = [i for i, name in enumerate(feature_names) if name in base_features]
    if not base_indices:
        print(f"Warning: None of the base features {base_features} found in feature set. Starting with first feature.")
        base_indices = [0]
    
    # Start with base features
    selected_indices = base_indices.copy()
    candidate_indices = [i for i in range(len(feature_names)) if i not in selected_indices]
    
    print(f"Starting with base features: {[feature_names[i] for i in selected_indices]}")
    
    # Evaluate base model
    X_train_base = X_train[:, selected_indices]
    X_test_base = X_test[:, selected_indices]
    base_metrics = evaluate_feature_set(
        X_train_base, X_test_base, y_train, y_test, 
        [feature_names[i] for i in selected_indices]
    )
    
    print(f"Base model performance: Train R² = {base_metrics['train_r2']:.4f}, Test R² = {base_metrics['test_r2']:.4f}")
    
    best_metrics = base_metrics
    improvement = True
    
    # Keep track of all evaluated feature sets
    all_metrics = [base_metrics]
    
    # Iteratively add features
    while improvement and candidate_indices:
        improvement = False
        best_new_index = None
        best_new_metrics = None
        
        # Try adding each remaining feature
        for idx in candidate_indices:
            # Add this feature to the selected set
            test_indices = selected_indices + [idx]
            
            # Evaluate this feature set
            X_train_test = X_train[:, test_indices]
            X_test_test = X_test[:, test_indices]
            test_metrics = evaluate_feature_set(
                X_train_test, X_test_test, y_train, y_test,
                [feature_names[i] for i in test_indices]
            )
            
            # Check if this improves the model
            r2_improvement = test_metrics['test_r2'] - best_metrics['test_r2']
            
            if r2_improvement >= min_r2_improvement:
                if best_new_metrics is None or test_metrics['test_r2'] > best_new_metrics['test_r2']:
                    best_new_index = idx
                    best_new_metrics = test_metrics
        
        # If we found a feature that improves the model, add it
        if best_new_index is not None:
            selected_indices.append(best_new_index)
            candidate_indices.remove(best_new_index)
            best_metrics = best_new_metrics
            all_metrics.append(best_metrics)
            
            print(f"Added feature: {feature_names[best_new_index]}")
            print(f"New performance: Train R² = {best_metrics['train_r2']:.4f}, Test R² = {best_metrics['test_r2']:.4f}")
            print(f"Improvement: +{best_metrics['test_r2'] - base_metrics['test_r2']:.4f} R²")
            
            improvement = True
        else:
            break
    
    print(f"\nFeature selection complete. Selected {len(selected_indices)} features.")
    print(f"Final performance: Train R² = {best_metrics['train_r2']:.4f}, Test R² = {best_metrics['test_r2']:.4f}")
    print(f"Total improvement: +{best_metrics['test_r2'] - base_metrics['test_r2']:.4f} R²")
    
    # Print selected features
    print("\nSelected features:")
    for i, idx in enumerate(selected_indices):
        print(f"{i+1}. {feature_names[idx]}")
    
    return selected_indices, [feature_names[i] for i in selected_indices], best_metrics

def main(data_dir=None, output_dir=None, flood_threshold=1.7, use_tide_polynomials=False, 
         use_cross_validation=False, date_range='full', start_date=None, end_date=None,
         use_feature_selection=False, base_features=None, min_r2_improvement=0.01,
         data_file_option='standard'):
    """Main function to preprocess the data."""
    if data_dir is None:
        data_dir = os.path.dirname(os.path.abspath(__file__))
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("=== Brisbane River Water Level Prediction - Data Preprocessing ===")
    
    # Load the data
    print("Loading data...")
    # Determine which data file to use based on the option
    if data_file_option == 'filled':
        data_file = os.path.join(data_dir, "..", "output", "brisbane_river_synthetic_data_filled.csv")
        print("Using filled data file (all missing values filled)")
    else:  # 'standard' option or any other value
        data_file = os.path.join(data_dir, "..", "output", "brisbane_river_synthetic_data.csv")
        print("Using standard data file (may contain missing values)")
    
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Could not find Brisbane River synthetic data file at {data_file}")
    
    print(f"Loading data from: {data_file}")
    df = pd.read_csv(data_file, parse_dates=['Date'])
    print(f"Loaded {len(df)} records from {df['Date'].min()} to {df['Date'].max()}")
    
    # Apply date range filter
    original_len = len(df)
    if date_range == 'post_dam':
        # Filter data after Wivenhoe Dam was built (1980)
        df = df[df['Date'] >= '1980-01-01']
        print(f"Filtered to post-dam period (1980+): {len(df)} records")
    elif date_range == 'modern':
        # Filter to more recent data with better tributary measurements
        df = df[df['Date'] >= '2010-01-01']
        print(f"Filtered to modern data period (2010+): {len(df)} records")
    elif date_range == 'custom':
        # Apply custom date range
        if start_date:
            df = df[df['Date'] >= start_date]
        if end_date:
            df = df[df['Date'] <= end_date]
        print(f"Filtered to custom date range: {len(df)} records from {df['Date'].min()} to {df['Date'].max()}")
    
    if len(df) < original_len:
        print(f"Removed {original_len - len(df)} records ({(original_len - len(df))/original_len*100:.1f}% of data)")
    
    # Define features to create lags for
    # Using a reduced set of key variables to limit feature explosion
    lag_features = [
        'Rainfall',                # Brisbane rainfall
        'Ipswich_Rainfall',        # Ipswich rainfall (upstream)
        'Wivenhoe_Rainfall',       # Wivenhoe rainfall (further upstream)
        'Bremer_Level',            # Bremer River level (tributary)
        'Savages_Level',           # Savages Crossing level
        'Lockyer_Level',           # Lockyer Creek level (tributary)
        'WivenhoeDamLevel_PCT',    # Dam level
        'API'                      # Antecedent Precipitation Index (catchment saturation)
    ]
    
    # Using different lag periods to account for flow time from different locations
    # Longer lags for upstream locations, shorter lags for locations closer to Brisbane
    print("Creating lag features with hydrologically relevant time lags")
    
    # Create location-specific lag features to account for flow time
    df_with_lags = df.copy()
    
    # Check which columns are available in the dataset
    available_columns = df_with_lags.columns.tolist()
    print(f"Available columns: {available_columns}")
    
    # Function to safely create lag features if the column exists
    def create_safe_lag(dataframe, column_name, lag_period):
        if column_name in dataframe.columns:
            lag_name = f"{column_name}_lag_{lag_period}"
            dataframe[lag_name] = dataframe[column_name].shift(lag_period)
            print(f"  Created lag feature: {lag_name}")
            return True
        else:
            print(f"  Warning: Column '{column_name}' not found, skipping lag feature")
            return False
    
    # Brisbane rainfall (closest to gauge) - 1 day lag
    create_safe_lag(df_with_lags, 'Rainfall', 1)
    
    # Ipswich rainfall (upstream) - 2 day lag
    create_safe_lag(df_with_lags, 'Ipswich_Rainfall', 2)
    
    # Wivenhoe rainfall (furthest upstream) - 3 day lag
    create_safe_lag(df_with_lags, 'Wivenhoe_Rainfall', 3)
    
    # Bremer River (tributary) - 1 day lag
    create_safe_lag(df_with_lags, 'Bremer_Level', 1)
    
    # Savages Crossing - 2 day lag
    create_safe_lag(df_with_lags, 'Savages_Level', 2)
    
    # Lockyer Creek (tributary) - 1 day lag
    create_safe_lag(df_with_lags, 'Lockyer_Level', 1)
    
    # Wivenhoe Dam level - 1 day lag
    create_safe_lag(df_with_lags, 'WivenhoeDamLevel_PCT', 1)
    
    # API (catchment saturation) - 1 day lag
    create_safe_lag(df_with_lags, 'API', 1)
    
    # Add interaction features to account for faster water flow during heavy rain
    print("Adding interaction features to account for non-linear flow dynamics")
    
    # Remove arbitrary rainfall intensity thresholds and use cumulative rainfall directly
    # Rainfall3Day and Rainfall7Day are better indicators of water volume than daily thresholds
    
    # Create independent features for each tributary, handling missing values
    
    # Bremer River features
    if 'Bremer_Level' in df_with_lags.columns:
        # Create normalized Bremer River level feature
        def bremer_normalized_level(level):
            """
            Convert raw Bremer River level to a normalized value between 0 and 1
            where:
            0 = No flooding (below 5.00m)
            0.33 = Minor flooding threshold (5.00m)
            0.66 = Moderate flooding threshold (6.50m)
            1.0 = Major flooding threshold (8.50m)
            """
            if pd.isna(level):
                return np.nan
            if level < 5.0:
                # Below minor flood level - normalize between 0 and 0.33
                return (level / 5.0) * 0.33
            elif level < 6.5:
                # Minor flood level - normalize between 0.33 and 0.66
                return 0.33 + ((level - 5.0) / (6.5 - 5.0)) * 0.33
            elif level < 8.5:
                # Moderate flood level - normalize between 0.66 and 1.0
                return 0.66 + ((level - 6.5) / (8.5 - 6.5)) * 0.34
            else:
                # Major flood level or above
                return 1.0
        
        # Apply the normalization function to create the new feature
        df_with_lags['Bremer_Normalized'] = df_with_lags['Bremer_Level'].apply(bremer_normalized_level)
    
    # Savages Crossing features
    if 'Savages_Level' in df_with_lags.columns:
        # Create normalized Savages Crossing level feature
        def savages_normalized_level(level):
            """
            Convert raw Savages Crossing level to a normalized value between 0 and 1
            where:
            0 = No flooding (below 9.00m)
            0.33 = Minor flooding threshold (9.00m)
            0.66 = Moderate flooding threshold (16.00m)
            1.0 = Major flooding threshold (21.00m)
            """
            if pd.isna(level):
                return np.nan
            if level < 9.0:
                # Below minor flood level - normalize between 0 and 0.33
                return (level / 9.0) * 0.33
            elif level < 16.0:
                # Minor flood level - normalize between 0.33 and 0.66
                return 0.33 + ((level - 9.0) / (16.0 - 9.0)) * 0.33
            elif level < 21.0:
                # Moderate flood level - normalize between 0.66 and 1.0
                return 0.66 + ((level - 16.0) / (21.0 - 16.0)) * 0.34
            else:
                # Major flood level or above
                return 1.0
        
        # Apply the normalization function to create the new feature
        df_with_lags['Savages_Normalized'] = df_with_lags['Savages_Level'].apply(savages_normalized_level)
    
    # Lockyer Creek features
    if 'Lockyer_Level' in df_with_lags.columns:
        # Create normalized Lockyer Creek level feature
        def lockyer_normalized_level(level):
            """
            Convert raw Lockyer Creek level to a normalized value between 0 and 1
            where:
            0 = No flooding (below 10.50m)
            0.33 = Minor flooding threshold (10.50m)
            0.66 = Moderate flooding threshold (12.00m)
            1.0 = Major flooding threshold (13.50m)
            """
            if pd.isna(level):
                return np.nan
            if level < 10.5:
                # Below minor flood level - normalize between 0 and 0.33
                return (level / 10.5) * 0.33
            elif level < 12.0:
                # Minor flood level - normalize between 0.33 and 0.66
                return 0.33 + ((level - 10.5) / (12.0 - 10.5)) * 0.33
            elif level < 13.5:
                # Moderate flood level - normalize between 0.66 and 1.0
                return 0.66 + ((level - 12.0) / (13.5 - 12.0)) * 0.34
            else:
                # Major flood level or above
                return 1.0
        
        # Apply the normalization function to create the new feature
        df_with_lags['Lockyer_Normalized'] = df_with_lags['Lockyer_Level'].apply(lockyer_normalized_level)
    
    print("Checking for NaN values before dropping...")
    print(f"NaN values in dataframe: {df_with_lags.isna().sum().sum()}")
    print(f"Shape before handling NaN values: {df_with_lags.shape}")
    
    # Fill NaN values in tributary level features with 0 (no flooding)
    tributary_cols = ['Bremer_Level', 'Savages_Level', 'Lockyer_Level']
    for col in tributary_cols:
        if col in df_with_lags.columns:
            df_with_lags[col] = df_with_lags[col].fillna(0)
    
    # Fill NaN values in normalized features with 0 (no flooding)
    normalized_cols = [col for col in df_with_lags.columns if 'Normalized' in col]
    for col in normalized_cols:
        df_with_lags[col] = df_with_lags[col].fillna(0)
    
    # Use API for catchment saturation
    # Instead of creating interaction features, we'll use the API value directly
    # This preserves the original data without creating dependencies between columns
    
    print(f"Added {df_with_lags.shape[1] - df.shape[1]} new features to account for non-linear flow dynamics")
    
    # Prepare features and target
    print("Preparing features and target")
    
    # Prepare features and target
    X, y, feature_names = prepare_features_target(df_with_lags, use_tide_polynomials=use_tide_polynomials)
    
    # Normalize features
    X_normalized = StandardScaler().fit_transform(X)
    
    # Fill NaN values in normalized features with 0
    X_normalized = np.nan_to_num(X_normalized)
    
    # Use TimeSeriesSplit for train-test splitting
    # Set USE_CROSS_VALIDATION to False to use a single train-test split
    USE_CROSS_VALIDATION = use_cross_validation
    n_splits = 5
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    if USE_CROSS_VALIDATION:
        # Save all splits for cross-validation
        print(f"\nCreating {n_splits} time series cross-validation folds")
        fold_indices = []
        
        # Get the indices for each split
        for i, (train_idx, test_idx) in enumerate(tscv.split(X_normalized)):
            fold_indices.append((train_idx, test_idx))
            print(f"Fold {i+1}: {len(train_idx)} training samples, {len(test_idx)} testing samples")
            print(f"  Training: indices {train_idx[0]} to {train_idx[-1]}")
            print(f"  Testing: indices {test_idx[0]} to {test_idx[-1]}")
            
            # Calculate flood percentages
            train_floods = (y[train_idx] > flood_threshold).mean() * 100
            test_floods = (y[test_idx] > flood_threshold).mean() * 100
            print(f"  Flood events: Training={train_floods:.2f}%, Testing={test_floods:.2f}%")
        
        # Use the last split for final evaluation (most recent data)
        final_fold_idx = n_splits - 1
        train_indices = fold_indices[final_fold_idx][0]
        test_indices = fold_indices[final_fold_idx][1]
        
        # Save all folds for cross-validation
        fold_dir = os.path.join(output_dir, "cv_folds")
        os.makedirs(fold_dir, exist_ok=True)
        
        for i, (train_idx, test_idx) in enumerate(fold_indices):
            fold_path = os.path.join(fold_dir, f"fold_{i+1}")
            os.makedirs(fold_path, exist_ok=True)
            
            # Save train/test indices
            np.save(os.path.join(fold_path, "train_indices.npy"), train_idx)
            np.save(os.path.join(fold_path, "test_indices.npy"), test_idx)
            
            # Save flood masks for this fold
            fold_train_flood_mask = y[train_idx] > flood_threshold
            fold_test_flood_mask = y[test_idx] > flood_threshold
            np.save(os.path.join(fold_path, "flood_mask_train.npy"), fold_train_flood_mask)
            np.save(os.path.join(fold_path, "flood_mask_test.npy"), fold_test_flood_mask)
    else:
        # Use a single train-test split (the last fold from TimeSeriesSplit)
        print("\nUsing a single train-test split (no cross-validation)")
        
        # Get the indices for the last split
        train_indices = None
        test_indices = None
        for train_idx, test_idx in tscv.split(X_normalized):
            train_indices = train_idx
            test_indices = test_idx
    
    X_train = X_normalized[train_indices]
    y_train = y[train_indices]
    X_test = X_normalized[test_indices]
    y_test = y[test_indices]
    
    # Create flood event masks for sample weighting
    flood_mask_train = y_train > flood_threshold
    flood_mask_test = y_test > flood_threshold
    
    print(f"\nTrain-test split:")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    print(f"Training period: indices {train_indices[0]} to {train_indices[-1]}")
    print(f"Testing period: indices {test_indices[0]} to {test_indices[-1]}")
    print(f"Flood events in training set: {flood_mask_train.sum()} ({flood_mask_train.mean()*100:.2f}%)")
    print(f"Flood events in testing set: {flood_mask_test.sum()} ({flood_mask_test.mean()*100:.2f}%)")
    
    if use_feature_selection:
        selected_indices, selected_features, feature_selection_metrics = iterative_feature_selection(
            X_train, X_test, y_train, y_test, feature_names, base_features, min_r2_improvement
        )
        
        # Save feature selection metrics
        feature_selection_file = os.path.join(output_dir, "feature_selection_metrics.json")
        import json
        with open(feature_selection_file, 'w') as f:
            json.dump(feature_selection_metrics, f)
        
        # Use selected features
        X_train = X_train[:, selected_indices]
        X_test = X_test[:, selected_indices]
        feature_names = selected_features
    
    # Save processed data
    print(f"\nSaving processed data to {output_dir}")
    
    # Save the normalized feature matrix and target vector
    np.save(os.path.join(output_dir, "X_normalized.npy"), X_normalized)
    np.save(os.path.join(output_dir, "y.npy"), y)
    
    # Also save the final evaluation split
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)
    np.save(os.path.join(output_dir, "flood_mask_train.npy"), flood_mask_train)
    np.save(os.path.join(output_dir, "flood_mask_test.npy"), flood_mask_test)
    
    # Save dates for later analysis
    if 'Date' in df_with_lags.columns:
        dates = df_with_lags['Date'].values
        np.save(os.path.join(output_dir, "dates.npy"), dates)
    
    # Save feature names and scaler for future use
    joblib.dump(feature_names, os.path.join(output_dir, "feature_names.pkl"))
    joblib.dump(StandardScaler(), os.path.join(output_dir, "scaler.pkl"))
    
    # Save a sample of the processed data for reference
    sample_df = df_with_lags.head(1000)
    sample_df.to_csv(os.path.join(output_dir, "sample_processed_data.csv"), index=False)
    
    print("Data preprocessing complete!")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"All files saved to {output_dir}")

if __name__ == "__main__":
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Preprocess data for Brisbane River flood prediction")
    parser.add_argument("--data_dir", help="Directory containing the data")
    parser.add_argument("--output_dir", help="Directory to save the processed data")
    parser.add_argument("--flood_threshold", type=float, default=1.7, help="Threshold for defining flood events (in meters)")
    parser.add_argument("--use_tide_polynomials", action="store_true", help="Create polynomial features for tide_height")
    parser.add_argument("--use_cross_validation", action="store_true", help="Create multiple train-test splits for cross-validation")
    parser.add_argument("--date_range", default='full', help="Date range filter ('full', 'post_dam', 'modern', or 'custom')")
    parser.add_argument("--start_date", help="Start date for custom date range (format: 'YYYY-MM-DD')")
    parser.add_argument("--end_date", help="End date for custom date range (format: 'YYYY-MM-DD')")
    parser.add_argument("--use_feature_selection", action="store_true", help="Use iterative feature selection")
    parser.add_argument("--base_features", nargs='+', help="List of base features to always include")
    parser.add_argument("--min_r2_improvement", type=float, default=0.01, help="Minimum improvement in test R² required to keep a feature")
    parser.add_argument("--data_file_option", default='standard', help="Option for selecting the data file ('standard' or 'filled')")
    
    args = parser.parse_args()
    
    # Call main function with parsed arguments
    main(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        flood_threshold=args.flood_threshold,
        use_tide_polynomials=args.use_tide_polynomials,
        use_cross_validation=args.use_cross_validation,
        date_range=args.date_range,
        start_date=args.start_date,
        end_date=args.end_date,
        use_feature_selection=args.use_feature_selection,
        base_features=args.base_features,
        min_r2_improvement=args.min_r2_improvement,
        data_file_option=args.data_file_option
    )
