#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Train Best Models

This script trains and saves the best performing models for inference based on
the specified configurations from previous experiments.

The script trains three models:
1. Linear Regression with the best flood R² configuration
2. Random Forest with the best flood R² configuration
3. XGBoost with the best flood R² configuration

Models are saved to the inference directory for later use in the prediction app.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import time
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Configuration for the best models
BEST_MODELS_CONFIG = {
    "linear_regression": {
        "date_range": "post_dam",
        "flood_weight_factor": 1,
        "data_file_option": "filled",
        "base_features": ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 
                          'Savages_Level_lag_2', 'Bremer_Level_lag_3', 'Lockyer_Level_lag_1'],
        "flood_r2": 0.8318
    },
    "random_forest": {
        "date_range": "post_dam",
        "flood_weight_factor": 5,
        "data_file_option": "standard",
        "base_features": ['tide_height', 'Savages_Level', 'Bremer_Level', 'Savages_Normalized', 'Bremer_Normalized'],
        "flood_r2": 0.3174
    },
    "xgboost": {
        "date_range": "full",
        "flood_weight_factor": 1,
        "data_file_option": "filled",
        "base_features": ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 
                          'Wivenhoe_Level', 'Rainfall3Day', 'API', 'Savages_Level_lag_2', 'Bremer_Level_lag_3'],
        "flood_r2": -0.7180
    }
}

def load_data(data_file_option="standard"):
    """
    Load the Brisbane River dataset.
    
    Args:
        data_file_option: Which data file to use ('standard' or 'filled')
    
    Returns:
        DataFrame containing the data
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if data_file_option == "filled":
        data_file = os.path.join(base_dir, "output", "brisbane_river_synthetic_data_filled.csv")
        print(f"Using filled data file (all missing values filled)")
    else:
        data_file = os.path.join(base_dir, "output", "brisbane_river_synthetic_data.csv")
        print(f"Using standard data file (may contain missing values)")
    
    print(f"Loading data from: {data_file}")
    df = pd.read_csv(data_file)
    
    # Convert date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Print summary
    print(f"Loaded {len(df)} records from {df['Date'].min()} to {df['Date'].max()}")
    
    return df

def filter_by_date_range(df, date_range):
    """
    Filter the dataset by date range.
    
    Args:
        df: DataFrame with time series data
        date_range: Date range filter ('full', 'post_dam', 'modern', or 'custom')
        
    Returns:
        Filtered DataFrame
    """
    original_len = len(df)
    
    if date_range == 'post_dam':
        # Filter to post-dam period (1980+)
        df = df[df['Date'] >= '1980-01-01']
        print(f"Filtered to post-dam period (1980+): {len(df)} records")
    elif date_range == 'modern':
        # Filter to modern period (2010+)
        df = df[df['Date'] >= '2010-01-01']
        print(f"Filtered to modern data period (2010+): {len(df)} records")
    elif date_range == 'full':
        # Use full dataset
        print(f"Using full dataset: {len(df)} records")
    else:
        # Default to full dataset
        print(f"Unknown date range '{date_range}', using full dataset: {len(df)} records")
    
    # Report how many records were removed
    removed = original_len - len(df)
    if removed > 0:
        print(f"Removed {removed} records ({removed/original_len*100:.1f}% of data)")
    
    return df

def create_lag_features(df, features, lag_periods):
    """
    Create lag features for specified columns.
    
    Args:
        df: DataFrame with time series data
        features: List of features to create lags for
        lag_periods: Dictionary mapping feature to lag periods
        
    Returns:
        DataFrame with added lag features
    """
    print(f"Creating lag features for {len(features)} columns")
    
    # Create a copy to avoid modifying the original
    df_with_lags = df.copy()
    
    # Create lag features
    for feature in features:
        if feature in lag_periods:
            for lag in lag_periods[feature]:
                lag_name = f"{feature}_lag_{lag}"
                df_with_lags[lag_name] = df_with_lags[feature].shift(lag)
                print(f"  Created lag feature: {lag_name}")
    
    # Drop rows with NaN values created by the lag features
    df_with_lags = df_with_lags.dropna()
    print(f"After creating lag features, dataset has {len(df_with_lags)} records")
    
    return df_with_lags

def prepare_features_target(df, base_features, target_col='WaterLevel'):
    """
    Prepare feature matrix and target vector.
    
    Args:
        df: DataFrame with features and target
        base_features: List of base features to use
        target_col: Name of the target column
        
    Returns:
        X: Feature matrix
        y: Target vector
        feature_names: List of feature names
    """
    # Create a copy of the base features list
    feature_names = base_features.copy()
    
    # Check if tide_height exists, if not create it
    if 'tide_height' in feature_names and 'tide_height' not in df.columns:
        print("Creating tide_height feature (capped water level at 1.7m)...")
        # Create tide height feature based on a threshold
        tide_threshold = 1.7  # meters - BOM threshold for Minor Flooding
        # Tide height (capped at threshold)
        df['tide_height'] = df[target_col].clip(upper=tide_threshold)
    
    # Check for normalized features and create them if needed
    if 'Savages_Normalized' in feature_names and 'Savages_Normalized' not in df.columns:
        print("Creating Savages_Normalized feature...")
        df['Savages_Normalized'] = df['Savages_Level'].apply(savages_normalized_level)
    
    if 'Bremer_Normalized' in feature_names and 'Bremer_Normalized' not in df.columns:
        print("Creating Bremer_Normalized feature...")
        df['Bremer_Normalized'] = df['Bremer_Level'].apply(bremer_normalized_level)
    
    if 'Lockyer_Normalized' in feature_names and 'Lockyer_Normalized' not in df.columns:
        print("Creating Lockyer_Normalized feature...")
        df['Lockyer_Normalized'] = df['Lockyer_Level'].apply(lockyer_normalized_level)
    
    # Check for Wivenhoe_Level and rename if needed
    if 'Wivenhoe_Level' in feature_names and 'Wivenhoe_Level' not in df.columns:
        if 'WivenhoeDamLevel_PCT' in df.columns:
            print("Renaming WivenhoeDamLevel_PCT to Wivenhoe_Level...")
            df['Wivenhoe_Level'] = df['WivenhoeDamLevel_PCT']
    
    # Check if all required features exist in the dataframe
    missing_features = [f for f in feature_names if f not in df.columns]
    if missing_features:
        print(f"Missing features: {missing_features}")
        print(f"Available columns: {df.columns.tolist()}")
        raise ValueError(f"Missing required features in the dataset: {missing_features}")
    
    # Create feature matrix and target vector
    X = df[feature_names].values
    y = df[target_col].values
    
    print(f"Prepared feature matrix with shape {X.shape}")
    print(f"Using features: {feature_names}")
    
    return X, y, feature_names

def normalize_features(X_train, X_test=None):
    """
    Normalize features using StandardScaler.
    
    Args:
        X_train: Training feature matrix
        X_test: Testing feature matrix (optional)
        
    Returns:
        X_train_scaled: Normalized training features
        X_test_scaled: Normalized testing features (if provided)
        scaler: Fitted scaler for future use
    """
    # Create and fit the scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # If test data is provided, transform it as well
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler

def create_flood_weights(y, flood_threshold=1.7, flood_weight_factor=10):
    """
    Create sample weights that emphasize flood events.
    
    Args:
        y: Target vector
        flood_threshold: Threshold for defining flood events (in meters)
        flood_weight_factor: Weighting factor for flood events
        
    Returns:
        sample_weights: Sample weights for training data
        flood_mask: Boolean mask indicating flood events
    """
    # Create flood mask
    flood_mask = y >= flood_threshold
    
    # Create sample weights (default weight 1.0)
    sample_weights = np.ones(len(y))
    
    # Apply higher weight to flood events
    sample_weights[flood_mask] = flood_weight_factor
    
    flood_count = flood_mask.sum()
    print(f"Applied {flood_weight_factor}x weight to {flood_count} flood events ({flood_count/len(y)*100:.2f}% of data)")
    
    return sample_weights, flood_mask

def train_linear_regression(X, y, sample_weights=None):
    """
    Train a linear regression model.
    
    Args:
        X: Feature matrix
        y: Target vector
        sample_weights: Sample weights for training data
        
    Returns:
        Trained linear regression model
    """
    print("Training Linear Regression model...")
    start_time = time.time()
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X, y, sample_weight=sample_weights)
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def train_random_forest(X, y, sample_weights=None):
    """
    Train a Random Forest regression model.
    
    Args:
        X: Feature matrix
        y: Target vector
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
        n_jobs=-1              # Use all available cores
    )
    
    model.fit(X, y, sample_weight=sample_weights)
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def train_xgboost(X, y, sample_weights=None):
    """
    Train an XGBoost regression model.
    
    Args:
        X: Feature matrix
        y: Target vector
        sample_weights: Sample weights for training data
        
    Returns:
        Trained XGBoost model
    """
    print("Training XGBoost model...")
    start_time = time.time()
    
    # Default parameters with regularization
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
    dtrain = xgb.DMatrix(X, label=y, weight=sample_weights)
    
    # Train the model
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=500,
        verbose_eval=100
    )
    
    training_time = time.time() - start_time
    print(f"Model trained in {training_time:.2f} seconds")
    
    return model

def save_model_for_inference(model, model_name, feature_names, flood_r2, output_dir):
    """
    Save a trained model for inference.
    
    Args:
        model: Trained model
        model_name: Name of the model
        feature_names: List of feature names used by the model
        flood_r2: Flood R² score
        output_dir: Directory to save the model
    """
    print(f"Saving {model_name} model for inference...")
    
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a single filename with the flood R² score
    filename = f"{model_name}_best_score_{flood_r2:.4f}"
    
    # Create the model info dictionary
    model_info = {
        'model': model,
        'feature_names': feature_names,
        'flood_r2': flood_r2
    }
    
    # Save the combined model info
    model_info_path = os.path.join(output_dir, f"{filename}.pkl")
    joblib.dump(model_info, model_info_path)
    
    print(f"Model saved to {model_info_path}")

def train_and_save_model(model_name, config, output_dir):
    """
    Train and save a specific model with its best configuration.
    
    Args:
        model_name: Name of the model to train
        config: Configuration for the model
        output_dir: Directory to save the model
    """
    print(f"\n=== Training {model_name} model with best configuration ===")
    
    # Load the data
    df = load_data(config["data_file_option"])
    
    # Filter by date range
    df = filter_by_date_range(df, config["date_range"])
    
    # Define lag periods for features that need them
    lag_periods = {
        "Savages_Level": [2],
        "Bremer_Level": [3],
        "Lockyer_Level": [1]
    }
    
    # Create lag features for features that need them
    features_needing_lags = [f for f in config["base_features"] if any(f.startswith(prefix) for prefix in lag_periods.keys())]
    if features_needing_lags:
        df = create_lag_features(df, list(lag_periods.keys()), lag_periods)
    
    # Prepare features and target
    X, y, feature_names = prepare_features_target(df, config["base_features"])
    
    # Create sample weights for flood events
    sample_weights, flood_mask = create_flood_weights(y, flood_weight_factor=config["flood_weight_factor"])
    
    # Normalize features
    X_normalized, scaler = normalize_features(X)
    
    # Train the model
    if model_name == "linear_regression":
        model = train_linear_regression(X_normalized, y, sample_weights)
    elif model_name == "random_forest":
        model = train_random_forest(X_normalized, y, sample_weights)
    elif model_name == "xgboost":
        model = train_xgboost(X_normalized, y, sample_weights)
    else:
        raise ValueError(f"Unknown model type: {model_name}")
    
    # Save the model for inference
    save_model_for_inference(model, model_name, feature_names, config["flood_r2"], output_dir)
    
    # Save the scaler
    scaler_path = os.path.join(output_dir, f"{model_name}_scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    print(f"{model_name} model trained and saved successfully")

def main():
    """
    Main function to train and save the best models.
    """
    print("=== Brisbane River Water Level Prediction - Train Best Models ===")
    
    # Set the output directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "inference")
    os.makedirs(output_dir, exist_ok=True)
    
    # Train and save each model with its best configuration
    for model_name, config in BEST_MODELS_CONFIG.items():
        train_and_save_model(model_name, config, output_dir)
    
    # Create a README file with instructions
    readme_content = """# Brisbane River Height Prediction - Inference Models

This directory contains the trained models and preprocessing components needed for making
Brisbane River height predictions.

## Files

- `linear_regression_best_score_{score}.pkl`: Trained Linear Regression model with best flood R²
- `random_forest_best_score_{score}.pkl`: Trained Random Forest model with best flood R²
- `xgboost_best_score_{score}.pkl`: Trained XGBoost model with best flood R²
- `*_scaler.pkl`: StandardScaler for normalizing input features for each model

Each model file (.pkl) contains:
- The trained model
- Feature names used by the model
- Flood R² score

## Making Predictions

To make predictions with these models, you need to:
1. Load the model file using joblib.load()
2. Extract the model, feature names, and other info from the loaded dictionary
3. Preprocess the input data with the same features and scaling
4. Make predictions with the model

Example:
```python
import joblib

# Load the model info
model_info = joblib.load('linear_regression_best_score_0.8318.pkl')

# Extract components
model = model_info['model']
feature_names = model_info['feature_names']
flood_r2 = model_info['flood_r2']

# Load the scaler
scaler = joblib.load('linear_regression_scaler.pkl')

# Prepare input features (must match feature_names)
input_features = [...]  # Create your input features here

# Scale features
scaled_features = scaler.transform([input_features])

# Make prediction
prediction = model.predict(scaled_features)[0]
print(f"Predicted water level: {prediction:.2f}m")
```
"""
    
    with open(os.path.join(output_dir, "README.md"), "w") as f:
        f.write(readme_content)
    
    print(f"\nAll models and components saved to {output_dir}")
    print("You can now use these for inference in the prediction app.")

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
        return 0.0
    
    if level < 5.0:  # No flooding
        return 0.0
    elif level < 6.5:  # Minor flooding
        # Scale from 0.0 to 0.33
        return 0.33 * (level - 5.0) / (6.5 - 5.0)
    elif level < 8.5:  # Moderate flooding
        # Scale from 0.33 to 0.66
        return 0.33 + 0.33 * (level - 6.5) / (8.5 - 6.5)
    else:  # Major flooding
        # Scale from 0.66 to 1.0, capped at 1.0
        normalized = 0.66 + 0.34 * (level - 8.5) / 3.0  # Cap at ~11.5m
        return min(normalized, 1.0)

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
        return 0.0
    
    if level < 9.0:  # No flooding
        return 0.0
    elif level < 16.0:  # Minor flooding
        # Scale from 0.0 to 0.33
        return 0.33 * (level - 9.0) / (16.0 - 9.0)
    elif level < 21.0:  # Moderate flooding
        # Scale from 0.33 to 0.66
        return 0.33 + 0.33 * (level - 16.0) / (21.0 - 16.0)
    else:  # Major flooding
        # Scale from 0.66 to 1.0, capped at 1.0
        normalized = 0.66 + 0.34 * (level - 21.0) / 5.0  # Cap at ~26m
        return min(normalized, 1.0)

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
        return 0.0
    
    if level < 10.5:  # No flooding
        return 0.0
    elif level < 12.0:  # Minor flooding
        # Scale from 0.0 to 0.33
        return 0.33 * (level - 10.5) / (12.0 - 10.5)
    elif level < 13.5:  # Moderate flooding
        # Scale from 0.33 to 0.66
        return 0.33 + 0.33 * (level - 12.0) / (13.5 - 12.0)
    else:  # Major flooding
        # Scale from 0.66 to 1.0, capped at 1.0
        normalized = 0.66 + 0.34 * (level - 13.5) / 3.0  # Cap at ~16.5m
        return min(normalized, 1.0)

if __name__ == "__main__":
    main()
