#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Full Dataset Evaluation

This script evaluates model performance on the full dataset, with special focus on flood events.
It loads the trained models and runs them in inference mode on the entire dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import datetime

# Define flood categories based on Bureau of Meteorology (BOM) classifications
FLOOD_CATEGORIES = {
    'No Flooding': (0, 1.7),
    'Minor Flooding': (1.7, 2.6),
    'Moderate Flooding': (2.6, 3.5),
    'Major Flooding': (3.5, float('inf'))
}

def get_flood_category(height):
    """Get the flood category for a given water level height."""
    for category, (min_height, max_height) in FLOOD_CATEGORIES.items():
        if min_height <= height < max_height:
            return category
    return 'Unknown'

def load_models(models_dir=None):
    """
    Load trained models from the models directory.
    
    Args:
        models_dir: Directory containing the trained models
        
    Returns:
        Dictionary of loaded models
    """
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_results")
    
    models = {}
    feature_names = None
    
    # Load Linear Regression model
    lr_path = os.path.join(models_dir, "linear_regression_model.pkl")
    if os.path.exists(lr_path):
        try:
            lr_model = joblib.load(lr_path)
            models['linear_regression'] = lr_model
            print("Loaded Linear Regression model")
            
            # Try to extract feature names
            if hasattr(lr_model, 'feature_names_in_'):
                feature_names = lr_model.feature_names_in_.tolist()
                print(f"Extracted feature names from Linear Regression model: {feature_names}")
        except Exception as e:
            print(f"Error loading Linear Regression model: {e}")
    
    # Load Random Forest model
    rf_path = os.path.join(models_dir, "random_forest_model.pkl")
    if os.path.exists(rf_path):
        try:
            rf_model = joblib.load(rf_path)
            models['random_forest'] = rf_model
            print("Loaded Random Forest model")
            
            # Try to extract feature names if not already found
            if feature_names is None and hasattr(rf_model, 'feature_names_in_'):
                feature_names = rf_model.feature_names_in_.tolist()
                print(f"Extracted feature names from Random Forest model: {feature_names}")
        except Exception as e:
            print(f"Error loading Random Forest model: {e}")
    
    # Load XGBoost model
    xgb_path = os.path.join(models_dir, "xgboost_model.json")
    if os.path.exists(xgb_path):
        try:
            import xgboost as xgb
            xgb_model = xgb.Booster()
            xgb_model.load_model(xgb_path)
            models['xgboost'] = xgb_model
            print("Loaded XGBoost model")
        except Exception as e:
            print(f"Error loading XGBoost model: {e}")
    
    return models, feature_names

def load_dataset(data_file_option='filled'):
    """
    Load the full dataset.
    
    Args:
        data_file_option: 'standard' or 'filled'
        
    Returns:
        DataFrame with the full dataset
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if data_file_option == 'filled':
        data_file = os.path.join(base_dir, "output", "brisbane_river_synthetic_data_filled.csv")
    else:
        data_file = os.path.join(base_dir, "output", "brisbane_river_synthetic_data.csv")
    
    print(f"Loading data from: {data_file}")
    df = pd.read_csv(data_file, parse_dates=['Date'])
    print(f"Loaded {len(df)} records from {df['Date'].min()} to {df['Date'].max()}")
    
    return df

def prepare_features(df, feature_names=None):
    """
    Prepare features for model inference.
    
    Args:
        df: DataFrame with the full dataset
        feature_names: List of feature names to use (if None, will load from processed_data)
        
    Returns:
        X: Feature matrix
        y: Target vector
        dates: Dates corresponding to the data
        feature_names: List of feature names used
    """
    # Load feature names if not provided
    if feature_names is None:
        processed_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
        feature_names_path = os.path.join(processed_data_dir, "feature_names.joblib")
        if os.path.exists(feature_names_path):
            feature_names = joblib.load(feature_names_path)
            print(f"Loaded {len(feature_names)} feature names: {feature_names}")
        else:
            # Try to load from model files directly
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_results")
            lr_path = os.path.join(models_dir, "linear_regression_model.pkl")
            if os.path.exists(lr_path):
                model = joblib.load(lr_path)
                if hasattr(model, 'feature_names_in_'):
                    feature_names = model.feature_names_in_.tolist()
                    print(f"Loaded {len(feature_names)} feature names from linear regression model")
                else:
                    raise ValueError("Feature names not found in model. Please run the ML pipeline first.")
            else:
                raise ValueError("Feature names not found. Please run the ML pipeline first.")
    
    # Filter to modern data (2010+) to match the ML pipeline
    df_modern = df[df['Date'] >= '2010-01-01'].copy()
    print(f"Filtered to modern data (2010+): {len(df_modern)} records")
    
    # Create any missing features that might be needed
    required_features = ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 
                        'Wivenhoe_Level', 'Rainfall3Day', 'API']
    
    # Create tide_height if it doesn't exist (capped water level)
    if 'tide_height' not in df_modern.columns and 'WaterLevel' in df_modern.columns:
        print("Creating tide_height feature (capped water level)")
        df_modern['tide_height'] = df_modern['WaterLevel'].clip(upper=1.7)
    
    # Check if all required features are in the dataset
    missing_features = [f for f in feature_names if f not in df_modern.columns]
    if missing_features:
        print(f"Warning: Missing features in dataset: {missing_features}")
        print("Using a simplified feature set based on available columns")
        # Use a simplified feature set based on what's available
        available_features = [f for f in required_features if f in df_modern.columns]
        if not available_features:
            raise ValueError("No usable features found in the dataset")
        feature_names = available_features
        print(f"Using features: {feature_names}")
    
    # Extract features and target
    X = df_modern[feature_names].values
    y = df_modern['WaterLevel'].values
    dates = df_modern['Date'].values
    
    return X, y, dates, feature_names

def evaluate_flood_events(y_true, y_pred, dates, flood_threshold=1.7):
    """
    Evaluate model performance specifically on flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of flood-specific metrics
    """
    # Create a mask for flood events
    flood_mask = y_true >= flood_threshold
    
    # If no flood events in the data, return empty metrics
    if not flood_mask.any():
        print("No flood events found in the data.")
        return {
            "flood_rmse": float('nan'),
            "flood_mae": float('nan'),
            "flood_detection_rate": float('nan'),
            "flood_false_alarm_rate": float('nan'),
            "flood_category_accuracy": float('nan'),
            "num_flood_days": 0
        }
    
    # Extract flood events
    flood_true = y_true[flood_mask]
    flood_pred = y_pred[flood_mask]
    flood_dates = dates[flood_mask]
    
    # Calculate basic metrics for flood events
    flood_rmse = np.sqrt(mean_squared_error(flood_true, flood_pred))
    flood_mae = mean_absolute_error(flood_true, flood_pred)
    
    # Calculate flood detection rate (binary classification metrics)
    pred_flood_mask = y_pred >= flood_threshold
    true_positives = np.sum(flood_mask & pred_flood_mask)
    false_negatives = np.sum(flood_mask & ~pred_flood_mask)
    false_positives = np.sum(~flood_mask & pred_flood_mask)
    
    flood_detection_rate = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    flood_false_alarm_rate = false_positives / (false_positives + true_positives) if (false_positives + true_positives) > 0 else 0
    
    # Calculate flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true]
    pred_categories = [get_flood_category(h) for h in y_pred]
    flood_category_accuracy = np.mean(np.array(true_categories)[flood_mask] == np.array(pred_categories)[flood_mask])
    
    # Count number of flood days
    num_flood_days = np.sum(flood_mask)
    
    # Print summary
    print(f"\nFlood Events Summary:")
    print(f"  Number of flood days: {num_flood_days}")
    print(f"  Flood RMSE: {flood_rmse:.4f}")
    print(f"  Flood MAE: {flood_mae:.4f}")
    print(f"  Flood detection rate: {flood_detection_rate:.2%}")
    print(f"  Flood false alarm rate: {flood_false_alarm_rate:.2%}")
    print(f"  Flood category accuracy: {flood_category_accuracy:.2%}")
    
    # Return metrics
    return {
        "flood_rmse": flood_rmse,
        "flood_mae": flood_mae,
        "flood_detection_rate": flood_detection_rate,
        "flood_false_alarm_rate": flood_false_alarm_rate,
        "flood_category_accuracy": flood_category_accuracy,
        "num_flood_days": num_flood_days
    }

def calculate_non_flood_metrics(y_true, y_pred, dates=None, flood_threshold=1.7):
    """
    Calculate metrics for non-flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions (optional)
        flood_threshold: Threshold for defining a flood event (in meters)
        
    Returns:
        Dictionary of non-flood metrics
    """
    # Create a mask for non-flood events
    non_flood_mask = y_true < flood_threshold
    
    # If no non-flood events in the data, return empty metrics
    if not non_flood_mask.any():
        print("No non-flood events found in the data.")
        return {
            "non_flood_rmse": float('nan'),
            "non_flood_mae": float('nan'),
            "non_flood_category_accuracy": float('nan'),
            "non_flood_days": 0
        }
    
    # Extract non-flood events
    non_flood_true = y_true[non_flood_mask]
    non_flood_pred = y_pred[non_flood_mask]
    
    # Calculate basic metrics for non-flood events
    non_flood_mse = np.mean((non_flood_true - non_flood_pred)**2)
    non_flood_rmse = np.sqrt(non_flood_mse)
    non_flood_mae = np.mean(np.abs(non_flood_true - non_flood_pred))
    
    # Calculate non-flood category accuracy
    true_categories = [get_flood_category(h) for h in y_true]
    pred_categories = [get_flood_category(h) for h in y_pred]
    non_flood_category_accuracy = np.mean(np.array(true_categories)[non_flood_mask] == np.array(pred_categories)[non_flood_mask])
    
    # Count number of non-flood days
    non_flood_days = np.sum(non_flood_mask)
    
    # Print summary
    print(f"\nNon-Flood Events Summary:")
    print(f"  Number of non-flood days: {non_flood_days}")
    print(f"  Non-flood RMSE: {non_flood_rmse:.4f}")
    print(f"  Non-flood MAE: {non_flood_mae:.4f}")
    print(f"  Non-flood category accuracy: {non_flood_category_accuracy:.2%}")
    
    # Return metrics
    return {
        "non_flood_rmse": non_flood_rmse,
        "non_flood_mae": non_flood_mae,
        "non_flood_category_accuracy": non_flood_category_accuracy,
        "non_flood_days": non_flood_days
    }

def plot_flood_predictions(y_true, y_pred, dates, model_name, output_dir=None):
    """
    Plot model predictions for flood events.
    
    Args:
        y_true: True water levels
        y_pred: Predicted water levels
        dates: Dates corresponding to the predictions
        model_name: Name of the model
        output_dir: Directory to save the plot (optional)
    """
    # Create a mask for flood events
    flood_mask = y_true >= 1.7
    
    # If no flood events, return
    if not flood_mask.any():
        print(f"No flood events to plot for {model_name}")
        return
    
    # Create figure
    plt.figure(figsize=(14, 8))
    
    # Plot actual values
    plt.plot(dates, y_true, 'k-', linewidth=2, label='Actual')
    
    # Plot predictions
    plt.plot(dates, y_pred, 'b-', linewidth=1.5, label=f'{model_name} Predictions')
    
    # Add flood threshold lines
    for category, (min_height, max_height) in FLOOD_CATEGORIES.items():
        if category != 'No Flooding':
            plt.axhline(y=min_height, color='gray', linestyle='--', alpha=0.5)
            plt.text(dates[0], min_height + 0.05, f"{category} ({min_height}m)", 
                     fontsize=8, ha='left', va='bottom')
    
    # Highlight flood events
    for i in range(len(dates)):
        if flood_mask[i]:
            plt.axvspan(dates[i] - pd.Timedelta(days=0.5), dates[i] + pd.Timedelta(days=0.5), 
                        alpha=0.2, color='yellow')
    
    # Add labels and title
    plt.xlabel('Date')
    plt.ylabel('Water Level (m)')
    plt.title(f"{model_name} - Flood Event Predictions")
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    # Format x-axis
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save or show the plot
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        safe_name = model_name.replace(' ', '_').lower()
        plt.savefig(os.path.join(output_dir, f"{safe_name}_flood_predictions.png"))
        print(f"Saved plot to {os.path.join(output_dir, f'{safe_name}_flood_predictions.png')}")
    else:
        plt.show()
    
    plt.close()

def main():
    """Main function to evaluate models on the full dataset."""
    print("=== Brisbane River Flood Event Evaluation - Full Dataset ===\n")
    
    # Load models
    print("Loading trained models...")
    models, model_feature_names = load_models()
    
    if not models:
        print("No trained models found. Please run the ML pipeline first.")
        return
    
    # If we couldn't extract feature names from models, use a default set
    if model_feature_names is None:
        print("Could not extract feature names from models, using default feature set")
        model_feature_names = ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 
                              'Wivenhoe_Level', 'Rainfall3Day', 'API']
    
    # Load dataset
    print("\nLoading full dataset...")
    df = load_dataset(data_file_option='filled')
    
    # Prepare features
    try:
        X, y, dates, feature_names = prepare_features(df, feature_names=model_feature_names)
        print(f"Prepared features with shape {X.shape}")
    except Exception as e:
        print(f"Error preparing features: {e}")
        return
    
    # Create a directory for evaluation results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "full_dataset_evaluation")
    os.makedirs(results_dir, exist_ok=True)
    
    # Dictionary to store results for each model
    flood_results = {}
    non_flood_results = {}
    comprehensive_results = {}
    
    # Process each model
    for model_name, model in models.items():
        print(f"\n--- {model_name.replace('_', ' ').title()} ---")
        
        # Make predictions
        try:
            if model_name == 'xgboost':
                import xgboost as xgb
                dmatrix = xgb.DMatrix(X)
                y_pred = model.predict(dmatrix)
            else:
                y_pred = model.predict(X)
            
            print(f"Generated predictions for {len(y_pred)} samples")
            
            # Evaluate flood events
            flood_metrics = evaluate_flood_events(y, y_pred, dates)
            flood_results[model_name] = flood_metrics
            
            # Evaluate non-flood events
            non_flood_metrics = calculate_non_flood_metrics(y, y_pred, dates)
            non_flood_results[model_name] = non_flood_metrics
            
            # Plot flood predictions
            plot_flood_predictions(y, y_pred, dates, model_name, results_dir)
            
            # Create comprehensive comparison
            comprehensive_metrics = {
                "flood_rmse": flood_metrics["flood_rmse"],
                "flood_mae": flood_metrics["flood_mae"],
                "non_flood_rmse": non_flood_metrics["non_flood_rmse"],
                "non_flood_mae": non_flood_metrics["non_flood_mae"],
                "flood_detection_rate": flood_metrics["flood_detection_rate"],
                "flood_false_alarm_rate": flood_metrics["flood_false_alarm_rate"],
                "flood_category_accuracy": flood_metrics["flood_category_accuracy"],
                "non_flood_category_accuracy": non_flood_metrics["non_flood_category_accuracy"],
                "num_flood_days": flood_metrics["num_flood_days"],
                "num_non_flood_days": non_flood_metrics["non_flood_days"]
            }
            comprehensive_results[model_name] = comprehensive_metrics
            
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
    
    # Create summary tables
    print("\nCreating evaluation summary...")
    
    # Create flood summary DataFrame
    flood_summary = pd.DataFrame(flood_results).T
    flood_summary.index.name = "Model"
    flood_summary.to_csv(os.path.join(results_dir, "flood_summary.csv"))
    
    # Create non-flood summary DataFrame
    non_flood_summary = pd.DataFrame(non_flood_results).T
    non_flood_summary.index.name = "Model"
    non_flood_summary.to_csv(os.path.join(results_dir, "non_flood_summary.csv"))
    
    # Create comprehensive summary DataFrame
    comprehensive_summary = pd.DataFrame(comprehensive_results).T
    comprehensive_summary.index.name = "Model"
    comprehensive_summary.to_csv(os.path.join(results_dir, "comprehensive_model_comparison.csv"))
    
    print("\nFull dataset evaluation complete!")
    print(f"Results saved to {results_dir}")

if __name__ == "__main__":
    main()
