#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Water Level Prediction - Web Application

This Flask web application provides a user interface for making
Brisbane River height predictions using the trained models.
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
import xgboost as xgb

app = Flask(__name__)

# Load models and preprocessing components
def load_models():
    """Load the trained models and preprocessing components."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    inference_dir = os.path.join(base_dir, "inference")
    
    # Check if inference directory exists
    if not os.path.exists(inference_dir):
        raise FileNotFoundError(f"Inference directory not found at {inference_dir}. "
                               f"Please run train_best_models.py first.")
    
    # Find the model files with the best scores
    model_files = {}
    for model_type in ['linear_regression', 'random_forest', 'xgboost']:
        # Find the model file for this type
        for file in os.listdir(inference_dir):
            if file.startswith(f"{model_type}_best_score_") and file.endswith(".pkl"):
                model_files[model_type] = os.path.join(inference_dir, file)
                break
    
    if not model_files:
        raise FileNotFoundError(f"No model files found in {inference_dir}. "
                               f"Please run train_best_models.py first.")
    
    # Load models
    models = {}
    feature_names_dict = {}
    
    for model_name, model_path in model_files.items():
        print(f"Loading {model_name} model from {model_path}")
        model_info = joblib.load(model_path)
        
        # Extract model and feature names
        if isinstance(model_info, dict) and 'model' in model_info:
            models[model_name] = model_info['model']
            feature_names_dict[model_name] = model_info['feature_names']
        else:
            # For backward compatibility
            models[model_name] = model_info
    
    # Load scalers
    scalers = {}
    for model_name in model_files.keys():
        scaler_path = os.path.join(inference_dir, f"{model_name}_scaler.pkl")
        if os.path.exists(scaler_path):
            scalers[model_name] = joblib.load(scaler_path)
    
    return models, scalers, feature_names_dict

# Prepare input features for prediction
def prepare_features(user_input, feature_names, scalers, model_name):
    """
    Prepare input features for prediction.
    
    Args:
        user_input: Dictionary with user input values
        feature_names: List of feature names expected by the model
        scalers: Dictionary of fitted scalers for normalizing features
        model_name: Name of the model to prepare features for
        
    Returns:
        Normalized feature array ready for prediction
    """
    # Create a dictionary to hold all features
    features = {}
    
    # Extract user inputs
    rainfall_3day = float(user_input.get('rainfall_3day', 0))
    bremer_level = float(user_input.get('bremer_level', 0))
    savages_level = float(user_input.get('savages_level', 0))
    wivenhoe_level = float(user_input.get('wivenhoe_level', 0))
    
    # Map user inputs to model features
    features['Rainfall3Day'] = rainfall_3day
    features['Bremer_Level'] = bremer_level
    features['Savages_Level'] = savages_level
    features['Wivenhoe_Level'] = wivenhoe_level
    features['WivenhoeDamLevel_PCT'] = wivenhoe_level  # For backward compatibility
    
    # Set tide_height to 1.5m (updated value)
    features['tide_height'] = 1.5  # Changed from 1.0 to 1.5
    
    # Create normalized features
    features['Bremer_Normalized'] = bremer_normalized_level(bremer_level)
    features['Savages_Normalized'] = savages_normalized_level(savages_level)
    features['Lockyer_Normalized'] = lockyer_normalized_level(0.0)  # Default value
    
    # Estimate daily rainfall from 3-day rainfall
    estimated_rainfall = rainfall_3day / 3.0
    
    # Set Lockyer Creek level to 0 (not provided in UI)
    features['Lockyer_Level'] = 0.0
    
    # Estimate API (Antecedent Precipitation Index) based on 3-day rainfall
    # API is a measure of soil moisture based on recent rainfall
    features['API'] = rainfall_3day * 0.7  # Simple approximation
    
    # Create lag features - set them equal to the current values instead of estimating
    for location in ['Bremer', 'Savages', 'Lockyer']:
        current_level = features.get(f'{location}_Level', 0)
        
        for lag in range(1, 5):  # Create lags 1-4
            lag_feature = f'{location}_Level_lag_{lag}'
            # Set lag feature equal to current level instead of estimating
            features[lag_feature] = current_level
    
    # Set reasonable defaults for other required features
    features['Rainfall7Day'] = rainfall_3day * 1.5  # Estimate based on 3-day rainfall
    features['RainfallEffect'] = 0.001  # Small default value
    features['Ipswich_Rainfall'] = estimated_rainfall * 0.9  # Estimate based on Brisbane rainfall
    features['Ipswich_Rainfall3Day'] = rainfall_3day * 0.9
    features['Ipswich_Rainfall7Day'] = features['Rainfall7Day'] * 0.9
    features['Wivenhoe_Rainfall'] = estimated_rainfall * 0.8
    features['Wivenhoe_Rainfall3Day'] = rainfall_3day * 0.8
    features['Wivenhoe_Rainfall7Day'] = features['Rainfall7Day'] * 0.8
    features['API_lag_1'] = features['API'] * 0.9  # Slightly lower than current
    
    # Create a feature array with the required features in the correct order
    required_features = feature_names[model_name]
    feature_array = np.array([[features.get(feature, 0.0) for feature in required_features]])
    
    # Normalize features if a scaler is available
    if model_name in scalers:
        feature_array = scalers[model_name].transform(feature_array)
    
    return feature_array

# XGBoost prediction function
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

# Normalized level functions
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

# Determine flood category based on predicted height
# Using Brisbane City gauge flood categories
def get_flood_category(height):
    if height < 1.7:
        return "No Flooding"
    elif height < 2.6:
        return "Minor Flooding"
    elif height < 3.5:
        return "Moderate Flooding"
    else:
        return "Major Flooding"

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions based on user input."""
    if not models or not scalers or not feature_names_dict:
        return jsonify({
            'error': 'Models not loaded. Please run train_best_models.py first.'
        })
    
    try:
        # Get user input
        user_input = request.get_json()
        
        # Make predictions with each model
        predictions = {}
        flood_categories = {}
        
        for model_name, model in models.items():
            # Prepare features for this model
            X = prepare_features(user_input, feature_names_dict, scalers, model_name)
            
            # Make prediction
            if model_name == 'xgboost' and isinstance(model, xgb.Booster):
                dmatrix = xgb.DMatrix(X)
                prediction = model.predict(dmatrix)[0]
            else:
                prediction = model.predict(X)[0]
            
            # Convert numpy types to native Python types and round to 2 decimal places
            prediction = float(round(prediction, 2))
            
            # Store prediction
            predictions[model_name] = {"height": prediction}
            
            # Get flood category
            flood_categories[model_name] = get_flood_category(prediction)
        
        return jsonify({
            'predictions': predictions,
            'flood_categories': flood_categories
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Error making prediction: {str(e)}'
        })

# Load models at startup
try:
    models, scalers, feature_names_dict = load_models()
    print("Models loaded successfully")
except Exception as e:
    print(f"Error loading models: {e}")
    print("Please run ml_scripts/train_best_models.py first")
    models, scalers, feature_names_dict = None, None, None

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    # Create the HTML template if it doesn't exist
    template_path = os.path.join(templates_dir, 'index.html')
    if not os.path.exists(template_path):
        html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Brisbane River Height Prediction</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            padding-top: 2rem;
            background-color: #f5f7fa;
        }
        .prediction-card {
            transition: all 0.3s ease;
        }
        .prediction-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 20px rgba(0,0,0,0.1);
        }
        .card-header {
            font-weight: bold;
        }
        .no-flooding { background-color: #d1e7dd; }
        .minor-flooding { background-color: #fff3cd; }
        .moderate-flooding { background-color: #ffe5d0; }
        .major-flooding { background-color: #f8d7da; }
        .gauge-container {
            position: relative;
            height: 300px;
            margin: 20px 0;
        }
        .gauge-bar {
            position: absolute;
            bottom: 0;
            width: 100px;
            background-color: #0d6efd;
            transition: height 1s ease-in-out;
            border-radius: 5px 5px 0 0;
            left: 50%;
            transform: translateX(-50%);
        }
        .gauge-marker {
            position: absolute;
            width: 120px;
            height: 2px;
            background-color: #dc3545;
            left: 50%;
            transform: translateX(-60px);
        }
        .gauge-label {
            position: absolute;
            left: 50%;
            transform: translateX(-60px);
            margin-left: -40px;
            font-weight: bold;
        }
        .no-flooding {
            background-color: #20c997;
            color: white;
        }
        .minor-flooding {
            background-color: #ffc107;
            color: black;
        }
        .moderate-flooding {
            background-color: #fd7e14;
            color: white;
        }
        .major-flooding {
            background-color: #dc3545;
            color: white;
        }
        .table-orange {
            background-color: #fd7e14;
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="row mb-4">
            <div class="col-12 text-center">
                <h1 class="display-4">Brisbane River Height Prediction</h1>
                <p class="lead">Enter upstream conditions to predict the Brisbane River height at the City gauge</p>
            </div>
        </div>
        
        <div class="row">
            <div class="col-md-6">
                <div class="card shadow-sm mb-4">
                    <div class="card-header bg-primary text-white">
                        Input Parameters
                    </div>
                    <div class="card-body">
                        <form id="prediction-form">
                            <div class="mb-3">
                                <label for="rainfall_3day" class="form-label">Rainfall in last 3 days (mm)</label>
                                <input type="number" class="form-control" id="rainfall_3day" name="rainfall_3day" value="0" min="0" max="1000" step="0.1">
                            </div>
                            <div class="mb-3">
                                <label for="bremer_level" class="form-label">Bremer River Level (m)</label>
                                <input type="number" class="form-control" id="bremer_level" name="bremer_level" value="0" min="0" max="20" step="0.1">
                            </div>
                            <div class="mb-3">
                                <label for="savages_level" class="form-label">Savages Crossing Level (m)</label>
                                <input type="number" class="form-control" id="savages_level" name="savages_level" value="0" min="0" max="30" step="0.1">
                            </div>
                            <div class="mb-3">
                                <label for="wivenhoe_level" class="form-label">Wivenhoe Dam Level (% capacity)</label>
                                <input type="number" class="form-control" id="wivenhoe_level" name="wivenhoe_level" value="75" min="0" max="200" step="0.1">
                            </div>
                            <button type="submit" class="btn btn-primary w-100">Predict River Height</button>
                        </form>
                    </div>
                </div>
                
                <!-- Tributary Flood Classification Reference -->
                <div class="card shadow-sm mb-4">
                    <div class="card-header bg-info text-white">
                        Tributary Flood Classification Reference
                    </div>
                    <div class="card-body">
                        <div class="table-responsive">
                            <table class="table table-bordered">
                                <thead>
                                    <tr>
                                        <th>Flood Category</th>
                                        <th>Bremer River</th>
                                        <th>Savages Crossing</th>
                                        <th>Lockyer Creek</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    <tr class="table-success">
                                        <td>No Flooding</td>
                                        <td>Below 5.00m</td>
                                        <td>Below 9.00m</td>
                                        <td>Below 10.50m</td>
                                    </tr>
                                    <tr class="table-warning">
                                        <td>Minor Flooding</td>
                                        <td>5.00m - 6.50m</td>
                                        <td>9.00m - 16.00m</td>
                                        <td>10.50m - 12.00m</td>
                                    </tr>
                                    <tr class="table-orange">
                                        <td>Moderate Flooding</td>
                                        <td>6.50m - 8.50m</td>
                                        <td>16.00m - 21.00m</td>
                                        <td>12.00m - 13.50m</td>
                                    </tr>
                                    <tr class="table-danger">
                                        <td>Major Flooding</td>
                                        <td>Above 8.50m</td>
                                        <td>Above 21.00m</td>
                                        <td>Above 13.50m</td>
                                    </tr>
                                </tbody>
                            </table>
                        </div>
                    </div>
                </div>
                
                <div class="card shadow-sm">
                    <div class="card-header bg-info text-white">
                        Flood Categories (Brisbane City Gauge)
                    </div>
                    <div class="card-body">
                        <ul class="list-group">
                            <li class="list-group-item d-flex justify-content-between align-items-center">
                                No Flooding
                                <span class="badge bg-success rounded-pill">Below 1.7m</span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between align-items-center">
                                Minor Flooding
                                <span class="badge bg-warning rounded-pill">1.7m - 2.6m</span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between align-items-center">
                                Moderate Flooding
                                <span class="badge bg-orange rounded-pill" style="background-color: #fd7e14;">2.6m - 3.5m</span>
                            </li>
                            <li class="list-group-item d-flex justify-content-between align-items-center">
                                Major Flooding
                                <span class="badge bg-danger rounded-pill">Above 3.5m</span>
                            </li>
                        </ul>
                    </div>
                </div>
            </div>
            
            <div class="col-md-6">
                <div id="results-container" style="display: none;">
                    <div class="gauge-container">
                        <div class="gauge-marker" style="bottom: 60px;">
                            <span class="gauge-label">Minor (1.7m)</span>
                        </div>
                        <div class="gauge-marker" style="bottom: 120px;">
                            <span class="gauge-label">Moderate (2.6m)</span>
                        </div>
                        <div class="gauge-marker" style="bottom: 180px;">
                            <span class="gauge-label">Major (3.5m)</span>
                        </div>
                        <div id="gauge-bar" class="gauge-bar" style="height: 0px;"></div>
                    </div>
                    
                    <div id="predictions-container" class="row">
                        <!-- Prediction cards will be inserted here -->
                    </div>
                </div>
                
                <div id="loading" style="display: none;" class="text-center my-5">
                    <div class="spinner-border text-primary" role="status">
                        <span class="visually-hidden">Loading...</span>
                    </div>
                    <p class="mt-2">Calculating predictions...</p>
                </div>
                
                <div id="error-container" class="alert alert-danger mt-3" style="display: none;">
                </div>
            </div>
        </div>
    </div>
    
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0-alpha1/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        document.getElementById('prediction-form').addEventListener('submit', function(e) {
            e.preventDefault();
            
            // Show loading indicator
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results-container').style.display = 'none';
            document.getElementById('error-container').style.display = 'none';
            
            // Get form data
            const formData = new FormData(this);
            
            // Send prediction request
            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                // Hide loading indicator
                document.getElementById('loading').style.display = 'none';
                
                if (data.error) {
                    // Show error
                    const errorContainer = document.getElementById('error-container');
                    errorContainer.textContent = data.error;
                    errorContainer.style.display = 'block';
                    return;
                }
                
                // Show results
                document.getElementById('results-container').style.display = 'block';
                
                // Update gauge for linear regression prediction (most accurate)
                const linearPrediction = data.predictions.linear_regression || 0;
                const gaugeHeight = Math.min(linearPrediction * 50, 280); // Scale: 50px per meter, max 280px
                const gaugeBar = document.getElementById('gauge-bar');
                gaugeBar.style.height = gaugeHeight + 'px';
                
                // Set gauge color based on flood category
                const linearCategory = data.flood_categories.linear_regression || 'No Flooding';
                if (linearCategory === 'No Flooding') {
                    gaugeBar.style.backgroundColor = '#20c997';
                } else if (linearCategory === 'Minor Flooding') {
                    gaugeBar.style.backgroundColor = '#ffc107';
                } else if (linearCategory === 'Moderate Flooding') {
                    gaugeBar.style.backgroundColor = '#fd7e14';
                } else {
                    gaugeBar.style.backgroundColor = '#dc3545';
                }
                
                // Create prediction cards
                const predictionsContainer = document.getElementById('predictions-container');
                predictionsContainer.innerHTML = '';
                
                for (const [modelName, prediction] of Object.entries(data.predictions)) {
                    const displayName = modelName.split('_').map(word => 
                        word.charAt(0).toUpperCase() + word.slice(1)
                    ).join(' ');
                    
                    const category = data.flood_categories[modelName] || 'Unknown';
                    let categoryClass = '';
                    
                    if (category === 'No Flooding') {
                        categoryClass = 'no-flooding';
                    } else if (category === 'Minor Flooding') {
                        categoryClass = 'minor-flooding';
                    } else if (category === 'Moderate Flooding') {
                        categoryClass = 'moderate-flooding';
                    } else if (category === 'Major Flooding') {
                        categoryClass = 'major-flooding';
                    }
                    
                    const cardHtml = `
                        <div class="col-md-12 mb-3">
                            <div class="card prediction-card shadow-sm">
                                <div class="card-header ${categoryClass}">
                                    ${displayName}
                                </div>
                                <div class="card-body">
                                    <h5 class="card-title">${prediction.height} meters</h5>
                                    <p class="card-text">${category}</p>
                                </div>
                            </div>
                        </div>
                    `;
                    
                    predictionsContainer.innerHTML += cardHtml;
                }
            })
            .catch(error => {
                // Hide loading indicator
                document.getElementById('loading').style.display = 'none';
                
                // Show error
                const errorContainer = document.getElementById('error-container');
                errorContainer.textContent = 'An error occurred: ' + error.message;
                errorContainer.style.display = 'block';
            });
        });
    </script>
</body>
</html>
"""
        with open(template_path, 'w') as f:
            f.write(html_content)
    
    # Run the Flask app
    app.run(debug=True, port=5000)
