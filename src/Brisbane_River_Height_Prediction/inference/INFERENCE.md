# Brisbane River Height Prediction - Inference Models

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
