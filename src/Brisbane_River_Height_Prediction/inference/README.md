# Brisbane River Height Prediction - Inference Models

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
