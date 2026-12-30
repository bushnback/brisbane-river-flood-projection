# Brisbane River Flood Prediction: Machine Learning Approach

This document details the machine learning methodology used for the Brisbane River flood prediction model, including model selection, training, evaluation, and deployment.

## Machine Learning Philosophy

Our approach to machine learning for flood prediction is guided by these principles:

1. **Hydrological Realism**: Models should capture physical river processes, not just statistical patterns
2. **Upstream Predictors Only**: No use of previous river heights as input features
3. **Robust Evaluation**: Focus on performance during flood events, not just overall metrics
4. **Interpretable Results**: Models should provide insights into flood dynamics
5. **Operational Utility**: Predictions should be actionable for emergency management

## ML Pipeline Overview

The machine learning workflow is implemented in `ml_scripts/run_ml_pipeline.py` and consists of these key steps:

1. Data preprocessing and feature engineering
2. Model training (multiple algorithms)
3. Model evaluation and comparison
4. Feature importance analysis
5. Model export for inference

## Models Implemented

We train and compare several regression models:

### 1. Linear Regression

A simple baseline model that:
- Captures linear relationships between features and river height
- Provides interpretable coefficients
- Serves as a reference point for more complex models

### 2. Random Forest

An ensemble of decision trees that:
- Captures non-linear relationships
- Handles interactions between features automatically
- Provides feature importance rankings
- Is less prone to overfitting with proper regularization

### 3. XGBoost

A gradient boosting implementation that:
- Excels at capturing complex patterns
- Handles imbalanced data well
- Often achieves superior performance for regression tasks
- Includes built-in regularization

### 4. TPOT AutoML (Optional)

An automated machine learning system that:
- Searches through pipelines of preprocessing steps and models
- Optimizes hyperparameters automatically
- Can discover complex model architectures
- Requires significant computation time

## Training Approach

### Time Series Split

We use `TimeSeriesSplit` from scikit-learn to create chronological train-test splits:
- Train on older data (first 80%)
- Test on newer data (last 20%)
- This mimics real-world prediction scenarios

### Flood Event Weighting

To address class imbalance (rare flood events), we implement sample weighting:
- Normal records (≤1.7m): weight = 1
- Flood records (>1.7m): weight = 10
- This ensures the model pays attention to important flood events
- Weighting can be toggled on/off via configuration

### Feature Normalization

All features are normalized using StandardScaler:
- Zero mean
- Unit variance
- Scaler parameters are saved for inference

## Evaluation Metrics

We evaluate models using multiple metrics:

### Primary Metrics

- **RMSE (Root Mean Squared Error)**: Overall prediction accuracy
- **MAE (Mean Absolute Error)**: Average absolute difference between predictions and actual values
- **R²**: Proportion of variance explained by the model

### Flood-Specific Metrics

- **Flood RMSE**: RMSE calculated only on flood events (water level > 1.7m)
- **Flood R²**: R² calculated only on flood events
- **Flood Detection Rate**: Percentage of actual flood events correctly predicted
- **False Alarm Rate**: Percentage of predicted flood events that weren't actual floods

For detailed information on our specialized flood evaluation framework, see [FLOOD_EVALUATION.md](./FLOOD_EVALUATION.md).

### Weighted Metrics

- **Weighted RMSE**: Weighted average of Flood RMSE and Non-Flood RMSE
- **Weighted R²**: Weighted average of Flood R² and Non-Flood R²
- **Overall Category Accuracy**: Percentage of days with correctly predicted category

The weighting between flood and non-flood metrics is configurable through the `FLOOD_WEIGHT` parameter (default: 0.7, meaning 70% weight on flood metrics).

### Secondary Analyses

- **Per-Category Performance**: Metrics broken down by flood classification
- **Feature Importance**: Which features contribute most to predictions
- **Residual Analysis**: Patterns in prediction errors
- **Prediction Plots**: Visual comparison of predicted vs. actual river heights

### Integrated Evaluation Approach

Our evaluation framework now integrates flood metrics directly into the main experiment pipeline:

1. Each experiment configuration is evaluated on both standard and flood-specific metrics in a single pass
2. All metrics are stored in a unified results dataframe
3. Model selection can prioritize flood performance through the `PRIORITIZE_FLOOD_METRICS` setting
4. Models without flood data are automatically excluded from consideration
5. The final model recommendation balances overall performance with flood prediction accuracy

This integrated approach ensures that flood performance is considered from the beginning of the model selection process, rather than as an afterthought.

## Key Findings

### Model Performance

Our experiments show:
- Linear Regression performs surprisingly well with proper feature engineering
- Random Forest and XGBoost provide additional improvements
- The tidal component approach (`tide_height` feature) significantly improves all models
- Sample weighting improves prediction of flood events

### Feature Importance

The most important features across models are:
- Rainfall3Day (3-day cumulative rainfall)
- Tributary levels (Bremer_Level, Savages_Level)
- Wivenhoe Dam level and its lagged values
- API (Antecedent Precipitation Index)

Different models emphasize different aspects of the system:
- Linear Regression: Emphasizes rainfall features
- Random Forest: Emphasizes tributary and dam levels
- XGBoost: Balances both rainfall and tributary features

### Tidal Component Approach

The `tide_height` feature (capped at 1.7m) provides several benefits:
- Separates tidal influence from flood dynamics
- Improves model performance significantly
- Aligns with physical understanding of the river system
- Uses the BOM flood threshold (1.7m) as a natural boundary

## Deployment for Inference

### Model Export

Trained models are exported for inference using:
- `ml_scripts/save_models_for_inference.py`
- Saves model parameters, preprocessing objects, and feature names
- Includes a README with usage instructions

### Prediction Application

A Flask web application (`prediction_app.py`) provides:
- User-friendly interface for entering input parameters
- Real-time predictions using the trained models
- Visualization of predicted river heights
- Flood category classification based on BOM thresholds

### Required Inputs

The prediction app requires only four key inputs:
1. Rainfall in last 3 days (mm)
2. Bremer River level (m)
3. Savages Crossing level (m)
4. Wivenhoe Dam level (% capacity)

All other features are derived during preprocessing.

## Future Improvements

Potential enhancements to the ML approach include:

1. **Ensemble Methods**: Combining predictions from multiple models
2. **Specialized Flood Models**: Training separate models for different flood categories
3. **Temporal Models**: Exploring LSTM or other sequence models for time series
4. **Uncertainty Quantification**: Providing prediction intervals, not just point estimates
5. **Operational Integration**: Connecting to real-time data sources for automated predictions

## Bureau of Meteorology (BOM) Flood Classifications

Our model outputs are categorized according to BOM thresholds:

1. No Flooding: Below 1.7m
2. Minor Flooding: 1.7m - 2.6m
3. Moderate Flooding: 2.6m - 3.5m
4. Major Flooding: Above 3.5m

These classifications provide actionable information for emergency management and public safety.
