# Brisbane River Flood Prediction: ML Pipeline and Experiments

## Overview

This document provides a comprehensive guide to the machine learning pipeline and experiment framework used in the Brisbane River Flood Prediction project. The system is designed to train, evaluate, and compare multiple machine learning models with a specific focus on flood prediction accuracy.

## ML Pipeline (`run_ml_pipeline.py`)

The ML pipeline orchestrates the entire machine learning workflow, from data preprocessing to model evaluation and comparison.

### Pipeline Steps

1. **Data Generation (Optional)**: Generate synthetic river height data
2. **Data Preprocessing**: Prepare data with advanced hydrological feature engineering
3. **Linear Regression Model**: Train and evaluate a linear regression model
4. **Random Forest Model**: Train and evaluate a random forest model with anti-overfitting measures
5. **XGBoost Model**: Train and evaluate an XGBoost model with regularization
6. **TPOT AutoML Model (Optional)**: Train and evaluate an AutoML model using TPOT
7. **Model Comparison**: Compare all models and visualize results
8. **Save Models for Inference (Optional)**: Save trained models for deployment

### Configuration Options

The pipeline can be configured through several parameters at the top of the script:

#### Data Generation
- `GENERATE_DATA`: Whether to run data generation before the ML pipeline

#### Flood Event Weighting
- `WEIGHT_FLOOD_EVENTS`: Whether to apply sample weights that emphasize flood events
- `FLOOD_WEIGHT_FACTOR`: Weighting factor for flood events (higher = more emphasis)
- `FLOOD_THRESHOLD`: Threshold for defining a flood event (in meters)

#### Feature Engineering
- `USE_TIDE_POLYNOMIALS`: Whether to use polynomial features for tide_height
- `USE_FEATURE_SELECTION`: Whether to use iterative feature selection
- `BASE_FEATURES`: Base features to always include in the model
- `MIN_R2_IMPROVEMENT`: Minimum improvement in test R² required to keep a feature

#### Dataset Filtering
- `DATE_RANGE`: Date range filter for the dataset ('full', 'post_dam', 'modern')
- `CUSTOM_START_DATE` and `CUSTOM_END_DATE`: Custom date range (only used if DATE_RANGE = 'custom')
- `DATA_FILE_OPTION`: Data file option ('standard' with missing values or 'filled' with all missing values filled)

#### Model Training
- `USE_CROSS_VALIDATION`: Whether to use cross-validation
- `RUN_TPOT`: Whether to run the TPOT AutoML model (can take a long time)
- `SAVE_MODELS_FOR_INFERENCE`: Whether to save models for inference after pipeline completion

### Running the ML Pipeline

```bash
python ml_scripts/run_ml_pipeline.py
```

This will execute the entire ML pipeline with the configuration specified in the script. Results will be saved to:
- Processed data: `ml_scripts/processed_data/`
- Model results: `ml_scripts/model_results/`
- Model comparison: `ml_scripts/model_comparison/`

If `SAVE_MODELS_FOR_INFERENCE` is set to `True`, trained models will also be saved to the `inference/` directory for deployment.

## Experiments Framework (`run_experiments.py`)

The experiments framework automates the process of running the ML pipeline with different configurations to find the optimal model and hyperparameters.

### Experiment Parameters

The framework tests different combinations of:

1. **Date Ranges**:
   - `full`: Full dataset (1840-2023)
   - `post_dam`: Post-dam period (1980+)
   - `modern`: Modern period (2010+)

2. **Flood Weight Factors**:
   - `1`: No special weighting
   - `3`: Triple weight for flood events
   - `5`: Five times weight for flood events
   - `10`: Ten times weight for flood events
   - `15`: Fifteen times weight for flood events

3. **Data File Options**:
   - `standard`: Standard data file with missing values
   - `filled`: Data file with filled missing values

4. **Feature Sets**: 12 different feature combinations based on hydrological principles:
   - Tide height only
   - Progressive tributary additions
   - Lag features based on hydrological distance
   - Normalized levels mapping to BOM flood classifications
   - Discharge features calculated from rating curves
   - Comprehensive feature sets with key hydrological variables

### Flood-Specific Evaluation

The experiment framework incorporates specialized flood evaluation metrics:

- **Flood-specific metrics**:
  - Flood RMSE and MAE (accuracy of water level predictions during floods)
  - Flood R² (coefficient of determination for flood events)
  - Flood detection rate (correctly identifying when floods occur)
  - False alarm rate (incorrectly predicting floods)

- **Non-flood metrics**:
  - Non-flood RMSE and MAE
  - Non-flood R²

- **Weighted scores**:
  - Weighted RMSE (balancing flood and normal accuracy)
  - Weighted R² (balancing flood and normal accuracy)

For a comprehensive explanation of the flood evaluation framework and metrics, see [FLOOD_EVALUATION.md](./FLOOD_EVALUATION.md).

### Running Experiments

#### Full Experiment Suite

```bash
python ml_scripts/run_experiments.py
```

This will:
1. Run all 360 experiment configurations (3 date ranges × 5 weight factors × 2 data file options × 12 feature sets)
2. Calculate both standard and flood-specific metrics for each configuration
3. Analyze results and select the best models based on configurable criteria
4. Generate a comprehensive recommendation that considers both overall and flood performance
5. Output detailed results to CSV files and a model recommendation text file

#### Test Mode (Subset of Experiments)

```bash
python ml_scripts/run_experiments.py --test
```

This will run only the first 3 experiment configurations, useful for testing the pipeline without running all 360 experiments.

#### Control Output Verbosity

```bash
python ml_scripts/run_experiments.py --logging detailed
```

Parameters:
- `--logging`: Control output verbosity level (choices: 'normal', 'detailed')
  - `normal`: Suppresses detailed ML pipeline output (default)
  - `detailed`: Shows all output from the ML pipeline

#### Clean Previous Results

```bash
python ml_scripts/run_experiments.py --clean
```

This will remove previous experiment results before running new experiments.

### Output Files

The experiments framework generates the following output files:

1. `experiment_results/experiment_results_final.csv`: Complete results for all experiments
2. `experiment_results/model_recommendation.txt`: Detailed recommendations based on experiment results
3. `experiment_results/flood_metrics_summary.csv`: Summary of flood-specific metrics for each model

## Current Model Performance

Based on the most recent experiments:

- **Linear Regression**: Training R² = 0.8206, Testing R² = -5.1459 (severe overfitting)
- **Random Forest**: Training R² = 0.9617, Testing R² = 0.5434 (best generalization)
- **XGBoost**: Training R² = 0.9802, Testing R² = 0.3673 (overfitting)
- **TPOT AutoML**: Training R² = 0.9851, Testing R² = 0.3806 (overfitting)

Key issues identified:
1. All models show signs of overfitting
2. Linear Regression performs very poorly on test data
3. Random Forest has the best generalization performance
4. Need to improve model generalization while maintaining good performance on flood events

## Flood Categories

Based on Bureau of Meteorology (BOM) classifications:

| Category | Water Level Range |
|----------|------------------|
| No Flooding | Below 1.7m |
| Minor Flooding | 1.7m - 2.6m |
| Moderate Flooding | 2.6m - 3.5m |
| Major Flooding | Above 3.5m |

## Key Hydrological Features

The model uses 21 lag features out of 45 total features (47% of all features):
- 6 Rainfall lag features
- 6 Tributary level lag features
- 6 Normalized level lag features
- 2 Dam level lag features
- 1 API lag feature

These lag features are hydrologically relevant as they capture the time delay between upstream rainfall/water levels and downstream effects at Brisbane. Different lag periods are used for different locations based on their distance from Brisbane:
- Closer locations (Brisbane rainfall): 1-2 day lags
- Mid-distance locations (Ipswich, Bremer): 2-3 day lags
- Furthest locations (Wivenhoe): 3-4 day lags

## Tributary Discharge Calculation

Tributary discharge values are calculated using tributary-specific rating curves following a power law relationship:

Q = a × H^b

Where:
- Q is discharge in ML/day
- H is river height in meters
- a and b are calibrated coefficients

The specific relationships are:
- Bremer River: Q = 153.67 × H^1.80 (R² = 0.51)
- Savages Crossing: Q = 1000.00 × H^1.42 (R² = 0.50)
- Lockyer Creek: Q = 151.02 × H^1.76 (R² = 0.70)

## Best Practices for Model Evaluation

When evaluating model performance, consider:

1. **Flood-specific metrics**: Focus on how well the model predicts flood events
2. **Lead time accuracy**: How early can the model predict a flood accurately
3. **Historical floods**: Test performance on known historical floods (2011, 2013, 2022)
4. **False positives vs. false negatives**: Evaluate the trade-off between missing floods and false alarms
5. **Weighted metrics**: Use metrics that balance normal conditions and flood events

## Future Improvements

Based on current performance, potential improvements include:

1. **Feature reduction**: The current model uses many lag features which may contribute to overfitting
2. **Regularization**: Increase regularization in all models to combat overfitting
3. **Ensemble methods**: Combine multiple models to improve generalization
4. **Time-based validation**: Use time-based validation instead of random splits to better evaluate predictive power
5. **Flood-specific training**: Train separate models specifically for flood conditions
