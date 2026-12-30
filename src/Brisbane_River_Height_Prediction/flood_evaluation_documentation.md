# Brisbane River Flood Prediction Evaluation Framework

## Overview

This documentation describes the enhanced evaluation framework for the Brisbane River flood prediction models. The framework is designed to evaluate model performance with a specific focus on flood events, which are critical but represent less than 2% of the dataset.

## Problem Statement

Traditional evaluation metrics like overall R² or RMSE can be misleading for flood prediction models because:

1. Flood events are rare (less than 2% of the dataset)
2. A model could achieve excellent overall metrics by simply predicting normal conditions
3. For non-flood events, the model can mostly mirror tide height and get good results
4. Accurate flood prediction is more critical than accurate normal condition prediction

## Solution: Specialized Flood Evaluation

The framework provides specialized evaluation metrics that:

1. Separate evaluation for flood vs. non-flood events
2. Calculate flood-specific metrics (RMSE, detection rate, etc.)
3. Create a weighted score that prioritizes flood prediction
4. Allow configurable balance between flood and normal accuracy

## Components

### 1. Flood Metrics Evaluation Script (`evaluate_flood_metrics.py`)

This script evaluates model performance specifically on flood events:

- **Flood-specific metrics**:
  - Flood RMSE and MAE (accuracy of water level predictions during floods)
  - Flood R² (coefficient of determination for flood events)
  - Flood detection rate (correctly identifying when floods occur)
  - False alarm rate (incorrectly predicting floods)
  - Flood category accuracy (correctly classifying severity)

- **Non-flood metrics**:
  - Non-flood RMSE and MAE
  - Non-flood R²
  - Non-flood category accuracy

- **Weighted scores**:
  - Weighted RMSE (balancing flood and normal accuracy)
  - Weighted R² (balancing flood and normal accuracy)
  - Overall category accuracy

- **Visualizations**:
  - Bar charts comparing metrics across models
  - Scatter plots of actual vs. predicted water levels
  - Error distribution by water level

### 2. Integration with Experiment Framework (`run_experiments.py`)

The experiment framework has been significantly enhanced to:

- **Integrated Flood Metrics**: Flood metrics are now calculated directly during the main experiment run, rather than as a separate post-processing step
- **Unified Evaluation**: Each experiment configuration is evaluated on both standard metrics (RMSE, R²) and flood-specific metrics in a single pass
- **Prioritized Selection**: Models can be selected based on their flood performance rather than just overall metrics
- **Comprehensive Results**: All metrics (standard and flood-specific) are stored in a single results dataframe
- **Configurable Prioritization**: Global constants control whether to prioritize flood metrics (PRIORITIZE_FLOOD_METRICS) and the weight given to flood metrics (FLOOD_WEIGHT)
- **Automatic Filtering**: Models without flood data are automatically excluded from consideration for the final recommendations
- **Configurable Output Verbosity**: Control the amount of output shown during experiment runs

This integrated approach ensures that flood performance is considered from the beginning of the model selection process, rather than as an afterthought.

## Usage

### Option 1: Run Full Experiments with Integrated Flood Evaluation

```bash
python ml_scripts/run_experiments.py
```

This will:
1. Run all 360 experiment configurations
2. For each configuration, calculate both standard and flood-specific metrics
3. Analyze all metrics and select the best models based on configurable criteria
4. Generate a comprehensive recommendation that considers both overall and flood performance
5. Output detailed results to CSV files and a model recommendation text file

The selection criteria can be adjusted by modifying these constants in the script:
- `PRIORITIZE_FLOOD_METRICS`: When True, flood metrics are given priority in model selection
- `FLOOD_WEIGHT`: Controls the balance between flood and non-flood metrics (0.7 = 70% weight on flood metrics)

### Option 2: Run in Test Mode with Fewer Experiments

```bash
python ml_scripts/run_experiments.py --test
```

This will:
1. Run a small subset of experiments (first 3 configurations)
2. Calculate both standard and flood-specific metrics for these configurations
3. Generate the same comprehensive analysis but with fewer experiments
4. Useful for testing the pipeline without running all 360 experiments

### Option 3: Control Output Verbosity

```bash
python ml_scripts/run_experiments.py --logging detailed
```

Parameters:
- `--logging`: Control output verbosity level (choices: 'normal', 'detailed')
  - `normal`: Suppresses detailed ML pipeline output (default)
  - `detailed`: Shows all output from the ML pipeline

### Option 4: Clean Previous Results

```bash
python ml_scripts/run_experiments.py --clean
```

This will:
1. Remove previous experiment results before running new experiments
2. Ensures a clean slate for new experiment runs

### Option 5: Customize Flood Evaluation

```bash
python ml_scripts/evaluate_flood_metrics.py --flood_weight 0.8 --prioritize_r2
```

Parameters:
- `--flood_weight`: Weight given to flood metrics (0-1, default: 0.7)
- `--prioritize_r2`: Use R² instead of RMSE for ranking models
- `--flood_threshold`: Threshold for defining a flood event (default: 1.7m)

## Evaluation Metrics

### Flood-Specific Metrics

| Metric | Description |
|--------|-------------|
| Flood RMSE | Root Mean Squared Error for water levels during flood events |
| Flood MAE | Mean Absolute Error for water levels during flood events |
| Flood R² | Coefficient of determination for flood events |
| Flood Detection Rate | Percentage of actual flood events correctly predicted |
| False Alarm Rate | Percentage of predicted flood events that weren't actual floods |
| Flood Category Accuracy | Percentage of flood events with correctly predicted severity category |

### Non-Flood Metrics

| Metric | Description |
|--------|-------------|
| Non-Flood RMSE | Root Mean Squared Error for water levels during normal conditions |
| Non-Flood MAE | Mean Absolute Error for water levels during normal conditions |
| Non-Flood R² | Coefficient of determination for normal conditions |
| Non-Flood Category Accuracy | Percentage of normal days with correctly predicted category |

### Weighted Scores

| Metric | Description |
|--------|-------------|
| Weighted RMSE | Weighted average of Flood RMSE and Non-Flood RMSE |
| Weighted R² | Weighted average of Flood R² and Non-Flood R² |
| Overall Category Accuracy | Percentage of days with correctly predicted category (flood or non-flood) |

## Flood Categories

Based on Bureau of Meteorology (BOM) classifications:

| Category | Water Level Range |
|----------|------------------|
| No Flooding | Below 1.7m |
| Minor Flooding | 1.7m - 2.6m |
| Moderate Flooding | 2.6m - 3.5m |
| Major Flooding | Above 3.5m |

## Output Files

The framework generates the following output files:

1. `flood_metrics/flood_metrics.csv`: Comprehensive metrics for each model
2. `flood_metrics/rmse_comparison.png`: Bar chart comparing RMSE across models
3. `flood_metrics/r2_comparison.png`: Bar chart comparing R² across models
4. `flood_metrics/flood_detection_metrics.png`: Bar chart comparing flood detection metrics
5. `flood_metrics/{model}_scatter.png`: Scatter plots of actual vs. predicted heights

## Interpreting Results

When analyzing the results, consider:

1. **Best Overall Model**: The model with the best weighted score, balancing flood and normal performance
2. **Best Flood Model**: The model with the best flood-specific metrics
3. **Trade-offs**: Some models may excel at flood detection but have higher false alarm rates

## Example Output

```
=== Flood Metrics Summary ===

Linear Regression:
  Overall RMSE:   0.1245 m
  Overall R²:      0.8206
  Normal RMSE:    0.0823 m (3650 days)
  Normal R²:       0.8542
  Flood RMSE:     0.3421 m (75 days)
  Flood R²:        0.4231
  Flood Detection: 85.3%
  False Alarms:    12.4%
  Weighted RMSE:  0.2623 m
  Weighted R²:     0.5632

Random Forest:
  Overall RMSE:   0.0986 m
  Overall R²:      0.9617
  Normal RMSE:    0.0756 m (3650 days)
  Normal R²:       0.9723
  Flood RMSE:     0.2134 m (75 days)
  Flood R²:        0.7865
  Flood Detection: 92.0%
  False Alarms:    8.7%
  Weighted RMSE:  0.1732 m
  Weighted R²:     0.8412

XGBoost:
  Overall RMSE:   0.0876 m
  Overall R²:      0.9802
  Normal RMSE:    0.0698 m (3650 days)
  Normal R²:       0.9845
  Flood RMSE:     0.1876 m (75 days)
  Flood R²:        0.8234
  Flood Detection: 94.7%
  False Alarms:    7.2%
  Weighted RMSE:  0.1523 m
  Weighted R²:     0.8712

=== Best Models ===
  Best Overall:  XGBoost (RMSE: 0.0876)
  Best Normal:   XGBoost (RMSE: 0.0698)
  Best Flood:    XGBoost (RMSE: 0.1876)
  Best Weighted: XGBoost (RMSE: 0.1523)

Recommendation: Use XGBoost for the best balance of flood and normal prediction accuracy.

## Logging Output

The framework now includes a logging feature that allows users to control the verbosity of the output. This feature can be enabled by using the `--logging` command-line option. For example:

```bash
python ml_scripts/run_experiments.py --logging detailed
```

This will show all output from the ML pipeline, including detailed information about the models and their performance.

## Conclusion

This evaluation framework provides a more comprehensive and balanced assessment of flood prediction models, ensuring that the selected model performs well not just overall, but specifically during the critical flood events that represent a small but important portion of the dataset.
