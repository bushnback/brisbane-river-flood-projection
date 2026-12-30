# Brisbane River Project Data Generator

## Overview

This project generates synthetic river height data for the Brisbane River, integrating real historical data with modeled data to create a comprehensive dataset spanning from 1840 to the present day. The system incorporates historical flood events, tributary data, and Wivenhoe Dam influences to create realistic river height patterns.

Additionally, the project includes machine learning models to predict Brisbane River heights based on upstream conditions, using advanced hydrological feature engineering.

## Project Structure

The project consists of two main components:

### 1. Data Generation Component

Four main Python scripts for generating synthetic data:

1. **brisbane_river_generator.py** - Main script that orchestrates the entire data generation process
2. **brisbane_river_core.py** - Core functionality including data loading and hydrological modeling
3. **brisbane_river_data_processor.py** - Data processing functions for tributaries and Wivenhoe Dam
4. **brisbane_river_visualizations.py** - Creates visualizations from the generated data

### 2. Machine Learning Component

Several scripts for predicting river heights:

1. **ml_scripts/preprocess_data.py** - Preprocesses data with advanced hydrological feature engineering
2. **ml_scripts/linear_regression_model.py** - Linear regression model for river height prediction
3. **ml_scripts/random_forest_model.py** - Random forest model with anti-overfitting measures
4. **ml_scripts/xgboost_model.py** - XGBoost model with regularization
5. **ml_scripts/tpot_model.py** - AutoML model using TPOT (optional)
6. **ml_scripts/model_evaluation.py** - Evaluation metrics and visualization functions
7. **ml_scripts/run_ml_pipeline.py** - Orchestrates the entire ML workflow
8. **ml_scripts/save_models_for_inference.py** - Saves models for deployment
9. **prediction_app.py** - Flask web application for making predictions

### Directory Structure

```
Brisbane River Project Data Generator/
│
├── brisbane_river_generator.py      # Main data generation script
├── brisbane_river_core.py           # Core functionality
├── brisbane_river_data_processor.py # Data processing functions
├── brisbane_river_visualizations.py # Visualization functions
├── README.md                        # This documentation
├── FEATURE_ENGINEERING.md           # Documentation of ML feature engineering
├── DATA_PREPARATION.md              # Documentation of data preparation
├── MACHINE_LEARNING.md              # Documentation of machine learning models
├── prediction_app.py                # Web app for making predictions
│
├── data/                            # Input data directory
│   ├── Brisbane City Gauge -BNA8552015 to 2024.csv     # Brisbane gauge data
│   ├── IDCJAC0009_040214_1800_Data.csv                 # Rainfall data
│   ├── IDCJAC0009_040237_1800_Data.csv                 # Rainfall data
│   ├── 143107A Bremer River at Walloon 1961.csv        # Bremer River data
│   ├── 143210B - Lockyer Creek at Rifle Range Road form 1988.csv # Lockyer Creek data
│   ├── Savages Crossing River Monitorting 1958.csv     # Savages Crossing data
│   └── Wivenhoe.csv                                    # Wivenhoe Dam data
│
├── ml_scripts/                      # Machine learning scripts
│   ├── preprocess_data.py           # Data preprocessing with feature engineering
│   ├── linear_regression_model.py   # Linear regression model
│   ├── random_forest_model.py       # Random forest model
│   ├── xgboost_model.py             # XGBoost model
│   ├── tpot_model.py                # TPOT AutoML model
│   ├── model_evaluation.py          # Evaluation metrics and visualization
│   ├── run_ml_pipeline.py           # ML pipeline orchestration
│   ├── save_models_for_inference.py # Save models for deployment
│   ├── processed_data/              # Processed data for ML
│   ├── model_results/               # Trained models and metrics
│   └── model_comparison/            # Model comparison results
│
├── inference/                       # Saved models for inference
│   ├── linear_regression_model.pkl  # Linear regression model
│   ├── random_forest_model.pkl      # Random forest model
│   ├── xgboost_model.json           # XGBoost model
│   ├── scaler.pkl                   # Feature scaler
│   ├── feature_names.pkl            # Feature names
│   └── README.md                    # Inference documentation
│
├── templates/                       # Web app templates
│   └── index.html                   # Prediction interface
│
└── output/                          # Generated output directory
    ├── synthetic_brisbane_port_gauge.csv  # Generated synthetic data
    ├── annual_maximums_histogram.png      # Visualization of annual maximum heights
    ├── flood_category_distribution.png    # Distribution of flood categories
    ├── flood_event_*.png                  # Historical flood event visualizations
    ├── long_term_river_heights.png        # Long-term river height trends
    ├── rainfall_river_relationship.png    # Rainfall-river height relationship
    └── recent_river_heights.png           # Recent river heights
```

## Machine Learning Component

The machine learning component predicts Brisbane River heights using upstream conditions and advanced hydrological feature engineering.

### Feature Engineering Approach

Our feature engineering is based on hydrological principles:

1. **Location-Specific Time Lags**: Different upstream locations have different travel times to Brisbane
2. **Non-linear Flow Dynamics**: Water flows faster during heavy rain
3. **Catchment Saturation**: Using API (Antecedent Precipitation Index) to model soil moisture
4. **Interaction Features**: Modeling complex relationships between rainfall, tributaries, and dam levels
5. **Normalized Tributary Features**: Converting river heights to normalized values based on Bureau of Meteorology flood thresholds

For detailed documentation on feature engineering, see [FEATURE_ENGINEERING.md](./FEATURE_ENGINEERING.md).
For information about data preparation and preprocessing, see [DATA_PREPARATION.md](./DATA_PREPARATION.md).
For details on machine learning models and evaluation, see [MACHINE_LEARNING.md](./MACHINE_LEARNING.md).

## Project Documentation

The project includes comprehensive documentation split across several files, each focusing on a specific aspect:

| Document | Purpose |
|----------|---------|
| [README.md](./README.md) | Main project overview, structure, and basic usage instructions |
| [DATA_PREPARATION.md](./DATA_PREPARATION.md) | Details about data sources, preprocessing, and input file structure |
| [FEATURE_ENGINEERING.md](./FEATURE_ENGINEERING.md) | Explains the hydrological feature engineering approach and principles |
| [MACHINE_LEARNING.md](./MACHINE_LEARNING.md) | Details the ML methodology, models, and general evaluation approach |
| [FLOOD_EVALUATION.md](./FLOOD_EVALUATION.md) | Specialized flood evaluation metrics and framework for model assessment |
| [ML_PIPELINE_AND_EXPERIMENTS.md](./ML_PIPELINE_AND_EXPERIMENTS.md) | Detailed documentation of ML pipeline and experiments framework |
| [inference/INFERENCE.md](./inference/INFERENCE.md) | Guide for using the trained models for inference and predictions |

### ML Models

The project includes several machine learning models:

1. **Linear Regression**: Simple, interpretable baseline model
2. **Random Forest**: Tree-based model with anti-overfitting measures
3. **XGBoost**: Gradient boosting model with regularization
4. **TPOT AutoML**: Optional automated machine learning pipeline optimization

### Running the ML Pipeline

To train and evaluate all models:

```bash
python ml_scripts/run_ml_pipeline.py
```

You can toggle TPOT on/off at the top of the script (it can take a long time to run).

### Making Predictions

1. First, save the trained models for inference:
   ```bash
   python ml_scripts/save_models_for_inference.py
   ```

2. Then run the prediction web app:
   ```bash
   python prediction_app.py
   ```

3. Open a browser to http://localhost:5000

### Input Parameters for Prediction

The models use these four key inputs:

1. Rainfall in last 3 days (mm)
2. Bremer River level (m)
3. Savages Crossing level (m)
4. Wivenhoe Dam level (% capacity)

## How the Scripts Work

### 1. brisbane_river_generator.py

This is the main script that orchestrates the entire data generation process. When executed, it:

1. Loads real river gauge and rainfall data
2. Generates a baseline of river heights for the entire period (1840-present)
3. Adds rainfall patterns and applies a rainfall-runoff model
4. Incorporates known historical flood events
5. Integrates Wivenhoe Dam data (post-1984)
6. Integrates tributary river data (Bremer River, Lockyer Creek, Savages Crossing)
7. Saves the synthetic data to a CSV file
8. Runs the visualization script to generate charts

**Usage:**
```bash
python brisbane_river_generator.py
```

### 2. brisbane_river_core.py

This script contains the core functionality for the data generation process, including:

- Constants for flood levels and historical flood events
- Data loading functions for river gauge and rainfall data
- Functions to create realistic flood waveforms
- Rainfall generation and rainfall-runoff modeling
- Flood level categorization (Minor, Moderate, Major)

Key functions:
- `load_data()`: Loads river gauge and rainfall data from CSV files
- `create_smooth_flood_waveform()`: Generates realistic flood hydrographs
- `generate_rainfall_efficiently()`: Creates rainfall patterns
- `apply_rainfall_runoff_model()`: Models the effect of rainfall on river heights
- `categorize_flood_levels()`: Categorizes water levels into flood categories

### 3. brisbane_river_data_processor.py

This script handles the loading and processing of tributary river data and Wivenhoe Dam data:

- Loading and cleaning Wivenhoe Dam level data
- Loading and processing tributary river data (Bremer River, Lockyer Creek, Savages Crossing)
- Synthesizing missing dam levels based on rainfall patterns
- Integrating tributary and dam data into the main dataset

Key functions:
- `load_wivenhoe_data()`: Loads and processes Wivenhoe Dam data
- `load_tributary_data()`: Loads data from tributary rivers
- `synthesize_dam_levels()`: Fills missing dam levels with synthetic data
- `integrate_tributary_data()`: Merges tributary data into the main dataset
- `integrate_wivenhoe_data()`: Merges Wivenhoe Dam data into the main dataset

### 4. brisbane_river_visualizations.py

This script creates visualizations from the generated synthetic data:

- Annual maximum river heights histogram (similar to BOM charts)
- Long-term river height visualization with flood levels
- Flood category distribution
- Detailed visualizations for key historical floods (1841, 1893, 1974, 2011)
- Recent river height trends
- Rainfall-river height relationship visualization

Key functions:
- `create_histogram_style_visualization()`: Creates annual maximum histogram
- `create_long_term_visualization()`: Shows long-term river height trends
- `create_flood_category_distribution()`: Visualizes flood category distribution
- `create_historical_flood_visualizations()`: Creates detailed flood event charts
- `create_recent_data_visualization()`: Shows recent river height trends
- `create_rainfall_river_relationship_visualization()`: Shows rainfall-river height relationship

## Running the Project

### Option 1: Running Data Generation and ML Pipeline Separately

1. Generate the synthetic data:
   ```bash
   python brisbane_river_generator.py
   ```
   This will create the synthetic data and visualizations in the `output` directory.

2. Run the machine learning pipeline:
   ```bash
   python ml_scripts/run_ml_pipeline.py
   ```
   This will train and evaluate all models, with results in the `ml_scripts` subdirectories.

### Option 2: Running the Complete Pipeline with One Command

You can now run the entire process (data generation and machine learning) with a single command by enabling the data generation option in the ML pipeline:

1. Open `ml_scripts/run_ml_pipeline.py` and set the configuration options:
   ```python
   # Set to True to run data generation before ML pipeline
   GENERATE_DATA = True
   
   # Set to True to save models for inference after pipeline completion
   SAVE_MODELS_FOR_INFERENCE = True
   ```

2. Run the complete pipeline:
   ```bash
   python ml_scripts/run_ml_pipeline.py
   ```

This will:
- Generate the synthetic data (if GENERATE_DATA is True)
- Preprocess the data for machine learning
- Train and evaluate all models
- Save the models for inference (if SAVE_MODELS_FOR_INFERENCE is True)

### Running the Prediction Web App

After running the pipeline with models saved for inference:

```bash
python prediction_app.py
```

Then open a browser to http://localhost:5000

## Data Sources

The project uses the following data sources:

1. **Brisbane City Gauge Data**: River height measurements from the Brisbane Port Office gauge
2. **Rainfall Data**: Daily rainfall measurements from Brisbane weather stations
3. **Tributary Data**: River height and discharge data from:
   - Bremer River at Walloon (since 1961)
   - Lockyer Creek at Rifle Range Road (since 1988)
   - Savages Crossing (since 1958)
4. **Wivenhoe Dam Data**: Dam level data since its completion in 1984

## Output

The main output is a comprehensive CSV file (`synthetic_brisbane_port_gauge.csv`) containing:

- Daily river heights from 1840 to present
- Rainfall data
- Flood categorization
- Wivenhoe Dam levels (post-1984)
- Tributary river data

Additionally, the project generates several visualizations saved as PNG files in the output directory.

## Dependencies

- pandas
- numpy
- matplotlib
- scipy
- scikit-learn
- xgboost
- tpot (optional)
- flask
- joblib

## Notes

- The system uses a combination of real data where available and synthetic data for historical periods
- Historical flood events are accurately represented based on recorded peak heights
- Wivenhoe Dam's influence on flood mitigation is modeled for the post-1984 period
- Tributary influences are incorporated where data is available
