# Brisbane River Flood Prediction: Hydrological Feature Engineering

This document explains the advanced feature engineering approach used in the Brisbane River flood prediction models. The approach is designed to incorporate hydrological principles into the machine learning process, creating a more scientifically sound prediction system.

## Core Principles

Our feature engineering is guided by these hydrological principles:

1. **Upstream to Downstream Flow**: Water flows from upstream locations to downstream gauges with varying travel times
2. **Non-linear Flow Dynamics**: During heavy rain, water flows faster through the river system
3. **Catchment Saturation**: Saturated catchments respond differently to rainfall than dry catchments
4. **Tributary Contributions**: Multiple tributaries contribute to the main river with different timing and volumes

## Key Features

### 1. Location-Specific Time Lags

Different locations have different travel times to the Brisbane City gauge. We've optimized the lag features to keep only the most hydrologically relevant lag period for each location:

| Location | Optimal Lag Period | Rationale |
|----------|-------------|-----------|
| Brisbane Rainfall | 1 day | Local rainfall has quick impact |
| Ipswich Rainfall | 2 days | Upstream rainfall takes longer to affect Brisbane |
| Wivenhoe Rainfall | 3 days | Furthest upstream, longest travel time |
| Bremer River | 1 day | Major tributary with moderate travel time |
| Savages Crossing | 2 days | Upstream location with longer travel time |
| Lockyer Creek | 1 day | Tributary with moderate travel time |
| Wivenhoe Dam | 1 day | Dam releases have variable travel times |
| API (saturation) | 1 day | Catchment conditions affect response time |

This optimization reduces model complexity while preserving the hydrological relationships between locations and the Brisbane gauge.

### 2. Rainfall Intensity Features

Heavy rainfall changes how the river system behaves:

- `Rainfall3Day`: Cumulative 3-day rainfall (mm)
- `Rainfall7Day`: Cumulative 7-day rainfall (mm)

### 3. Catchment Saturation (API)

The Antecedent Precipitation Index (API) measures catchment saturation:

- `API`: API value (scaled by 100)

### 4. Interaction Features

To account for non-linear flow dynamics, we focus on using direct measurements rather than derived interaction features. This approach:

1. Preserves the original data integrity
2. Avoids data loss from missing values in multiple columns
3. Makes the model more interpretable

### 5. Normalized Tributary Level Features

To help the model understand flood risk levels at each tributary, we normalize the raw river heights based on Bureau of Meteorology (BOM) flood classification thresholds:

#### Bremer River at Walloon
- Minor Flood Level: 5.00m
- Moderate Flood Level: 6.50m
- Major Flood Level: 8.50m

`Bremer_Normalized` scales these values to a 0-1 range where:
- 0-0.33: No flooding to Minor flooding threshold
- 0.33-0.66: Minor to Moderate flooding
- 0.66-1.0: Moderate to Major flooding and above

#### Savages Crossing
- Minor Flood Level: 9.00m
- Moderate Flood Level: 16.00m
- Major Flood Level: 21.00m

`Savages_Normalized` scales these values to a 0-1 range.

#### Lockyer Creek at Rifle Range Road
- Minor Flood Level: 10.50m
- Moderate Flood Level: 12.00m
- Major Flood Level: 13.50m

`Lockyer_Normalized` scales these values to a 0-1 range.

### 6. Tidal Component

The Brisbane River at the Port Office gauge is influenced by tides:

- `tide_height`: Captures the tidal component of river height (capped at 1.7m)

## Removed Features

Importantly, we **do not** use previous Brisbane River heights as input features. This ensures the model learns from upstream conditions rather than relying on autoregressive patterns in the target variable itself.

## Implementation Details

The feature engineering is implemented in `ml_scripts/preprocess_data.py` with these key steps:

1. Create lag features for each location with appropriate time periods
2. Add rainfall intensity indicators
3. Add API-based features for catchment saturation
4. Create compound features for critical conditions (e.g., heavy rain on saturated catchment)

## Hydrological Basis

This approach is grounded in established hydrological principles:

- **Travel Time**: The time it takes water to flow from one point to another in a river system
- **Unit Hydrograph Theory**: How rainfall at different locations contributes to downstream flow
- **Antecedent Moisture Conditions**: How prior wetness affects a catchment's response to new rainfall
- **Non-linear Basin Response**: How river systems respond differently under different flow conditions

## Benefits for Prediction

This feature engineering approach:

1. Creates more realistic and physically-based predictions
2. Accounts for the non-linear nature of flood events
3. Provides earlier warning by using upstream conditions
4. Reduces reliance on autoregressive patterns in the target variable

## Input Parameters for Prediction

The final models use these four key inputs:

1. `rainfall_3day`: Rainfall in Brisbane in the last 3 days (mm)
2. `bremer_level`: Current Bremer River level (m)
3. `savages_level`: Current Savages Crossing level (m)
4. `wivenhoe_level`: Current Wivenhoe Dam level (% capacity)

From these inputs, the preprocessing system derives all the advanced features needed for accurate prediction.

## Core Philosophy

Our feature engineering is guided by three key principles:

1. **Physical Realism**: Features should reflect actual hydrological processes in the Brisbane River catchment
2. **Upstream Focus**: Predictions should rely on upstream conditions, not previous river heights
3. **Non-Linear Dynamics**: Features should capture the non-linear nature of flood events

## Hydrological Context

The Brisbane River system has several key components that influence river heights at the Port Office gauge:

- **Tributary Inflows**: Bremer River, Lockyer Creek, and other tributaries
- **Wivenhoe Dam**: Major flood mitigation infrastructure that regulates flow
- **Rainfall Patterns**: Spatial and temporal distribution across the catchment
- **Tidal Influence**: The Port Office gauge is within the tidal reach

## Missing Value Handling

To handle missing tributary data:

1. **Direct Filling**: Missing values in tributary level features (Bremer_Level, Savages_Level, Lockyer_Level) are filled with 0, representing no flooding condition.

2. **Normalized Features**: Missing values in normalized features are filled with 0 (representing no flooding).

This approach simplifies the preprocessing pipeline while providing the model with usable values when data is missing.

## Evaluation and Validation

The effectiveness of our feature engineering approach is validated by:

1. Improved model performance metrics (R², RMSE, MAE)
2. Better generalization to unseen data
3. More accurate predictions during flood events
4. Physically realistic feature importance rankings
5. Consistency with hydrological understanding of the Brisbane River system

## Flood Classification

We use the Bureau of Meteorology (BOM) classification for the Brisbane River:

1. No Flooding: Below 1.7m
2. Minor Flooding: 1.7m - 2.6m
3. Moderate Flooding: 2.6m - 3.5m
4. Major Flooding: Above 3.5m

These thresholds inform our tidal component threshold and flood event weighting.
