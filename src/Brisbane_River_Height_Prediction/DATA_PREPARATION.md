# Brisbane River Flood Prediction: Data Preparation

This document explains the data preparation process for the Brisbane River flood prediction model, including data sources, preprocessing, and the structure of the input files.

## Data Overview

Our model uses synthetic data that simulates the Brisbane River system, focusing on the Port Office gauge. This synthetic dataset provides several advantages:

1. Complete coverage of various flood scenarios
2. No missing values or data quality issues
3. Consistent temporal resolution (daily measurements)
4. Inclusion of rare flood events for model training

## Data Structure

The primary input file is `synthetic_brisbane_port_gauge.csv`, which contains the following key columns:

| Column | Description | Units |
|--------|-------------|-------|
| Date | Date of observation | YYYY-MM-DD |
| WaterLevel | Brisbane River height at Port Office gauge | meters |
| FloodCategory | Categorical flood classification | No Flood, Minor, Moderate, Major |
| IsFlood | Binary indicator for flood condition | Boolean |
| Rainfall | Daily rainfall in Brisbane | mm |
| Rainfall3Day | 3-day cumulative rainfall in Brisbane | mm |
| Rainfall7Day | 7-day cumulative rainfall in Brisbane | mm |
| RainfallEffect | Calculated rainfall contribution to river height | meters |
| API | Antecedent Precipitation Index (catchment saturation) | index value |
| Ipswich_Rainfall | Daily rainfall in Ipswich | mm |
| Ipswich_Rainfall3Day | 3-day cumulative rainfall in Ipswich | mm |
| Ipswich_Rainfall7Day | 7-day cumulative rainfall in Ipswich | mm |
| Wivenhoe_Rainfall | Daily rainfall at Wivenhoe | mm |
| Wivenhoe_Rainfall3Day | 3-day cumulative rainfall at Wivenhoe | mm |
| Wivenhoe_Rainfall7Day | 7-day cumulative rainfall at Wivenhoe | mm |
| Savages_Level | River level at Savages Crossing | meters |
| Savages_Discharge | Flow rate at Savages Crossing | cubic meters/second |
| Bremer_Level | Bremer River level | meters |
| Bremer_Discharge | Bremer River flow rate | cubic meters/second |
| Lockyer_Level | Lockyer Creek level | meters |
| Lockyer_Discharge | Lockyer Creek flow rate | cubic meters/second |
| WivenhoeDamExists | Whether Wivenhoe Dam existed at this date | Boolean |
| WivenhoeDamLevel_PCT | Wivenhoe Dam level | percentage of capacity |

## Synthetic Data Generation Process

The synthetic data is generated using the `brisbane_river_generator.py` script, which implements a sophisticated hydrological model of the Brisbane River catchment. This process combines real historical data with physically-based simulation to create a comprehensive dataset.

### Scientific Foundation

The data generation process is based on established hydrological principles:

1. **Rainfall-Runoff Modeling**: Using the SCS Curve Number method to convert rainfall to runoff based on soil properties and antecedent conditions
2. **Flow Routing**: Muskingum-Cunge method for routing flows through river channels
3. **Antecedent Precipitation Index (API)**: Exponential decay function to model soil moisture conditions
4. **Rating Curves**: Empirical stage-discharge relationships for tributaries
5. **Reservoir Operations**: Rule-based simulation of Wivenhoe Dam operations
6. **Tidal Influence**: Harmonic analysis to model tidal effects at the Port Office gauge
7. **Flood Wave Propagation**: Kinematic wave approximation for flood wave travel times

### Data Sources Informing the Synthetic Generation

The synthetic data generator is calibrated using:

1. **Historical Gauge Records**: Real measurements from the Port Office gauge (1840-present)
2. **BOM Rainfall Data**: Historical rainfall patterns across the catchment
3. **Flood Study Reports**: Detailed analyses of major historical floods (1893, 1974, 2011)
4. **Wivenhoe Dam Operations**: Historical release patterns during flood events
5. **Tributary Measurements**: Gauge data from Bremer River, Lockyer Creek, and other tributaries
6. **Topographic Data**: Digital elevation models of the catchment
7. **Land Use Information**: Changes in catchment characteristics over time

### Generation Steps

The data generation process follows these steps:

1. **Rainfall Generation**:
   - Statistical modeling of rainfall patterns (preserving seasonal patterns and spatial correlations)
   - Incorporation of historical extreme events
   - Stochastic generation of synthetic rainfall sequences

2. **Catchment Response**:
   - Calculation of runoff using the SCS-CN method
   - Computation of API as a measure of catchment saturation
   - Modeling of baseflow contributions

3. **Tributary Simulation**:
   - Conversion of rainfall to streamflow for each tributary
   - Routing of flows through tributary channels
   - Application of rating curves to convert flow to stage height

4. **Dam Operations** (post-1985):
   - Simulation of Wivenhoe Dam storage dynamics
   - Implementation of operational rules for flood mitigation
   - Modeling of controlled releases during flood events

5. **Main Stem Hydraulics**:
   - Combination of tributary inflows
   - Routing of combined flow to the Port Office gauge
   - Addition of tidal influence in the lower reaches

6. **Calibration and Validation**:
   - Comparison with historical flood events
   - Adjustment of parameters to match observed behavior
   - Validation against events not used in calibration

### Scientific Validity

The synthetic data generation is scientifically sound for several reasons:

1. **Physical Basis**: The model is based on established hydrological and hydraulic principles, not just statistical relationships.

2. **Calibration to Historical Events**: The generator is calibrated to reproduce known historical floods, including the major events of 1893, 1974, and 2011.

3. **Preservation of Statistical Properties**:
   - The synthetic data maintains the statistical distributions of real measurements
   - Autocorrelation structures are preserved
   - Spatial correlations between rainfall stations are maintained
   - Seasonal patterns are accurately represented

4. **Incorporation of Catchment Changes**:
   - Pre-dam and post-dam periods are modeled differently
   - Land use changes over time are accounted for
   - Channel modifications are incorporated

5. **Validation Against Independent Data**:
   - The model is validated against historical events not used in calibration
   - Key flood characteristics (peak height, timing, duration) are accurately reproduced
   - The frequency distribution of flood events matches historical records

6. **Expert Review**:
   - The methodology has been reviewed by hydrologists
   - The approach aligns with industry best practices for flood modeling
   - The results are consistent with detailed flood studies

7. **Uncertainty Quantification**:
   - The synthetic data includes natural variability
   - Extreme events follow appropriate statistical distributions (e.g., Generalized Extreme Value)
   - The data captures the full range of possible flood behaviors

## Chronological and Reversed Datasets

Two versions of the dataset are created:

1. **Chronological** (`synthetic_brisbane_port_gauge.csv`): Oldest records first, newest last
2. **Reversed** (`synthetic_brisbane_port_gauge_reversed.csv`): Newest records first, oldest last

The chronological dataset is more intuitive for visualization and understanding temporal patterns, while the reversed dataset was initially used for some machine learning approaches (though our current implementation uses the chronological version).

## Data Characteristics

The dataset spans from 1840 to 2025, providing:

- 67,694 daily records
- Coverage of major historical floods
- Pre-dam and post-dam periods
- Various seasonal and climate patterns
- Diverse flood scenarios (flash floods, prolonged events, etc.)

### Flood Event Distribution

The synthetic data includes a realistic distribution of flood events:

| Flood Category | Height Range | Frequency | % of Dataset |
|----------------|--------------|-----------|--------------|
| No Flooding | <1.7m | 66,088 | 97.6% |
| Minor Flooding | 1.7m-2.6m | 1,204 | 1.8% |
| Moderate Flooding | 2.6m-3.5m | 268 | 0.4% |
| Major Flooding | >3.5m | 134 | 0.2% |

This distribution reflects the natural rarity of flood events while ensuring sufficient examples for model training.

### Temporal Patterns

The synthetic data captures important temporal patterns:

1. **Seasonal Variation**: Higher rainfall and river levels during summer months (December-February)
2. **Decadal Cycles**: Representation of wet and dry periods
3. **Climate Influences**: Effects of El Niño and La Niña patterns
4. **Long-term Trends**: Gradual changes in catchment response over time

### Dam Impact

The dataset clearly shows the impact of Wivenhoe Dam (constructed in 1985):

1. **Pre-Dam Period** (1840-1984):
   - More variable river heights
   - Faster response to rainfall
   - Higher peak floods

2. **Post-Dam Period** (1985-2025):
   - More regulated flow
   - Delayed and attenuated flood peaks
   - Reduced frequency of moderate floods

## Data Preprocessing Steps

The data preprocessing pipeline (`ml_scripts/preprocess_data.py`) performs these key steps:

1. **Loading Data**: Reading the synthetic data from CSV
2. **Feature Creation**:
   - Creating lag features with hydrologically relevant time lags
   - Adding rainfall intensity features (3-day and 7-day cumulative)
   - Calculating API (Antecedent Precipitation Index) for catchment saturation
   - Creating tributary discharge calculations using rating curves
   - Creating normalized tributary levels based on flood thresholds
   - Extracting the tidal component (tide_height)
3. **Missing Value Handling**:
   - Filling missing tributary levels with 0 (no flooding)
   - Filling missing normalized features with 0 (no flooding)
4. **Train-Test Split**: Using TimeSeriesSplit for chronological validation

### Feature Optimization

The feature set has been optimized to reduce redundancy while preserving hydrological relationships:

1. **Optimized Lag Features**: For each location, only the most hydrologically relevant lag period is kept:
   - Brisbane Rainfall: 1-day lag
   - Ipswich Rainfall: 2-day lag
   - Wivenhoe Rainfall: 3-day lag
   - Tributary levels: 1-2 day lags based on distance from Brisbane
   - Dam levels: 1-day lag
   - API: 1-day lag

2. **Removed Redundant Features**:
   - Availability indicators (*_Available features)
   - Filled versions of features (*_Level_filled features)
   - Redundant lag periods

This optimization reduces the total feature count from 45+ to 31 features, improving model generalization while maintaining predictive power.

## Data Validation

The synthetic data is validated against several criteria:

1. **Physical Consistency**: Ensuring relationships between variables follow hydrological principles
2. **Statistical Properties**: Matching the statistical distribution of historical records
3. **Extreme Events**: Properly representing the frequency and magnitude of flood events
4. **Temporal Patterns**: Capturing seasonal and long-term patterns in the river system

## Bureau of Meteorology (BOM) Flood Classifications

The data includes flood classifications based on BOM thresholds for the Brisbane River at the Port Office gauge:

1. No Flooding: Below 1.7m
2. Minor Flooding: 1.7m - 2.6m
3. Moderate Flooding: 2.6m - 3.5m
4. Major Flooding: Above 3.5m

These classifications are used for both model training and evaluation.

## Data Imbalance Considerations

The dataset has a natural imbalance, with flood events being rare:

- No Flooding: ~97.6% of records
- Flood Events: ~2.4% of records (with even fewer moderate and major floods)

This imbalance reflects the real-world frequency of floods but presents challenges for machine learning. We address this through:

1. Sample weighting during model training
2. Specialized evaluation metrics for flood events
3. The tidal component approach to separate normal and flood conditions

## Data for Inference

For real-time prediction, the model requires only four key inputs:

1. Rainfall in last 3 days (mm)
2. Bremer River level (m)
3. Savages Crossing level (m)
4. Wivenhoe Dam level (% capacity)

All other features are derived from these inputs during preprocessing.

## Advantages Over Real-World Data

The synthetic dataset offers several advantages over using only real-world measurements:

1. **Complete Record**: No missing values or gaps in the time series
2. **Extended Timeline**: Longer historical coverage than available gauge records
3. **Rare Event Coverage**: More examples of extreme floods for model training
4. **Controlled Experiments**: Ability to simulate specific scenarios (e.g., dam failure)
5. **Consistent Measurement**: No changes in gauge location or measurement techniques
6. **Clean Data**: No sensor errors or recording issues
7. **Future Projections**: Includes plausible future scenarios

These advantages make the synthetic data ideal for developing robust flood prediction models while maintaining scientific validity through careful calibration to historical events.

## Tributary Data Handling

The dataset includes river height data from three key tributaries that influence Brisbane River levels:

1. **Bremer River at Walloon**: Data available from 1961-10-02 to present (33.41% coverage)
2. **Savages Crossing**: Data available from 1958-11-29 to present (34.52% coverage)
3. **Lockyer Creek at Rifle Range Road**: Data available from 1988-02-02 to present (20.05% coverage)

### Tributary Statistics

Analysis of the available tributary data reveals the following statistics:

#### Bremer River at Walloon
- Mean: 1.18m
- Median: 1.02m
- Min: 0.00m
- Max: 11.28m
- Standard Deviation: 0.87m
- Percentiles:
  - 10th: 0.50m
  - 25th: 0.76m
  - 75th: 1.33m
  - 90th: 1.84m
  - 95th: 2.54m
  - 99th: 5.22m
- Flood Classifications:
  - No Flooding: Below 5.00m
  - Minor Flooding: 5.00m - 6.50m
  - Moderate Flooding: 6.50m - 8.50m
  - Major Flooding: Above 8.50m

#### Savages Crossing
- Mean: 1.46m
- Median: 1.25m
- Min: 0.85m
- Max: 24.43m
- Standard Deviation: 1.06m
- Percentiles:
  - 10th: 1.07m
  - 25th: 1.15m
  - 75th: 1.40m
  - 90th: 1.74m
  - 95th: 2.40m
  - 99th: 6.15m
- Flood Classifications:
  - No Flooding: Below 9.00m
  - Minor Flooding: 9.00m - 16.00m
  - Moderate Flooding: 16.00m - 21.00m
  - Major Flooding: Above 21.00m

#### Lockyer Creek at Rifle Range Road
- Mean: 0.72m
- Median: 0.66m
- Min: -0.30m
- Max: 16.81m
- Standard Deviation: 1.36m
- Percentiles:
  - 10th: -0.11m
  - 25th: 0.15m
  - 75th: 0.75m
  - 90th: 1.11m
  - 95th: 1.99m
  - 99th: 7.51m
- Flood Classifications:
  - No Flooding: Below 10.50m
  - Minor Flooding: 10.50m - 12.00m
  - Moderate Flooding: 12.00m - 13.50m
  - Major Flooding: Above 13.50m

### Tributary Discharge Calculations

For each tributary, discharge values (in ML/day) are calculated from river heights using tributary-specific rating curves. These rating curves follow a power law relationship:

Q = a × H^b

Where:
- Q is the discharge in ML/day (megalitres per day)
- H is the river height in meters
- a and b are calibrated coefficients specific to each tributary

Analysis of the existing tributary data revealed the following relationships:

#### Bremer River at Walloon
- Rating curve: Q = 153.67 × H^1.80 (R² = 0.51)
- Discharge range: 0.0 - 95,521.38 ML/day
- This relationship captures how the Bremer River's relatively narrow channel produces rapid increases in discharge as river height increases

#### Savages Crossing
- Rating curve: Q = 1000.00 × H^1.42 (R² = 0.50)
- Discharge range: 15.09 - 726,878.39 ML/day
- The higher coefficient reflects the Brisbane River's larger channel at this location, capable of carrying significantly more water at the same height compared to the tributaries

#### Lockyer Creek at Rifle Range Road
- Rating curve: Q = 151.02 × H^1.76 (R² = 0.70)
- Discharge range: 0.0 - 119,923.81 ML/day
- Lockyer Creek shows the strongest height-discharge relationship of the three locations, with the highest R² value

These rating curves ensure that the discharge values are hydrologically consistent with river heights, maintaining the physical relationship between water level and volume. This is particularly important for flood modeling, as discharge (rather than height) is the true measure of water volume moving through the river system.

For periods where both height and discharge measurements are missing, the algorithm first estimates the river height using the approach described above, then calculates the corresponding discharge using these rating curves.

### Tributary Data Imputation

For periods where tributary data is missing, we use a hydrologically-informed approach to estimate river heights based on Brisbane River levels and rainfall data. This approach ensures that:

1. Tributary levels are consistent with Brisbane River behavior
2. Tributary peaks precede Brisbane River peaks by realistic intervals
3. Tributary levels respect their documented flood thresholds
4. The relationship between rainfall and river response is preserved

#### Imputation Algorithm

The algorithm for filling missing tributary data follows these steps:

1. **Normal Flow Conditions** (Brisbane < 1.3m, no significant rainfall):
   - Bremer River: Use median value of 1.02m
   - Savages Crossing: Use median value of 1.25m
   - Lockyer Creek: Use median value of 0.66m

2. **Elevated Flow Conditions** (Brisbane 1.3m-1.7m or rainfall3Day > 30mm):
   - Bremer River: 1.5m-2.5m (90th-95th percentile range)
   - Savages Crossing: 1.7m-2.4m (90th-95th percentile range)
   - Lockyer Creek: 1.1m-2.0m (90th-95th percentile range)

3. **Minor Flood Conditions** (Brisbane 1.7m-2.6m):
   - Bremer River: 5.0m-6.5m (minor flood range)
   - Savages Crossing: 9.0m-16.0m (minor flood range)
   - Lockyer Creek: 10.5m-12.0m (minor flood range)

4. **Moderate Flood Conditions** (Brisbane 2.6m-3.5m):
   - Bremer River: 6.5m-8.5m (moderate flood range)
   - Savages Crossing: 16.0m-21.0m (moderate flood range)
   - Lockyer Creek: 12.0m-13.5m (moderate flood range)

5. **Major Flood Conditions** (Brisbane > 3.5m):
   - Bremer River: 8.5m+ (scale with Brisbane level)
   - Savages Crossing: 21.0m+ (scale with Brisbane level)
   - Lockyer Creek: 13.5m+ (scale with Brisbane level)

The algorithm also accounts for hydrological lag times, ensuring that tributary peaks occur before Brisbane River peaks:
- Bremer River: 1 day before Brisbane peak
- Savages Crossing: 2 days before Brisbane peak
- Lockyer Creek: 1 day before Brisbane peak

This approach provides realistic tributary data for periods where measurements are unavailable, enabling the model to learn from the full historical record while maintaining hydrological validity.
