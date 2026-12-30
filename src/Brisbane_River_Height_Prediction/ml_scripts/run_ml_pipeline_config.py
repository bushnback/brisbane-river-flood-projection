# ============== CONFIGURATION OPTIONS ==============
# Set to True to run data generation before ML pipeline
GENERATE_DATA = False

# Set to True to apply sample weights that emphasize flood events
WEIGHT_FLOOD_EVENTS = True
# Weighting factor for flood events (higher = more emphasis)
FLOOD_WEIGHT_FACTOR = 1
# Threshold for defining a flood event (in meters)
FLOOD_THRESHOLD = 1.7

# Set to True to use polynomial features for tide_height
USE_TIDE_POLYNOMIALS = False

# Set to True to use cross-validation (multiple train-test splits)
USE_CROSS_VALIDATION = False

# Date range filter for the dataset
DATE_RANGE = 'full'
# Custom start date (only used if DATE_RANGE = 'custom')
CUSTOM_START_DATE = '1980-01-01'
# Custom end date (only used if DATE_RANGE = 'custom')
CUSTOM_END_DATE = '2023-12-31'

# Set to True to use feature selection
USE_FEATURE_SELECTION = False
# Base features to always include in the model
BASE_FEATURES = ['tide_height', 'Savages_Level', 'Bremer_Level', 'Lockyer_Level', 'Wivenhoe_Level', 'Rainfall3Day', 'API', 'Savages_Level_lag_2', 'Bremer_Level_lag_3']
# Minimum improvement in test R² required to keep a feature
MIN_R2_IMPROVEMENT = 0.01

# Set to True to run TPOT AutoML
RUN_TPOT = False

# Set to True to save models for inference
SAVE_MODELS_FOR_INFERENCE = False

# Data file option ('standard' or 'filled')
DATA_FILE_OPTION = 'filled'