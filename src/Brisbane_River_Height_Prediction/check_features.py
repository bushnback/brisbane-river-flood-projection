#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Check the current features in the Brisbane River flood prediction model
after removing redundant features.
"""

import os
import joblib
import numpy as np
import pandas as pd

# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
ml_dir = os.path.join(base_dir, "ml_scripts")
processed_data_dir = os.path.join(ml_dir, "processed_data")

# Run preprocessing if needed
if not os.path.exists(os.path.join(processed_data_dir, "feature_names.pkl")):
    print("Running preprocessing to generate feature names...")
    import subprocess
    subprocess.run(["python", os.path.join(ml_dir, "preprocess_data.py")])

# Load feature names
feature_names = joblib.load(os.path.join(processed_data_dir, "feature_names.pkl"))

# Print feature count and names
print(f"\nTotal features: {len(feature_names)}")
print("\nFeature list:")
for i, feature in enumerate(feature_names):
    print(f"{i+1}. {feature}")

# Group features by category
feature_categories = {
    "Rainfall": [f for f in feature_names if "Rainfall" in f and "lag" not in f],
    "Rainfall Lags": [f for f in feature_names if "Rainfall" in f and "lag" in f],
    "Tributary Levels": [f for f in feature_names if any(x in f for x in ["Bremer_Level", "Savages_Level", "Lockyer_Level"]) and "lag" not in f and "Normalized" not in f],
    "Tributary Level Lags": [f for f in feature_names if any(x in f for x in ["Bremer_Level", "Savages_Level", "Lockyer_Level"]) and "lag" in f and "Normalized" not in f],
    "Normalized Levels": [f for f in feature_names if "Normalized" in f and "lag" not in f],
    "Normalized Level Lags": [f for f in feature_names if "Normalized" in f and "lag" in f],
    "Discharge": [f for f in feature_names if "Discharge" in f],
    "Dam Features": [f for f in feature_names if "Wivenhoe" in f and "Rainfall" not in f],
    "API Features": [f for f in feature_names if "API" in f],
    "Other": [f for f in feature_names if not any(f in category for category in [
        [f for f in feature_names if "Rainfall" in f],
        [f for f in feature_names if any(x in f for x in ["Bremer_Level", "Savages_Level", "Lockyer_Level"])],
        [f for f in feature_names if "Normalized" in f],
        [f for f in feature_names if "Discharge" in f],
        [f for f in feature_names if "Wivenhoe" in f and "Rainfall" not in f],
        [f for f in feature_names if "API" in f]
    ])]
}

# Print feature categories
print("\nFeatures by category:")
for category, features in feature_categories.items():
    print(f"\n{category} ({len(features)}):")
    for feature in features:
        print(f"  - {feature}")
