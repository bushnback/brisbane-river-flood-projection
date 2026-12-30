#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fill Missing Tributary Data

This script fills in missing tributary data using a hydrologically-informed approach
based on Brisbane River levels and rainfall data.
"""

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

def fill_tributary_data(df, create_plots=False, output_dir="analysis_output"):
    """
    Fill missing tributary data using Brisbane River levels and rainfall data.
    
    Args:
        df: DataFrame with tributary data (can contain missing values)
        create_plots: Whether to create visualization plots
        output_dir: Directory to save the plots (if create_plots is True)
        
    Returns:
        DataFrame with filled tributary data
    """
    print("\nFilling missing tributary data:")
    
    # Create a copy to avoid modifying the original
    df_filled = df.copy()
    
    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df_filled['Date']):
        df_filled['Date'] = pd.to_datetime(df_filled['Date'])
    
    # Sort by date to ensure chronological order
    df_filled = df_filled.sort_values('Date')
    
    # Define tributary columns
    tributaries = {
        'Bremer': {
            'level_col': 'Bremer_Level',
            'discharge_col': 'Bremer_Discharge',
            'lag_days': 1,  # Days before Brisbane peak
            'normal_level': 1.02,  # Median level
            'elevated_min': 1.5,  # 90th percentile
            'elevated_max': 2.5,  # 95th percentile
            'minor_min': 5.0,  # Minor flood threshold
            'minor_max': 6.5,  # Moderate flood threshold
            'moderate_min': 6.5,  # Moderate flood threshold
            'moderate_max': 8.5,  # Major flood threshold
            'major_threshold': 8.5,  # Major flood threshold
            'discharge_a': 153.67,  # Coefficient for discharge calculation (Q = a * H^b)
            'discharge_b': 1.80    # Exponent for discharge calculation
        },
        'Savages': {
            'level_col': 'Savages_Level',
            'discharge_col': 'Savages_Discharge',
            'lag_days': 2,  # Days before Brisbane peak
            'normal_level': 1.25,  # Median level
            'elevated_min': 1.7,  # 90th percentile
            'elevated_max': 2.4,  # 95th percentile
            'minor_min': 9.0,  # Minor flood threshold
            'minor_max': 16.0,  # Moderate flood threshold
            'moderate_min': 16.0,  # Moderate flood threshold
            'moderate_max': 21.0,  # Major flood threshold
            'major_threshold': 21.0,  # Major flood threshold
            'discharge_a': 1000.0,  # Coefficient for discharge calculation (Q = a * H^b)
            'discharge_b': 1.42    # Exponent for discharge calculation
        },
        'Lockyer': {
            'level_col': 'Lockyer_Level',
            'discharge_col': 'Lockyer_Discharge',
            'lag_days': 1,  # Days before Brisbane peak
            'normal_level': 0.66,  # Median level
            'elevated_min': 1.1,  # 90th percentile
            'elevated_max': 2.0,  # 95th percentile
            'minor_min': 10.5,  # Minor flood threshold
            'minor_max': 12.0,  # Moderate flood threshold
            'moderate_min': 12.0,  # Moderate flood threshold
            'moderate_max': 13.5,  # Major flood threshold
            'major_threshold': 13.5,  # Major flood threshold
            'discharge_a': 151.02,  # Coefficient for discharge calculation (Q = a * H^b)
            'discharge_b': 1.76    # Exponent for discharge calculation
        }
    }
    
    # Count missing values before filling
    missing_before = {}
    for tributary, params in tributaries.items():
        level_col = params['level_col']
        if level_col in df_filled.columns:
            missing_before[tributary] = df_filled[level_col].isna().sum()
            print(f"  - Missing {tributary} levels before filling: {missing_before[tributary]} ({missing_before[tributary]/len(df_filled)*100:.2f}%)")
    
    # Define thresholds for Brisbane River
    brisbane_thresholds = {
        'normal_max': 1.3,  # Upper limit for normal conditions
        'elevated_max': 1.7,  # Upper limit for elevated conditions (BOM minor flood)
        'minor_max': 2.6,  # Upper limit for minor flooding (BOM moderate flood)
        'moderate_max': 3.5  # Upper limit for moderate flooding (BOM major flood)
    }
    
    # Define rainfall threshold for elevated conditions
    rainfall_threshold = 30  # mm for 3-day rainfall
    
    # Process each tributary
    for tributary, params in tributaries.items():
        level_col = params['level_col']
        discharge_col = params['discharge_col']
        
        # Skip if column doesn't exist
        if level_col not in df_filled.columns:
            continue
            
        print(f"  - Filling missing {tributary} data...")
        
        lag_days = params['lag_days']
        
        # Find missing values
        missing_mask = df_filled[level_col].isna()
        missing_indices = df_filled.index[missing_mask]
        
        if len(missing_indices) == 0:
            print(f"    No missing {tributary} data to fill")
            continue
        
        # Process each missing value
        filled_count = 0
        for idx in missing_indices:
            # Get date for this index
            current_date = df_filled.loc[idx, 'Date']
            
            # Look ahead to see if Brisbane River rises in the next few days
            # This accounts for the lag between tributary and Brisbane River
            future_days = min(5, len(df_filled) - idx - 1)  # Look ahead up to 5 days, but not beyond the end of the dataframe
            future_indices = range(idx + 1, idx + future_days + 1)
            
            if len(future_indices) == 0:
                # We're at the end of the dataframe, use normal conditions
                df_filled.loc[idx, level_col] = params['normal_level']
                filled_count += 1
                continue
            
            # Get Brisbane River levels for the future days
            future_brisbane_levels = df_filled.loc[future_indices, 'WaterLevel'].values
            
            # Find the maximum Brisbane River level in the future days
            if len(future_brisbane_levels) > 0:
                max_brisbane = np.max(future_brisbane_levels)
                max_brisbane_idx = future_indices[np.argmax(future_brisbane_levels)]
                days_to_peak = max_brisbane_idx - idx
            else:
                max_brisbane = df_filled.loc[idx, 'WaterLevel']
                days_to_peak = 0
            
            # Check if we have significant rainfall
            rainfall3day = df_filled.loc[idx, 'Rainfall3Day'] if 'Rainfall3Day' in df_filled.columns else 0
            
            # Determine the condition based on Brisbane River level and rainfall
            if max_brisbane < brisbane_thresholds['normal_max'] and rainfall3day < rainfall_threshold:
                # Normal conditions
                tributary_level = params['normal_level']
            elif max_brisbane < brisbane_thresholds['elevated_max'] or rainfall3day >= rainfall_threshold:
                # Elevated conditions
                # Scale within the elevated range based on how close max_brisbane is to the threshold
                scale_factor = min(1.0, (max_brisbane - 1.0) / (brisbane_thresholds['elevated_max'] - 1.0))
                tributary_level = params['elevated_min'] + scale_factor * (params['elevated_max'] - params['elevated_min'])
                
                # If significant rainfall, ensure at least the minimum elevated level
                if rainfall3day >= rainfall_threshold:
                    rainfall_scale = min(1.0, rainfall3day / 100)  # Scale by rainfall up to 100mm
                    rainfall_level = params['elevated_min'] + rainfall_scale * (params['elevated_max'] - params['elevated_min'])
                    tributary_level = max(tributary_level, rainfall_level)
            elif max_brisbane < brisbane_thresholds['minor_max']:
                # Minor flood conditions
                scale_factor = (max_brisbane - brisbane_thresholds['elevated_max']) / (brisbane_thresholds['minor_max'] - brisbane_thresholds['elevated_max'])
                tributary_level = params['minor_min'] + scale_factor * (params['minor_max'] - params['minor_min'])
            elif max_brisbane < brisbane_thresholds['moderate_max']:
                # Moderate flood conditions
                scale_factor = (max_brisbane - brisbane_thresholds['minor_max']) / (brisbane_thresholds['moderate_max'] - brisbane_thresholds['minor_max'])
                tributary_level = params['moderate_min'] + scale_factor * (params['moderate_max'] - params['moderate_min'])
            else:
                # Major flood conditions
                # Scale based on how much Brisbane exceeds the major threshold
                excess = max_brisbane - brisbane_thresholds['moderate_max']
                tributary_level = params['major_threshold'] + excess * 1.5  # Scale factor for major floods
            
            # Apply lag time adjustment - if we're too close to the Brisbane peak, increase the level
            if days_to_peak < lag_days and max_brisbane > brisbane_thresholds['elevated_max']:
                # We're getting close to the Brisbane peak, tributary should be higher
                tributary_level *= (1.0 + 0.2 * (lag_days - days_to_peak))
            
            # Set the tributary level
            df_filled.loc[idx, level_col] = round(tributary_level, 2)
            
            # If we also have a discharge column, estimate it based on a tributary-specific rating curve
            if discharge_col in df_filled.columns:
                # Use tributary-specific power law relationship: Q = a * H^b
                a = params.get('discharge_a', 150.0)  # Default if not specified
                b = params.get('discharge_b', 1.8)    # Default if not specified
                
                # Ensure level is positive for the power calculation
                level_for_calc = max(0.1, tributary_level)
                
                # Calculate discharge in ML/day
                discharge = a * (level_for_calc ** b)
                
                # Round to 1 decimal place for ML/day values
                df_filled.loc[idx, discharge_col] = round(discharge, 1)
            
            filled_count += 1
            
            # Progress update every 1000 records
            if filled_count % 1000 == 0:
                print(f"    Filled {filled_count}/{len(missing_indices)} missing {tributary} values...")
        
        print(f"    Filled {filled_count} missing {tributary} values")
    
    # Count missing values after filling
    missing_after = {}
    for tributary, params in tributaries.items():
        level_col = params['level_col']
        if level_col in df_filled.columns:
            missing_after[tributary] = df_filled[level_col].isna().sum()
            print(f"  - Missing {tributary} levels after filling: {missing_after[tributary]} ({missing_after[tributary]/len(df_filled)*100:.2f}%)")
            print(f"  - Filled {missing_before[tributary] - missing_after[tributary]} {tributary} values")
    
    # Create plots if requested
    if create_plots:
        plot_filled_data(df_filled, output_dir)
    
    return df_filled

def plot_filled_data(df, output_dir="analysis_output"):
    """
    Create plots to visualize the filled tributary data.
    
    Args:
        df: DataFrame with filled tributary data
        output_dir: Directory to save the plots
    """
    print("\nCreating visualization plots...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert Date to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'])
    
    # Plot Brisbane River and tributaries for a sample period
    # Choose a period with a significant flood event
    flood_events = df[df['WaterLevel'] > 3.0]
    if len(flood_events) > 0:
        # Find a major flood event
        major_flood = flood_events.loc[flood_events['WaterLevel'].idxmax()]
        flood_date = major_flood['Date']
        
        # Create a window around the flood event
        start_date = flood_date - pd.Timedelta(days=30)
        end_date = flood_date + pd.Timedelta(days=30)
        
        # Filter data for this period
        flood_period = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
        
        # Plot Brisbane River and tributaries
        plt.figure(figsize=(12, 8))
        
        # Plot Brisbane River
        plt.plot(flood_period['Date'], flood_period['WaterLevel'], 'b-', label='Brisbane River')
        
        # Plot tributaries
        if 'Bremer_Level' in flood_period.columns:
            plt.plot(flood_period['Date'], flood_period['Bremer_Level'], 'r-', label='Bremer River')
        
        if 'Savages_Level' in flood_period.columns:
            plt.plot(flood_period['Date'], flood_period['Savages_Level'], 'g-', label='Savages Crossing')
        
        if 'Lockyer_Level' in flood_period.columns:
            plt.plot(flood_period['Date'], flood_period['Lockyer_Level'], 'm-', label='Lockyer Creek')
        
        # Add flood thresholds
        plt.axhline(y=1.7, color='y', linestyle='--', label='Brisbane Minor Flood (1.7m)')
        plt.axhline(y=2.6, color='orange', linestyle='--', label='Brisbane Moderate Flood (2.6m)')
        plt.axhline(y=3.5, color='r', linestyle='--', label='Brisbane Major Flood (3.5m)')
        
        plt.title(f'River Levels During {flood_date.strftime("%B %Y")} Flood Event')
        plt.xlabel('Date')
        plt.ylabel('River Level (m)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(os.path.join(output_dir, 'flood_event_river_levels.png'))
        plt.close()
        
        # Plot rainfall for the same period
        if 'Rainfall' in flood_period.columns and 'Rainfall3Day' in flood_period.columns:
            plt.figure(figsize=(12, 6))
            
            plt.bar(flood_period['Date'], flood_period['Rainfall'], color='b', alpha=0.5, label='Daily Rainfall')
            plt.plot(flood_period['Date'], flood_period['Rainfall3Day'], 'r-', label='3-Day Cumulative Rainfall')
            
            plt.title(f'Rainfall During {flood_date.strftime("%B %Y")} Flood Event')
            plt.xlabel('Date')
            plt.ylabel('Rainfall (mm)')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            
            # Save the plot
            plt.savefig(os.path.join(output_dir, 'flood_event_rainfall.png'))
            plt.close()
    
    # Create a time series plot for each tributary showing original and filled data
    tributaries = [
        ('Bremer_Level', 'Bremer River at Walloon'),
        ('Savages_Level', 'Savages Crossing'),
        ('Lockyer_Level', 'Lockyer Creek at Rifle Range Road')
    ]
    
    for col, name in tributaries:
        if col not in df.columns:
            continue
            
        # Create a new column to identify filled vs. original data
        # We don't have the original dataframe, so we'll use a heuristic
        # Assuming data before certain dates is filled
        if col == 'Bremer_Level':
            start_date = pd.Timestamp('1961-10-02')
        elif col == 'Savages_Level':
            start_date = pd.Timestamp('1958-11-29')
        elif col == 'Lockyer_Level':
            start_date = pd.Timestamp('1988-02-02')
        else:
            continue
            
        # Create a sample plot for a recent period (last 5 years)
        end_date = df['Date'].max()
        start_sample = end_date - pd.Timedelta(days=365*5)
        
        # Filter data for this period
        recent_data = df[(df['Date'] >= start_sample) & (df['Date'] <= end_date)]
        
        plt.figure(figsize=(12, 6))
        
        # Plot the data
        original_mask = recent_data['Date'] >= start_date
        filled_mask = recent_data['Date'] < start_date
        
        # Plot original data
        plt.plot(recent_data.loc[original_mask, 'Date'], 
                 recent_data.loc[original_mask, col], 
                 'b.', markersize=2, label='Original Data')
        
        # Plot filled data
        plt.plot(recent_data.loc[filled_mask, 'Date'], 
                 recent_data.loc[filled_mask, col], 
                 'r.', markersize=2, label='Filled Data')
        
        plt.title(f'{name} - Original vs. Filled Data (Last 5 Years)')
        plt.xlabel('Date')
        plt.ylabel('River Level (m)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(os.path.join(output_dir, f'{col}_filled_vs_original.png'))
        plt.close()

def process_file(input_file, output_file=None, create_plots=True):
    """
    Process a file to fill missing tributary data.
    
    Args:
        input_file: Path to the input CSV file
        output_file: Path to save the output CSV file (if None, will use input_file with '_filled' suffix)
        create_plots: Whether to create visualization plots
        
    Returns:
        DataFrame with filled tributary data
    """
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file, parse_dates=['Date'])
    
    print(f"Loaded {len(df)} records spanning from {df['Date'].min()} to {df['Date'].max()}")
    
    # Fill the tributary data
    df_filled = fill_tributary_data(df, create_plots)
    
    # Save the filled data
    if output_file is None:
        base, ext = os.path.splitext(input_file)
        output_file = f"{base}_filled{ext}"
    
    df_filled.to_csv(output_file, index=False)
    print(f"\nFilled data saved to {output_file}")
    
    return df_filled

def main():
    """Main function to run the tributary data filling"""
    print("=== Tributary Data Filling ===")
    start_time = time.time()
    
    # Fill the tributary data
    input_file = os.path.join("output", "synthetic_brisbane_port_gauge.csv")
    output_file = os.path.join("output", "synthetic_brisbane_port_gauge_filled.csv")
    
    df_filled = process_file(input_file, output_file)
    
    # Also create a reversed version for machine learning
    reversed_output_file = os.path.join("output", "synthetic_brisbane_port_gauge_filled_reversed.csv")
    df_reversed = df_filled.sort_values('Date', ascending=False)
    df_reversed.to_csv(reversed_output_file, index=False)
    print(f"Reversed data (newest first) saved to {reversed_output_file}")
    
    print(f"\nTotal runtime: {time.time() - start_time:.2f} seconds")
    print("Tributary data filling complete!")

if __name__ == "__main__":
    main()
