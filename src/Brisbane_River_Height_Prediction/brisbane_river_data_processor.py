# brisbane_river_data_processor.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import time

from brisbane_river_core import (
    FLOOD_LEVELS, HISTORICAL_FLOODS, BASE_LEVEL_PARAMS,
    calculate_cumulative_rainfall, categorize_flood_levels
)

# Add function to load and process Wivenhoe Dam data
def load_wivenhoe_data():
    """Load Wivenhoe Dam data and prepare for integration"""
    try:
        # Load the Wivenhoe.csv file
        wivenhoe_df = pd.read_csv('data/Wivenhoe.csv')
        
        # Ensure date is in datetime format - try multiple formats
        try:
            wivenhoe_df['Date'] = pd.to_datetime(wivenhoe_df['Date'], dayfirst=True)
        except:
            # If the first attempt fails, try with different format options
            wivenhoe_df['Date'] = pd.to_datetime(wivenhoe_df['Date'], format='mixed', dayfirst=True)
        
        # Get column names and check what's available
        columns = wivenhoe_df.columns.tolist()
        print(f"Columns in Wivenhoe.csv: {columns}")
        
        # Find the percentage column - various possible names
        pct_column = None
        for possible_name in ['Last Observation (%)', 'Level_PCT', 'Capacity_PCT', 'WivenhoeDamLevel_PCT']:
            if possible_name in columns:
                pct_column = possible_name
                break
        
        if pct_column:
            # Select only Date and percentage column
            wivenhoe_df = wivenhoe_df[['Date', pct_column]]
            # Rename for clarity and consistency
            wivenhoe_df = wivenhoe_df.rename(columns={pct_column: 'WivenhoeDamLevel_PCT'})
        else:
            print("WARNING: Could not find percentage column in Wivenhoe data")
            # If no percentage column found but there's a ML column, convert to percentage
            if 'Last Observation (ML)' in columns:
                wivenhoe_df = wivenhoe_df[['Date', 'Last Observation (ML)']]
                # Assuming max capacity is around 1,165,000 ML (Wivenhoe's capacity)
                max_capacity_ml = 1165000  
                wivenhoe_df['WivenhoeDamLevel_PCT'] = (wivenhoe_df['Last Observation (ML)'] / max_capacity_ml) * 100
                wivenhoe_df = wivenhoe_df[['Date', 'WivenhoeDamLevel_PCT']]
        
        print(f"Loaded Wivenhoe Dam data with {len(wivenhoe_df)} records")
        return wivenhoe_df
    
    except Exception as e:
        print(f"Error loading Wivenhoe Dam data: {e}")
        return pd.DataFrame()  # Return empty dataframe on error

# Function to load tributary river data
def load_tributary_data():
    """Load data from tributary rivers and prepare for integration"""
    tributary_data = {}
    
    # List of tributary files to load
    tributary_files = [
        'data/143107A Bremer River at Walloon 1961.csv',
        'data/143210B - Lockyer Creek at Rifle Range Road form 1988.csv',  # Corrected filename with dash
        'data/Savages Crossing River Monitorting 1958.csv'
    ]
    
    print("\nAttempting to load tributary files...")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Files to load: {tributary_files}")
    
    for file_name in tributary_files:
        try:
            # Check if file exists
            if not os.path.exists(file_name):
                print(f"ERROR: File not found: {file_name}")
                continue
                
            print(f"\nProcessing file: {file_name}")
            
            # Extract a simple name for the tributary from the file name
            if 'Bremer' in file_name:
                trib_name = 'Bremer'
            elif 'Lockyer' in file_name:
                trib_name = 'Lockyer'
            elif 'Savages' in file_name:
                trib_name = 'Savages'
            else:
                trib_name = file_name.split('.')[0]
            
            # Load the CSV file
            df = pd.read_csv(file_name)
            
            # Print the first few rows and column names for debugging
            print(f"File loaded successfully. Column names: {df.columns.tolist()}")
            print(f"First 2 rows:\n{df.head(2)}")
            
            # For each tributary, we expect both water level and discharge columns
            level_col = None
            discharge_col = None
            
            # Check for various possible column names
            for col in df.columns:
                if col == 'Level (Metres)':  # Use exact column name from test output
                    level_col = col
                elif col == 'Discharge (ML/day)':  # Use exact column name from test output
                    discharge_col = col
            
            if level_col is None:
                print(f"WARNING: Could not find water level column in {file_name}")
                continue
                
            # Verify the expected columns exist
            if 'Date' in df.columns and level_col is not None:
                # Convert date to datetime - try multiple approaches
                try:
                    # First attempt - assume dd/mm/yyyy format based on sample data
                    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
                    print("Date conversion successful using dayfirst=True")
                except Exception as e1:
                    try:
                        # Second attempt - try flexible parser
                        df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
                        print("Date conversion successful using format='mixed'")
                    except Exception as e2:
                        print(f"ERROR: Failed to parse dates in {file_name}")
                        print(f"Error details: {e1} and then {e2}")
                        print(f"Sample dates: {df['Date'].head().tolist()}")
                        continue
                
                # Create clean dataframes with just date and measurements
                clean_df = pd.DataFrame({'Date': df['Date']})
                
                # Add level data
                level_column_name = f"{trib_name}_Level"
                clean_df[level_column_name] = df[level_col]
                print(f"Added {level_column_name} column")
                
                # Add discharge data if available
                if discharge_col is not None:
                    discharge_column_name = f"{trib_name}_Discharge"
                    clean_df[discharge_column_name] = df[discharge_col]
                    print(f"Added {discharge_column_name} column")
                
                # Store in dictionary
                tributary_data[trib_name] = clean_df
                print(f"Successfully processed {trib_name} data with {len(clean_df)} records")
                print(f"Columns in clean dataframe: {clean_df.columns.tolist()}")
                print(f"Sample data:\n{clean_df.head(3)}")
            else:
                print(f"WARNING: Expected columns not found in {file_name}")
                print(f"Found columns: {df.columns.tolist()}")
        
        except Exception as e:
            print(f"ERROR: Failed to load tributary data from {file_name}")
            print(f"Error details: {e}")
    
    if not tributary_data:
        print("WARNING: No tributary data was successfully loaded!")
    else:
        print(f"Successfully loaded data for {len(tributary_data)} tributaries: {list(tributary_data.keys())}")
    
    return tributary_data

# Function to synthesize missing dam levels based on rainfall
def synthesize_dam_levels(df, wivenhoe_completion_date):
    """
    Synthesize missing dam levels based on rainfall patterns and fill time
    """
    print("Synthesizing missing dam levels...")
    
    # Make sure Wivenhoe columns exist
    if 'WivenhoeDamExists' not in df.columns:
        df['WivenhoeDamExists'] = (df['Date'] >= wivenhoe_completion_date).astype(int)
        print("WARNING: WivenhoeDamExists column was missing and has been added.")
    
    if 'WivenhoeDamLevel_PCT' not in df.columns:
        df['WivenhoeDamLevel_PCT'] = np.nan
        print("WARNING: WivenhoeDamLevel_PCT column was missing and has been added.")
    
    # Debug: print column types
    print(f"Column data types: {df.dtypes}")
    
    # Create a mask for dates between dam completion and first available measurement
    first_measurement_date = None
    if not df['WivenhoeDamLevel_PCT'].isna().all():
        first_measurement_date = df.loc[~df['WivenhoeDamLevel_PCT'].isna(), 'Date'].min()
        print(f"Found existing measurements starting at {first_measurement_date}")
    else:
        print("No existing dam measurements found in the data")
    
    # If we have no measurements, use a reasonable default based on rainfall patterns
    if first_measurement_date is None:
        print("Using rainfall pattern to estimate dam levels")
        
        # Initial fill period - gradual increase over first 2 years
        initial_fill_end = wivenhoe_completion_date + timedelta(days=730)  # ~2 years to fill
        mask_initial_fill = (df['Date'] >= wivenhoe_completion_date) & (df['Date'] <= initial_fill_end)
        
        print(f"Initial fill period dates: {mask_initial_fill.sum()}")
        
        # Calculate days since completion for initial fill period
        if mask_initial_fill.any():
            df.loc[mask_initial_fill, 'days_since_completion'] = (
                df.loc[mask_initial_fill, 'Date'] - wivenhoe_completion_date
            ).dt.days
            
            # Simple linear fill to ~70% over first 2 years
            max_days = (initial_fill_end - wivenhoe_completion_date).days
            df.loc[mask_initial_fill, 'WivenhoeDamLevel_PCT'] = df.loc[mask_initial_fill, 'days_since_completion'] / max_days * 70
            
            print(f"Filled initial period: {df['WivenhoeDamLevel_PCT'].notna().sum()} values")
        
        # After initial fill, base on rainfall with realistic bounds
        mask_after_fill = df['Date'] > initial_fill_end
        
        print(f"After fill period dates: {mask_after_fill.sum()}")
        
        # Start with a reasonable level
        initial_level = 70.0
        
        # Simple model: Previous level + rainfall effect - evaporation/release
        # Process one row at a time to avoid length mismatch
        if mask_after_fill.any():
            current_level = initial_level
            count = 0
            
            # Sort dates to ensure proper sequence
            for date in sorted(df.loc[mask_after_fill, 'Date']):
                idx = df[df['Date'] == date].index[0]
                
                # Get rainfall for this day
                rainfall = df.loc[idx, 'Rainfall']
                
                # Simple model: Each 10mm of rain adds ~0.5% to dam level
                # Subtract ~0.1% per day for evaporation/controlled releases
                rainfall_effect = min(rainfall * 0.05, 2.0)  # Cap single-day effect
                evaporation = 0.1
                
                # Calculate new level
                current_level = current_level + rainfall_effect - evaporation
                
                # Apply realistic bounds (10% to 100%)
                current_level = max(10, min(100, current_level))
                
                # Assign to dataframe
                df.loc[idx, 'WivenhoeDamLevel_PCT'] = current_level
                count += 1
            
            print(f"Filled after initial period: {count} values")
        
        # Clean up temporary column
        if 'days_since_completion' in df.columns:
            df = df.drop(columns=['days_since_completion'])
    
    else:
        print(f"First Wivenhoe measurement found at {first_measurement_date}")
        mask_synthesis = (df['Date'] >= wivenhoe_completion_date) & (df['Date'] < first_measurement_date)
        
        # Apply simple linear fill-up to first measurement
        if mask_synthesis.any():
            first_level = df.loc[df['Date'] == first_measurement_date, 'WivenhoeDamLevel_PCT'].iloc[0]
            total_days = (first_measurement_date - wivenhoe_completion_date).days
            
            count = 0
            for idx in df.loc[mask_synthesis].index:
                days_since = (df.loc[idx, 'Date'] - wivenhoe_completion_date).days
                fill_factor = min(days_since / total_days, 1.0)
                df.loc[idx, 'WivenhoeDamLevel_PCT'] = first_level * fill_factor
                count += 1
            
            print(f"Linear interpolation to first measurement: filled {count} values")
    
    # Set pre-dam values to NaN
    mask_pre_dam = df['Date'] < wivenhoe_completion_date
    if mask_pre_dam.any():
        df.loc[mask_pre_dam, 'WivenhoeDamLevel_PCT'] = np.nan
        print(f"Set {mask_pre_dam.sum()} pre-dam dates to NaN")
    
    # Final count of non-null values
    non_null_count = df['WivenhoeDamLevel_PCT'].count()
    print(f"Final dam level count: {non_null_count} non-null values")
    
    return df

def integrate_tributary_data(df, tributary_data):
    """Integrate tributary river data into main dataframe"""
    if not tributary_data:
        print("No tributary data to integrate")
        return df
        
    # Integrate each tributary dataset
    for trib_name, trib_df in tributary_data.items():
        print(f"Integrating {trib_name} data...")
        
        # Show the dataframe shapes before merge
        print(f"  Main dataframe: {df.shape}, Tributary dataframe: {trib_df.shape}")
        
        # Merge with main dataframe
        df = pd.merge(df, trib_df, on='Date', how='left')
        
        # Show shape after merge to verify columns were added
        print(f"  After merge: {df.shape}")
        
        # Check for level column
        level_column = f"{trib_name}_Level"
        if level_column in df.columns:
            non_null_count = df[level_column].count()
            print(f"  - Added {non_null_count} records for {level_column}")
            if non_null_count > 0:
                print(f"  - Sample values: {df.loc[df[level_column].notna(), level_column].head(3).tolist()}")
        else:
            print(f"  - WARNING: Column {level_column} not found after merge!")
        
        # Check for discharge column
        discharge_column = f"{trib_name}_Discharge"
        if discharge_column in df.columns:
            non_null_count = df[discharge_column].count()
            print(f"  - Added {non_null_count} records for {discharge_column}")
        else:
            print(f"  - NOTE: No discharge column found for {trib_name}")
    
    return df

def integrate_wivenhoe_data(df, wivenhoe_df, wivenhoe_completion_date):
    """Integrate Wivenhoe dam data into main dataframe"""
    print("Integrating Wivenhoe dam data...")
    
    if not wivenhoe_df.empty:
        print(f"Found {len(wivenhoe_df)} Wivenhoe dam records")
        print(f"Sample of loaded data: {wivenhoe_df.head().to_dict('records')}")
        
        # IMPORTANT: First make sure we don't already have dam columns to avoid duplication
        columns_to_drop = []
        for col in df.columns:
            if 'WivenhoeDam' in col and col != 'WivenhoeDamExists':
                columns_to_drop.append(col)
        
        if columns_to_drop:
            print(f"Dropping existing dam columns to avoid duplication: {columns_to_drop}")
            df = df.drop(columns=columns_to_drop)
        
        # Merge with main dataframe if we have Wivenhoe data
        # Use suffixes to ensure columns don't get renamed mysteriously
        df = pd.merge(df, wivenhoe_df, on='Date', how='left', suffixes=('_drop', ''))
        
        # Clean up any _drop columns if they got created
        columns_to_drop = [col for col in df.columns if col.endswith('_drop')]
        if columns_to_drop:
            df = df.drop(columns=columns_to_drop)
        
        # Check after merge
        non_null_after_merge = df['WivenhoeDamLevel_PCT'].count() if 'WivenhoeDamLevel_PCT' in df.columns else 0
        print(f"After merge: {non_null_after_merge} non-null dam level values")
    else:
        print("No Wivenhoe data loaded from file - will synthesize all values")
    
    # Synthesize missing dam levels
    df = synthesize_dam_levels(df, wivenhoe_completion_date)
    
    # Round dam level values for readability
    if 'WivenhoeDamLevel_PCT' in df.columns:
        mask = df['WivenhoeDamExists'] == 1
        if mask.any():
            df.loc[mask, 'WivenhoeDamLevel_PCT'] = df.loc[mask, 'WivenhoeDamLevel_PCT'].round(1)
            
    return df