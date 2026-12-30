# brisbane_river_generator.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import time

# Import core functionality
from brisbane_river_core import (
    FLOOD_LEVELS, HISTORICAL_FLOODS, BASE_LEVEL_PARAMS,
    load_data, create_smooth_flood_waveform, generate_rainfall_efficiently,
    apply_rainfall_runoff_model, calculate_cumulative_rainfall, categorize_flood_levels
)

# Import data processing functions
from brisbane_river_data_processor import (
    load_wivenhoe_data, load_tributary_data, 
    integrate_wivenhoe_data, integrate_tributary_data
)

# Import fill tributary data function
from fill_tributary_data import fill_tributary_data

def generate_synthetic_data():
    """Generate synthetic river height data with proper flood levels that match historical record"""
    print("\n=== Generating Synthetic River Data with Tributary and Dam Integration ===")
    start_time = time.time()
    
    # Load real data (includes both gauge and rainfall data where available)
    real_data = load_data()
    
    # Load merged rainfall data for Ipswich and Wivenhoe areas
    print("Loading merged rainfall data for Ipswich and Wivenhoe areas...")
    ipswich_rainfall = None
    wivenhoe_rainfall = None
    
    try:
        ipswich_rainfall = pd.read_csv("data/Ipswich_Area_Rainfall_Merged.csv", parse_dates=['Date'])
        print(f"Loaded Ipswich rainfall data with {len(ipswich_rainfall)} records")
    except FileNotFoundError:
        print("WARNING: Ipswich rainfall data file not found. Run merge_rainfall_data.py first.")
    
    try:
        wivenhoe_rainfall = pd.read_csv("data/Wivenhoe_Area_Rainfall_Merged.csv", parse_dates=['Date'])
        print(f"Loaded Wivenhoe rainfall data with {len(wivenhoe_rainfall)} records")
    except FileNotFoundError:
        print("WARNING: Wivenhoe rainfall data file not found. Run merge_rainfall_data.py first.")
    
    # Define full timeline
    start_date = datetime(1840, 1, 1)
    end_date = datetime.today()
    all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Create dataframe with Date as a column (not index) for easier processing
    df = pd.DataFrame({'Date': all_dates})
    df['WaterLevel'] = np.nan
    df['Rainfall'] = 0.0  # Initialize rainfall column
    df['IsFlood'] = False
    
    # Add Wivenhoe Dam columns
    wivenhoe_completion_date = datetime(1984, 10, 1)  # October 1984
    df['WivenhoeDamExists'] = df['Date'] >= wivenhoe_completion_date
    df['WivenhoeDamExists'] = df['WivenhoeDamExists'].astype(int)  # Convert boolean to 0/1
    df['WivenhoeDamLevel_PCT'] = np.nan
    
    # Generate random baseline water levels
    print("Generating baseline river levels...")
    
    # Create random values between min and max observed levels
    baseline_levels = np.random.uniform(
        BASE_LEVEL_PARAMS['min'], 
        BASE_LEVEL_PARAMS['max'], 
        len(all_dates)
    )
    
    # Apply smoothing to make transitions more realistic
    from scipy.ndimage import gaussian_filter1d
    smoothed_levels = gaussian_filter1d(baseline_levels, sigma=3)
    
    # Apply baseline levels to all dates
    df['WaterLevel'] = smoothed_levels
    
    # Generate rainfall for days without data
    df = generate_rainfall_efficiently(df, HISTORICAL_FLOODS)
    
    # Apply rainfall-runoff model
    df = apply_rainfall_runoff_model(df)
    
    # Add real data where available - trust all real data
    print("Inserting real data...")
    if not real_data.empty and 'WaterLevel' in real_data.columns:
        real_data_reset = real_data.reset_index()
        
        # Merge with main dataframe
        df = pd.merge(df, real_data_reset[['Date', 'WaterLevel', 'Rainfall']], 
                     on='Date', how='left', suffixes=('', '_real'))
        
        # Where real data exists, use it
        if 'WaterLevel_real' in df.columns:
            mask = ~df['WaterLevel_real'].isna()
            df.loc[mask, 'WaterLevel'] = df.loc[mask, 'WaterLevel_real']
            # Clean up temporary column
            columns_to_drop = ['WaterLevel_real']
        else:
            columns_to_drop = []
        
        # Use real rainfall where available
        if 'Rainfall_real' in df.columns:  # Check if column exists first
            mask_rainfall = ~df['Rainfall_real'].isna()
            if mask_rainfall.any():
                df.loc[mask_rainfall, 'Rainfall'] = df.loc[mask_rainfall, 'Rainfall_real']
            columns_to_drop.append('Rainfall_real')
        
        # Clean up temporary columns
        if columns_to_drop:
            df = df.drop(columns=columns_to_drop)
    
    # Inject historical floods based on known events - ONLY for dates outside real data range
    print("Injecting historical flood events...")
    real_min = real_data.index.min() if not real_data.empty else None
    real_max = real_data.index.max() if not real_data.empty else None
    
    for date_str, peak in HISTORICAL_FLOODS.items():
        event_date = pd.to_datetime(date_str)
        
        # Skip if date is outside our timeline
        if event_date < df['Date'].min() or event_date > df['Date'].max():
            continue
        
        # Skip if date is within real data range - we trust the real data
        if real_min is not None and real_max is not None:
            if event_date >= real_min and event_date <= real_max:
                print(f"Skipping flood on {date_str} - using real data")
                continue
        
        # Get base level before flood (3-5 days before)
        pre_flood_start = event_date - timedelta(days=5)
        pre_flood_end = event_date - timedelta(days=3)
        
        pre_mask = (df['Date'] >= pre_flood_start) & (df['Date'] <= pre_flood_end)
        if pre_mask.any():
            base_level = df.loc[pre_mask, 'WaterLevel'].mean()
        else:
            base_level = BASE_LEVEL_PARAMS['mean']  # Default base level
        
        # Generate smooth flood wave
        wave = create_smooth_flood_waveform(
            event_date, 
            peak, 
            base_level=base_level
        )
        
        # Apply flood waveform only where not already marked as floods
        for _, row in wave.iterrows():
            date = row['Date']
            mask = df['Date'] == date
            # Only overwrite if not already a flood event
            if mask.any():
                # Only update if not already marked as a flood
                df.loc[mask & (df['IsFlood'] == False), 'WaterLevel'] = row['WaterLevel']
                df.loc[mask, 'IsFlood'] = True
    
    # Apply physical constraints
    print("Applying physical constraints...")
    # Minimum level
    min_level = 0.01  # Rivers don't go below zero
    df['WaterLevel'] = df['WaterLevel'].clip(lower=min_level)
    
    # Calculate cumulative rainfall columns
    df = calculate_cumulative_rainfall(df)
    
    # Categorizing flood levels
    df = categorize_flood_levels(df)
    
    # Add Ipswich and Wivenhoe rainfall data if available
    if ipswich_rainfall is not None:
        print("Integrating Ipswich rainfall data...")
        # Convert to dictionary for faster lookups
        ipswich_data_dict = {row['Date'].strftime('%Y-%m-%d'): row['Rainfall'] 
                            for _, row in ipswich_rainfall.iterrows()}
        
        # Add Ipswich rainfall column
        df['Ipswich_Rainfall'] = df['Date'].apply(
            lambda x: ipswich_data_dict.get(x.strftime('%Y-%m-%d'), np.nan))
        
        # Calculate cumulative rainfall for Ipswich
        df['Ipswich_Rainfall3Day'] = 0.0
        df['Ipswich_Rainfall7Day'] = 0.0
        
        # Calculate cumulative rainfall (similar to calculate_cumulative_rainfall function)
        for i in range(len(df)):
            # 3-day cumulative rainfall
            rain_3day = df.loc[i, 'Ipswich_Rainfall'] if not pd.isna(df.loc[i, 'Ipswich_Rainfall']) else 0
            for j in range(1, 3):
                if i-j >= 0:
                    val = df.loc[i-j, 'Ipswich_Rainfall'] if not pd.isna(df.loc[i-j, 'Ipswich_Rainfall']) else 0
                    rain_3day += val
            df.loc[i, 'Ipswich_Rainfall3Day'] = rain_3day
            
            # 7-day cumulative rainfall
            rain_7day = df.loc[i, 'Ipswich_Rainfall'] if not pd.isna(df.loc[i, 'Ipswich_Rainfall']) else 0
            for j in range(1, 7):
                if i-j >= 0:
                    val = df.loc[i-j, 'Ipswich_Rainfall'] if not pd.isna(df.loc[i-j, 'Ipswich_Rainfall']) else 0
                    rain_7day += val
            df.loc[i, 'Ipswich_Rainfall7Day'] = rain_7day
        
        # Round values
        df['Ipswich_Rainfall'] = df['Ipswich_Rainfall'].round(1)
        df['Ipswich_Rainfall3Day'] = df['Ipswich_Rainfall3Day'].round(1)
        df['Ipswich_Rainfall7Day'] = df['Ipswich_Rainfall7Day'].round(1)
        
        print(f"Added Ipswich rainfall data with {df['Ipswich_Rainfall'].notna().sum()} non-null values")
    
    if wivenhoe_rainfall is not None:
        print("Integrating Wivenhoe rainfall data...")
        # Convert to dictionary for faster lookups
        wivenhoe_data_dict = {row['Date'].strftime('%Y-%m-%d'): row['Rainfall'] 
                             for _, row in wivenhoe_rainfall.iterrows()}
        
        # Add Wivenhoe rainfall column
        df['Wivenhoe_Rainfall'] = df['Date'].apply(
            lambda x: wivenhoe_data_dict.get(x.strftime('%Y-%m-%d'), np.nan))
        
        # Calculate cumulative rainfall for Wivenhoe
        df['Wivenhoe_Rainfall3Day'] = 0.0
        df['Wivenhoe_Rainfall7Day'] = 0.0
        
        # Calculate cumulative rainfall (similar to calculate_cumulative_rainfall function)
        for i in range(len(df)):
            # 3-day cumulative rainfall
            rain_3day = df.loc[i, 'Wivenhoe_Rainfall'] if not pd.isna(df.loc[i, 'Wivenhoe_Rainfall']) else 0
            for j in range(1, 3):
                if i-j >= 0:
                    val = df.loc[i-j, 'Wivenhoe_Rainfall'] if not pd.isna(df.loc[i-j, 'Wivenhoe_Rainfall']) else 0
                    rain_3day += val
            df.loc[i, 'Wivenhoe_Rainfall3Day'] = rain_3day
            
            # 7-day cumulative rainfall
            rain_7day = df.loc[i, 'Wivenhoe_Rainfall'] if not pd.isna(df.loc[i, 'Wivenhoe_Rainfall']) else 0
            for j in range(1, 7):
                if i-j >= 0:
                    val = df.loc[i-j, 'Wivenhoe_Rainfall'] if not pd.isna(df.loc[i-j, 'Wivenhoe_Rainfall']) else 0
                    rain_7day += val
            df.loc[i, 'Wivenhoe_Rainfall7Day'] = rain_7day
        
        # Round values
        df['Wivenhoe_Rainfall'] = df['Wivenhoe_Rainfall'].round(1)
        df['Wivenhoe_Rainfall3Day'] = df['Wivenhoe_Rainfall3Day'].round(1)
        df['Wivenhoe_Rainfall7Day'] = df['Wivenhoe_Rainfall7Day'].round(1)
        
        print(f"Added Wivenhoe rainfall data with {df['Wivenhoe_Rainfall'].notna().sum()} non-null values")
    
    # Load and integrate Wivenhoe Dam data
    print("Loading Wivenhoe Dam data...")
    wivenhoe_df = load_wivenhoe_data()
    df = integrate_wivenhoe_data(df, wivenhoe_df, wivenhoe_completion_date)
    
    # Load and integrate tributary data
    print("\nLoading tributary river data...")
    tributary_data = load_tributary_data()
    df = integrate_tributary_data(df, tributary_data)
    
    # Round water level values to 2 decimal places
    df['WaterLevel'] = df['WaterLevel'].round(2)
    
    # Round rainfall values for readability
    if 'Rainfall' in df.columns:  # Make sure rainfall column exists
        df['Rainfall'] = df['Rainfall'].round(1)
    
    print(f"Synthetic data generation complete in {time.time() - start_time:.2f} seconds")
    
    return df, real_data

def load_data():
    """Load river gauge data"""
    print("Loading river gauge data...")
    try:
        real_data = pd.read_csv("data/Brisbane City Gauge -BNA8552015 to 2024.csv", parse_dates=['Timestamp'])
        
        # Make timezone-naive by converting to datetime64[ns]
        real_data['Date'] = real_data['Timestamp'].dt.tz_localize(None)
        
        # Rename for clarity
        real_data.rename(columns={'Value': 'WaterLevel'}, inplace=True)
        
        # Drop original timestamp to avoid confusion
        real_data = real_data.drop(columns=['Timestamp'])
        
        # Set index and ensure daily frequency
        real_data.set_index('Date', inplace=True)
        real_data = real_data.asfreq('D')  # Ensure daily frequency
        real_data = real_data.interpolate(method='time')  # Fill small gaps
    except FileNotFoundError:
        print("WARNING: Gauge data file not found, creating empty dataframe")
        real_data = pd.DataFrame(columns=['Date', 'WaterLevel'])
        real_data.set_index('Date', inplace=True)
    
    # Load and prepare rainfall data
    print("Processing rainfall data...")
    rainfall_files = [
        "data/IDCJAC0009_040237_1800_Data.csv",
        "data/IDCJAC0009_040214_1800_Data.csv"
    ]
    
    # Also try to load the merged rainfall data files
    merged_rainfall_files = [
        "data/Ipswich_Area_Rainfall_Merged.csv",
        "data/Wivenhoe_Area_Rainfall_Merged.csv"
    ]
    
    all_rainfall = []
    for file in rainfall_files:
        try:
            df = pd.read_csv(file)
            
            # Create date column
            df['Date'] = pd.to_datetime({
                'year': df['Year'], 
                'month': df['Month'], 
                'day': df['Day']
            })
            
            # Find rainfall column (column names might vary)
            rainfall_col = [c for c in df.columns if 'Rainfall amount' in c][0]
            
            # Keep only relevant columns
            rain_data = df[['Date', rainfall_col]].rename(columns={rainfall_col: 'Rainfall'})
            all_rainfall.append(rain_data)
        except FileNotFoundError:
            print(f"WARNING: Rainfall file {file} not found")
    
    # Try to load the merged rainfall data
    merged_rainfall_data = {}
    for file in merged_rainfall_files:
        try:
            df = pd.read_csv(file, parse_dates=['Date'])
            location = os.path.basename(file).split('_')[0]  # Extract location (Ipswich or Wivenhoe)
            print(f"Loaded merged rainfall data for {location} from {file}")
            merged_rainfall_data[location] = df
        except FileNotFoundError:
            print(f"WARNING: Merged rainfall file {file} not found")
    
    # If no rainfall data was loaded, create empty series
    if not all_rainfall:
        print("No rainfall data found, creating synthetic rainfall")
        # Create synthetic rainfall covering a wide date range
        all_dates = pd.date_range(start='1840-01-01', end='2025-01-01', freq='D')
        synthetic_rain = pd.DataFrame({'Date': all_dates, 'Rainfall': np.random.gamma(0.5, 10, size=len(all_dates))})
        all_rainfall = [synthetic_rain]
    
    # Merge all rainfall data
    if all_rainfall:
        rainfall_data = pd.concat(all_rainfall, ignore_index=True)
        rainfall_data = rainfall_data.drop_duplicates(subset='Date', keep='first')
        rainfall_data.set_index('Date', inplace=True)
    else:
        rainfall_data = pd.DataFrame(columns=['Rainfall'])
        rainfall_data.index.name = 'Date'
    
    # Merge with gauge data
    if not real_data.empty:
        real_data = pd.merge(real_data, rainfall_data, left_index=True, right_index=True, how='left')
    
    return real_data

def main():
    print("======================================================")
    print("  Brisbane River Synthetic Data Generator with Tributary and Dam Integration")
    print("======================================================")
    
    # Record start time
    start_time = time.time()
    
    # Check if output directory exists
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate synthetic data
    synthetic_data, real_data = generate_synthetic_data()
    
    # Save the synthetic data
    print("\nSaving synthetic data...")
    
    # Verify columns before saving
    print("\nChecking columns before saving:")
    print(f"Columns in dataset: {synthetic_data.columns.tolist()}")
    
    # Save to CSV
    output_file = os.path.join(output_dir, "brisbane_river_synthetic_data.csv")
    synthetic_data.to_csv(output_file, index=False)
    print(f"Synthetic data saved to {output_file}")
    
    # Also save a filled version for visualization
    filled_data = synthetic_data.copy()
    
    # Forward fill missing values for visualization purposes
    for col in filled_data.columns:
        if col not in ['Date', 'FloodCategory', 'IsFlood', 'WivenhoeDamExists']:
            filled_data[col] = filled_data[col].ffill().bfill()
    
    filled_output_file = os.path.join(output_dir, "brisbane_river_synthetic_data_filled.csv")
    filled_data.to_csv(filled_output_file, index=False)
    print(f"Filled data (for visualization) saved to {filled_output_file}")
    
    # Create a reversed version (newest first) for some ML applications
    if 'Date' in synthetic_data.columns:
        reversed_data = synthetic_data.sort_values('Date', ascending=False).reset_index(drop=True)
        reversed_output_file = os.path.join(output_dir, "brisbane_river_synthetic_data_reversed.csv")
        reversed_data.to_csv(reversed_output_file, index=False)
        print(f"\nReversed data (newest first) saved to {reversed_output_file} for machine learning purposes")
        print(f"  - Date range: {reversed_data['Date'].max()} to {reversed_data['Date'].min()}")
    
    # Calculate API (Antecedent Precipitation Index) for catchment saturation
    print("\nCalculating API (Antecedent Precipitation Index)...")
    synthetic_data['API'] = 0.0
    
    # Use a decay factor of 0.9 (standard value for API calculation)
    k = 0.9
    
    # Start with the first day's rainfall
    if not synthetic_data.empty:
        synthetic_data.loc[0, 'API'] = synthetic_data.loc[0, 'Rainfall']
        
        # Calculate API for each subsequent day
        for i in range(1, len(synthetic_data)):
            # API(t) = k * API(t-1) + Rainfall(t)
            prev_api = synthetic_data.loc[i-1, 'API']
            current_rain = synthetic_data.loc[i, 'Rainfall']
            synthetic_data.loc[i, 'API'] = k * prev_api + current_rain
    
    # Round API values to 3 decimal places
    synthetic_data['API'] = synthetic_data['API'].round(3)
    
    # Add tide_height feature (capped at 1.7m - BOM threshold for Minor Flooding)
    print("\nAdding tide_height feature (capped at 1.7m)...")
    tide_threshold = 1.7  # meters - BOM threshold for Minor Flooding
    synthetic_data['tide_height'] = synthetic_data['WaterLevel'].clip(upper=tide_threshold)
    
    # Round tide_height to 2 decimal places
    synthetic_data['tide_height'] = synthetic_data['tide_height'].round(2)
    
    # Print some statistics about the tidal influence
    tidal_count = (synthetic_data['WaterLevel'] <= tide_threshold).sum()
    flood_count = (synthetic_data['WaterLevel'] > tide_threshold).sum()
    total_count = len(synthetic_data)
    
    print(f"Tidal Analysis:")
    print(f"  Records with primarily tidal influence (<={tide_threshold}m): {tidal_count} ({tidal_count/total_count*100:.1f}%)")
    print(f"  Records with flood component (>{tide_threshold}m): {flood_count} ({flood_count/total_count*100:.1f}%)")
    print(f"  Mean tide height: {synthetic_data['tide_height'].mean():.2f}m")
    print(f"  Mean water level: {synthetic_data['WaterLevel'].mean():.2f}m")
    
    # Fill missing data as requested
    print("\nFilling missing data:")
    
    # 1. Fill missing Ipswich rainfall data with Brisbane rainfall data
    if 'Ipswich_Rainfall' in synthetic_data.columns:
        missing_ipswich = synthetic_data['Ipswich_Rainfall'].isna().sum()
        if missing_ipswich > 0:
            print(f"  - Filling {missing_ipswich} missing Ipswich rainfall values with Brisbane rainfall data")
            synthetic_data['Ipswich_Rainfall'] = synthetic_data['Ipswich_Rainfall'].fillna(synthetic_data['Rainfall'])
            synthetic_data['Ipswich_Rainfall3Day'] = synthetic_data['Ipswich_Rainfall3Day'].fillna(synthetic_data['Rainfall3Day'])
            synthetic_data['Ipswich_Rainfall7Day'] = synthetic_data['Ipswich_Rainfall7Day'].fillna(synthetic_data['Rainfall7Day'])
    
    # 2. Fill missing Wivenhoe rainfall data with Brisbane rainfall data
    if 'Wivenhoe_Rainfall' in synthetic_data.columns:
        missing_wivenhoe = synthetic_data['Wivenhoe_Rainfall'].isna().sum()
        if missing_wivenhoe > 0:
            print(f"  - Filling {missing_wivenhoe} missing Wivenhoe rainfall values with Brisbane rainfall data")
            synthetic_data['Wivenhoe_Rainfall'] = synthetic_data['Wivenhoe_Rainfall'].fillna(synthetic_data['Rainfall'])
            synthetic_data['Wivenhoe_Rainfall3Day'] = synthetic_data['Wivenhoe_Rainfall3Day'].fillna(synthetic_data['Rainfall3Day'])
            synthetic_data['Wivenhoe_Rainfall7Day'] = synthetic_data['Wivenhoe_Rainfall7Day'].fillna(synthetic_data['Rainfall7Day'])
    
    # 3. Set Wivenhoe dam level to 0 when the dam doesn't exist
    if 'WivenhoeDamLevel_PCT' in synthetic_data.columns:
        missing_dam_levels = synthetic_data['WivenhoeDamLevel_PCT'].isna().sum()
        dam_not_exists = (synthetic_data['WivenhoeDamExists'] == 0).sum()
        
        # Fill dam levels with 0 where dam doesn't exist
        synthetic_data.loc[synthetic_data['WivenhoeDamExists'] == 0, 'WivenhoeDamLevel_PCT'] = 0
        
        # Count remaining missing values (dam exists but level is missing)
        remaining_missing = synthetic_data['WivenhoeDamLevel_PCT'].isna().sum()
        
        print(f"  - Set {dam_not_exists} Wivenhoe dam levels to 0 where dam doesn't exist")
        if remaining_missing > 0:
            print(f"  - Warning: {remaining_missing} dam levels still missing where dam exists")
    
    # 4. Fill missing tributary data using hydrologically-informed approach
    print("\n  - Filling missing tributary data...")
    synthetic_data = fill_tributary_data(synthetic_data, create_plots=False)
    
    # Save the data - explicitly include all columns
    output_file = os.path.join(output_dir, "brisbane_river_synthetic_data.csv")
    
    # Organize columns in chronological order based on when the data appears historically
    # 1. Date and core Brisbane river data (always present from 1840)
    # 2. Rainfall data from Brisbane, Ipswich, and Wivenhoe (from 1887)
    # 3. Tributary data (from late 1950s/1960s)
    # 4. Wivenhoe Dam data (from 1984)
    chronological_columns = [
        # Core date and river data (1840-present)
        'Date', 'WaterLevel', 'FloodCategory', 'IsFlood', 
        
        # Rainfall data (1887-present)
        'Rainfall', 'Rainfall3Day', 'Rainfall7Day', 'RainfallEffect', 'API',
        'Ipswich_Rainfall', 'Ipswich_Rainfall3Day', 'Ipswich_Rainfall7Day',
        'Wivenhoe_Rainfall', 'Wivenhoe_Rainfall3Day', 'Wivenhoe_Rainfall7Day',
        
        # Tributary data (1950s/1960s-present)
        'Savages_Level', 'Savages_Discharge',
        'Bremer_Level', 'Bremer_Discharge',
        'Lockyer_Level', 'Lockyer_Discharge',
        
        # Wivenhoe Dam data (1984-present)
        'WivenhoeDamExists', 'WivenhoeDamLevel_PCT',
        
        # Tide height feature
        'tide_height'
    ]
    
    # Ensure all columns exist in the dataframe
    final_columns = [col for col in chronological_columns if col in synthetic_data.columns]
    
    # Check if there are any columns in the dataframe that aren't in our ordered list
    missing_columns = [col for col in synthetic_data.columns if col not in chronological_columns]
    if missing_columns:
        print(f"Warning: Some columns were not included in the chronological ordering: {missing_columns}")
        # Add them to the end
        final_columns.extend(missing_columns)
    
    # Save with ordered columns
    synthetic_data.to_csv(output_file, index=False, columns=final_columns)
    print(f"\nSynthetic data saved to {output_file} with columns organized chronologically:")
    for i, col in enumerate(final_columns):
        print(f"  {i+1}. {col}")
    
    # Create a reversed version (newest first) for machine learning
    reversed_output_file = os.path.join(output_dir, "brisbane_river_synthetic_data_reversed.csv")
    
    # Sort by date in descending order (newest first)
    reversed_data = synthetic_data.sort_values('Date', ascending=False)
    
    # Save the reversed data
    reversed_data.to_csv(reversed_output_file, index=False, columns=final_columns)
    print(f"\nReversed data (newest first) saved to {reversed_output_file} for machine learning purposes")
    print(f"  - Date range: {reversed_data['Date'].max()} to {reversed_data['Date'].min()}")
    
    # Save a copy for the ML pipeline with a more descriptive name
    ml_scripts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_scripts")
    ml_data_file = os.path.join(ml_scripts_dir, "brisbane_river_synthetic_data.csv")
    print(f"\nSaving a copy for ML pipeline at {ml_data_file}...")
    synthetic_data.to_csv(ml_data_file, index=False)
    print("Copy saved successfully!")
    
    # Generate summary statistics
    total_days = len(synthetic_data)
    flood_stats = synthetic_data['FloodCategory'].value_counts()
    
    print("\n=== Synthetic Data Summary ===")
    print(f"Period covered: {synthetic_data['Date'].min().strftime('%Y-%m-%d')} to {synthetic_data['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Total days: {total_days:,}")
    
    for category in ['Minor', 'Moderate', 'Major']:
        count = flood_stats.get(category, 0)
        percentage = count / total_days * 100
        print(f"{category} flood days: {count:,} ({percentage:.2f}%)")
    
    print("\n=== Major Historical Floods Included ===")
    major_floods = sorted([(date, height) for date, height in HISTORICAL_FLOODS.items() 
                         if height >= FLOOD_LEVELS['Major']])
    
    for date_str, height in major_floods:
        date = pd.to_datetime(date_str)
        print(f"{date.strftime('%Y-%m-%d')}: {height:.2f}m")
    
    # Add Wivenhoe Dam summary
    if 'WivenhoeDamExists' in synthetic_data.columns:
        wivenhoe_exists = synthetic_data['WivenhoeDamExists'].sum()
        wivenhoe_percent = wivenhoe_exists / total_days * 100
        print(f"\n=== Wivenhoe Dam Summary ===")
        print(f"Dam existence days: {wivenhoe_exists:,} ({wivenhoe_percent:.2f}%)")
        print(f"Dam completion date: 1984-10-01")
        
        # Report on dam levels if we have the data
        if 'WivenhoeDamLevel_PCT' in synthetic_data.columns:
            dam_level_data = synthetic_data.loc[synthetic_data['WivenhoeDamExists'] == 1, 'WivenhoeDamLevel_PCT']

            if not dam_level_data.empty and not dam_level_data.isna().all():
                print(f"Average dam level: {dam_level_data.mean():.1f}%")
                print(f"Maximum dam level: {dam_level_data.max():.1f}%")
                print(f"Minimum dam level: {dam_level_data.min():.1f}%")
    
    # Add tributary data summary
    tributary_columns = [col for col in synthetic_data.columns if any(x in col for x in ['Bremer', 'Lockyer', 'Savages'])]
    if tributary_columns:
        print("\n=== Tributary Data Summary ===")
        
        # Group columns by tributary name
        tributary_groups = {
            'Bremer': [col for col in tributary_columns if 'Bremer' in col],
            'Lockyer': [col for col in tributary_columns if 'Lockyer' in col],
            'Savages': [col for col in tributary_columns if 'Savages' in col]
        }
        
        # Process each tributary group once
        for trib_name, trib_cols in tributary_groups.items():
            # Use the level column for statistics (not discharge)
            level_col = f"{trib_name}_Level"
            if level_col in synthetic_data.columns:
                trib_data = synthetic_data[level_col]
                non_null_count = trib_data.count()
                non_null_percent = non_null_count / total_days * 100
                
                print(f"\n{trib_name} River Data:")
                print(f"Records available: {non_null_count:,} ({non_null_percent:.2f}%)")
                
                if non_null_count > 0:
                    print(f"Data period: {synthetic_data.loc[trib_data.notna(), 'Date'].min().strftime('%Y-%m-%d')} to {synthetic_data.loc[trib_data.notna(), 'Date'].max().strftime('%Y-%m-%d')}")
                    print(f"Average level: {trib_data.mean():.2f}m")
                    print(f"Maximum level: {trib_data.max():.2f}m")
                    print(f"Minimum level: {trib_data.min():.2f}m")
    
    # Report total runtime
    total_time = time.time() - start_time
    print(f"\nTotal runtime: {total_time:.2f} seconds")
    print("\nProcess complete! Data saved to the 'output' directory.")
    
    # Run the visualization script
    print("\n=== Running Visualization Script ===")
    try:
        # Check if the visualization script exists
        if os.path.exists("brisbane_river_visualizations.py"):
            print("Found visualization script. Running it now...")
            
            # Use Python's subprocess module to run the script
            import subprocess
            subprocess.run(["python", "brisbane_river_visualizations.py"])
            print("Visualizations generated successfully!")
        else:
            print("WARNING: Could not find visualization script 'brisbane_river_visualizations.py'")
            print("Please run the visualization script manually.")
    except Exception as e:
        print(f"Error running visualization script: {e}")
        print("Please run the visualization script manually.")
    
    print("\nAll processing complete.")

if __name__ == "__main__":
    main()