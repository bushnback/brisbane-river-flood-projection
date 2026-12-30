import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.fft import rfft, irfft
from scipy.interpolate import make_interp_spline, BSpline
from scipy.ndimage import gaussian_filter1d
import os
import time

# === Brisbane River Flood Levels ===
FLOOD_LEVELS = {
    'Minor': 1.70,
    'Moderate': 2.60,
    'Major': 3.50
}

# === Historical Flood Peaks (from provided data) ===
HISTORICAL_FLOODS = {
    '1841-01-14': 8.43,  # Highest recorded
    '1844-01-10': 7.10,
    '1863-02-01': 3.80,  # Approximated to start of month
    '1887-01-15': 3.80,  # Approximated mid-month
    '1889-07-01': 3.80,  # Approximated
    '1890-03-01': 5.30,  # Approximate date, confirmed value
    '1893-02-06': 8.35,  # First flood of Black February
    '1893-02-13': 3.29,  # Lesser flood between major events
    '1893-02-19': 8.09,  # Second major flood
    '1897-06-01': 5.00,  # Approximated to start of month
    '1907-02-01': 3.60,  # Approximate date
    '1974-01-29': 5.45,  # Actual peak was 29 Jan 1974
    '2011-01-13': 4.46,  # Peak occurred 13 Jan, not 11 Jan
    '2022-02-28': 3.85,  # Accurate
}

# === Define realistic water level parameters based on observed data ===
BASE_LEVEL_PARAMS = {
    'min': 0.7,    # Minimum normal level
    'max': 1.6,    # Maximum normal level
    'mean': 1.15,  # Average normal level
}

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
    
    # If no rainfall data was loaded, create empty series
    if not all_rainfall:
        print("No rainfall data found, creating synthetic rainfall")
        # Create synthetic rainfall covering a wide date range
        all_dates = pd.date_range(start='1840-01-01', end='2025-01-01', freq='D')
        synthetic_rain = pd.DataFrame({'Date': all_dates, 'Rainfall': np.random.gamma(0.5, 10, size=len(all_dates))})
        all_rainfall = [synthetic_rain]
    
    # Merge rainfall data
    merged_rainfall = pd.concat(all_rainfall)
    
    # Handle duplicates by taking average
    rainfall_daily = merged_rainfall.groupby('Date')['Rainfall'].mean().reset_index()
    rainfall_daily.set_index('Date', inplace=True)
    
    # If real gauge data is empty, create a minimal dataset
    if len(real_data) == 0:
        print("Creating minimal dataset for model calibration")
        # Create a year of synthetic data to calibrate with
        dates = pd.date_range(start='2015-01-01', end='2016-01-01', freq='D')
        real_data = pd.DataFrame(index=dates)
        
        # Generate random baseline within realistic ranges with smoothing
        baseline_levels = np.random.uniform(
            BASE_LEVEL_PARAMS['min'], 
            BASE_LEVEL_PARAMS['max'], 
            len(dates)
        )
        smoothed_levels = gaussian_filter1d(baseline_levels, sigma=3)
        real_data['WaterLevel'] = smoothed_levels
        
        # Find overlapping rainfall dates
        common_dates = real_data.index.intersection(rainfall_daily.index)
        if len(common_dates) > 0:
            real_data = real_data.loc[common_dates]
        else:
            # If no overlap, use a subset of rainfall data
            sample_period = rainfall_daily.index[-365:]
            real_data = pd.DataFrame(index=sample_period)
            
            # Generate random baseline within realistic ranges with smoothing
            baseline_levels = np.random.uniform(
                BASE_LEVEL_PARAMS['min'], 
                BASE_LEVEL_PARAMS['max'], 
                len(sample_period)
            )
            smoothed_levels = gaussian_filter1d(baseline_levels, sigma=3)
            real_data['WaterLevel'] = smoothed_levels
    
    # Join with water level data
    if not rainfall_daily.empty and not real_data.empty:
        # Use only the intersection of dates
        common_dates = real_data.index.intersection(rainfall_daily.index)
        if len(common_dates) > 0:
            real_data = real_data.loc[common_dates]
            rainfall_daily = rainfall_daily.loc[common_dates]
            real_data['Rainfall'] = rainfall_daily['Rainfall']
        else:
            print("WARNING: No overlapping dates between rainfall and gauge data")
            real_data['Rainfall'] = 0.0
    else:
        real_data['Rainfall'] = 0.0
    
    # Fill missing rainfall values
    real_data['Rainfall'] = real_data['Rainfall'].fillna(0)
    
    # Calculate Antecedent Precipitation Index (API)
    decay_factor = 0.9
    api = np.zeros(len(real_data))
    api[0] = real_data['Rainfall'].iloc[0]
    
    for i in range(1, len(real_data)):
        api[i] = decay_factor * api[i-1] + real_data['Rainfall'].iloc[i]
    
    real_data['API'] = api
    
    return real_data

def create_smooth_flood_waveform(center_date, peak_level, base_level=1.0):
    """
    Generate a smooth, realistic flood hydrograph similar to the pattern in the BOM chart
    Uses spline interpolation for smoothness and avoids sharp peaks
    """
    # Determine flood parameters based on magnitude
    # Higher floods take longer to rise and recede
    
    # Calculate days before and after peak
    if peak_level >= 5.0:  # Major flood (large)
        days_pre_peak = 4
        days_post_peak = 12
    elif peak_level >= 3.5:  # Major flood (smaller)
        days_pre_peak = 3  
        days_post_peak = 10
    elif peak_level >= 2.6:  # Moderate flood
        days_pre_peak = 3
        days_post_peak = 8
    else:  # Minor flood
        days_pre_peak = 2
        days_post_peak = 6
    
    # Create date range for entire flood period
    all_dates = pd.date_range(
        start=center_date - timedelta(days=days_pre_peak),
        end=center_date + timedelta(days=days_post_peak),
        freq='D'
    )
    
    # Calculate total days in the flood event
    total_days = len(all_dates)
    
    # Calculate peak position in the sequence
    peak_idx = days_pre_peak
    
    # Position of control points
    # [0, ~25%, peak, ~75%, 100%]
    control_indices = [0, peak_idx//2, peak_idx, peak_idx + (total_days - peak_idx)//2, total_days - 1]
    
    # Heights at control points
    # Start at base level, gradual rise, peak, mid-recession, final base level
    y_points = [
        base_level,  # Starting level
        base_level + (peak_level - base_level) * 0.3,  # Early rise
        peak_level,  # Peak level
        base_level + (peak_level - base_level) * 0.2,  # Mid-recession
        base_level  # Final level
    ]
    
    # Create a smoothing spline to interpolate between control points
    x_smooth = np.linspace(0, total_days - 1, total_days)
    spl = make_interp_spline(control_indices, y_points, k=3)  # k=3 gives cubic spline
    heights_smooth = spl(x_smooth)
    
    # Ensure we don't go below base level
    heights_smooth = np.maximum(heights_smooth, base_level)
    
    # Create data frame with smooth heights
    df = pd.DataFrame({
        'Date': all_dates,
        'WaterLevel': heights_smooth
    })
    
    return df

def generate_rainfall_efficiently(df, historical_floods):
    """Generate realistic rainfall patterns efficiently"""
    print("Generating rainfall pattern...")
    start_time = time.time()
    
    # Create empty rainfall column if it doesn't exist
    if 'Rainfall' not in df.columns:
        df['Rainfall'] = 0.0
    
    # Find dates that don't have rainfall data
    missing_rainfall = df['Rainfall'].isna() | (df['Rainfall'] == 0)
    
    if missing_rainfall.sum() > 0:
        print(f"Generating rainfall for {missing_rainfall.sum()} days")
        
        # Monthly rainfall parameters - more in summer (Dec-Feb), less in winter (Jun-Aug)
        month_params = {
            1: {'prob': 0.4, 'scale': 15.0},  # January (summer)
            2: {'prob': 0.4, 'scale': 15.0},  # February (summer)
            3: {'prob': 0.3, 'scale': 10.0},  # March (fall)
            4: {'prob': 0.3, 'scale': 10.0},  # April (fall)
            5: {'prob': 0.3, 'scale': 10.0},  # May (fall)
            6: {'prob': 0.2, 'scale': 5.0},   # June (winter)
            7: {'prob': 0.2, 'scale': 5.0},   # July (winter)
            8: {'prob': 0.2, 'scale': 5.0},   # August (winter)
            9: {'prob': 0.3, 'scale': 10.0},  # September (spring)
            10: {'prob': 0.3, 'scale': 10.0}, # October (spring)
            11: {'prob': 0.3, 'scale': 10.0}, # November (spring)
            12: {'prob': 0.4, 'scale': 15.0}  # December (summer)
        }
        
        # Generate base rainfall by month
        for month, params in month_params.items():
            # Create mask for this month AND missing rainfall
            mask = (df['Date'].dt.month == month) & missing_rainfall
            days_in_month = mask.sum()
            
            if days_in_month > 0:
                # Generate rainfall occurrence (binary)
                rain_days = np.random.random(days_in_month) < params['prob']
                
                # Generate rainfall amounts (gamma distribution)
                rain_amounts = np.zeros(days_in_month)
                rain_amounts[rain_days] = np.random.gamma(
                    shape=0.5, 
                    scale=params['scale'], 
                    size=rain_days.sum()
                )
                
                # Apply to dataframe
                df.loc[mask, 'Rainfall'] = rain_amounts
        
        # Create flood rainfall - add rainfall before each historical flood
        print("Adding rainfall events before historical floods...")
        
        # Pre-calculate all flood dates
        flood_dates = {pd.to_datetime(date_str): height for date_str, height in historical_floods.items()}
        
        # For each date in the dataframe, check if it's within 10 days before any flood
        for flood_date, peak_height in flood_dates.items():
            # Calculate how much rainfall to generate (bigger floods = more rain)
            rain_intensity = min(40, max(10, peak_height * 5))  # Scale with flood height
            
            # Create mask for 10 days before this flood AND missing rainfall
            pre_flood_start = flood_date - timedelta(days=10)
            mask = (df['Date'] >= pre_flood_start) & (df['Date'] < flood_date) & missing_rainfall
            days_before = mask.sum()
            
            if days_before > 0:
                # Get indices of days before flood
                indices = df.index[mask]
                
                # Calculate weight (higher closer to flood)
                days_to_flood = [(flood_date - df.loc[idx, 'Date']).days for idx in indices]
                weights = 1 - (np.array(days_to_flood) / 10)  # Higher weight closer to flood
                
                # Generate additional rainfall with 70% probability on each day
                rain_prob = np.random.random(days_before) < 0.7
                
                # Add rainfall where probability is true
                for i, idx in enumerate(indices):
                    if rain_prob[i]:
                        # Add rainfall - higher closer to flood
                        additional_rain = np.random.gamma(
                            shape=0.7, 
                            scale=rain_intensity
                        ) * weights[i]
                        
                        df.loc[idx, 'Rainfall'] += additional_rain
    
    print(f"Rainfall generation complete in {time.time() - start_time:.2f} seconds")
    return df

def apply_rainfall_runoff_model(df):
    """Apply rainfall-runoff model to adjust water levels based on rainfall"""
    print("Applying rainfall-runoff model with delay...")
    
    # Create empty column for rainfall-induced river height change
    df['RainfallEffect'] = 0.0
    
    # Set parameters for rainfall-runoff model
    runoff_coefficient = 0.01  # Base coefficient
    rainfall_threshold = 30.0  # Minimum rainfall (mm) before significant effect occurs
    max_effect = 2.5  # Maximum effect of rainfall
    delay_days = 2  # Delay in days for peak effect
    
    # Calculate API (Antecedent Precipitation Index) - this measures catchment saturation
    df['API'] = 0.0
    decay_factor = 0.9  # Daily decay of soil moisture
    
    if len(df) > 0:
        df.loc[0, 'API'] = df.loc[0, 'Rainfall']
        
        for i in range(1, len(df)):
            prev_api = df.loc[i-1, 'API']
            today_rain = df.loc[i, 'Rainfall']
            df.loc[i, 'API'] = (prev_api * decay_factor + today_rain).round(3)  # Round API to 3 decimal places
    
    # Apply delayed effect of rainfall on river heights - only for significant rainfall
    for i in range(delay_days, len(df)):
        # Calculate total rainfall over past 3 days to detect significant events
        past_3day_rain = sum(df.loc[i-j, 'Rainfall'] for j in range(1, 4) if i-j >= 0)
        
        # Only apply effect if there was significant rainfall
        if past_3day_rain > rainfall_threshold:
            # Look back at rainfall from previous days
            for j in range(1, delay_days + 1):
                # Get rainfall from j days ago
                past_rain = df.loc[i-j, 'Rainfall']
                
                # Calculate effect - only for rainfall above daily threshold
                if past_rain > rainfall_threshold / 3:  # Daily threshold
                    # Stronger effect on day matching the delay parameter
                    effect_weight = 1.0 if j == delay_days else j / delay_days
                    
                    # Higher API = greater effect (wetter catchment)
                    catchment_factor = max(1.0, df.loc[i-j, 'API'] / 50)
                    
                    # Exponential response to heavy rainfall (much larger effect for very heavy rain)
                    rainfall_factor = max(0, (past_rain - (rainfall_threshold / 3)) / 10) ** 1.5
                    
                    # Add this rainfall's effect to the river height
                    effect = runoff_coefficient * effect_weight * catchment_factor * rainfall_factor
                    effect = min(effect, max_effect)  # Cap the effect to prevent unrealistic floods
                    
                    df.loc[i, 'RainfallEffect'] += effect
    
    # Apply rainfall effect to water level
    df['RainfallEffect'] = df['RainfallEffect'].round(3)  # Round rainfall effect to 3 decimal places
    df['WaterLevel'] = df['WaterLevel'] + df['RainfallEffect']
    
    return df

def calculate_cumulative_rainfall(df):
    """Calculate cumulative rainfall over different time periods"""
    print("Calculating cumulative rainfall columns...")
    df['Rainfall3Day'] = 0.0
    df['Rainfall7Day'] = 0.0
    
    # Loop through the dataframe and calculate cumulative rainfall
    for i in range(len(df)):
        # Calculate 3-day cumulative rainfall (current day plus previous 2 days)
        rain_3day = df.loc[i, 'Rainfall']
        for j in range(1, 3):  # Look back 2 more days
            if i-j >= 0:  # Make sure we don't go before the start of the dataframe
                rain_3day += df.loc[i-j, 'Rainfall']
        df.loc[i, 'Rainfall3Day'] = rain_3day
        
        # Calculate 7-day cumulative rainfall (current day plus previous 6 days)
        rain_7day = df.loc[i, 'Rainfall']
        for j in range(1, 7):  # Look back 6 more days
            if i-j >= 0:  # Make sure we don't go before the start of the dataframe
                rain_7day += df.loc[i-j, 'Rainfall']
        df.loc[i, 'Rainfall7Day'] = rain_7day
    
    # Round values
    df['Rainfall3Day'] = df['Rainfall3Day'].round(1)
    df['Rainfall7Day'] = df['Rainfall7Day'].round(1)
    
    return df

def categorize_flood_levels(df):
    """Add flood categorization based on water levels"""
    print("Categorizing flood levels...")
    df['FloodCategory'] = 'No Flood'
    df.loc[df['WaterLevel'] >= FLOOD_LEVELS['Major'], 'FloodCategory'] = 'Major'
    df.loc[(df['WaterLevel'] >= FLOOD_LEVELS['Moderate']) & 
           (df['WaterLevel'] < FLOOD_LEVELS['Major']), 'FloodCategory'] = 'Moderate'
    df.loc[(df['WaterLevel'] >= FLOOD_LEVELS['Minor']) & 
           (df['WaterLevel'] < FLOOD_LEVELS['Moderate']), 'FloodCategory'] = 'Minor'
    
    return df