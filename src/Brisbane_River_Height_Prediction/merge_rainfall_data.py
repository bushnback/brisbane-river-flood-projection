#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Merge Rainfall Data Script - Simplified Approach

This script merges rainfall data files using a simplified approach:
1. For Wivenhoe/Esk: Use ESK POST OFFICE as the base and fill in 2025 data from SOMERSET DAM
2. For Ipswich: Use 1874-1994 data as base, add 1994-2011 from MT CROSBY, and 2015-2025 from Ipswich alert
   Fill the 2011-2015 gap with data from Esk

The merged files are saved to the data directory for use in the main Brisbane River Project.
"""

import os
import pandas as pd
from datetime import datetime

def load_rainfall_csv(file_path):
    """
    Load a rainfall CSV file and standardize its format.
    
    Args:
        file_path: Path to the rainfall CSV file
        
    Returns:
        DataFrame with standardized rainfall data
    """
    print(f"Loading file: {file_path}")
    
    # Load the CSV file
    df = pd.read_csv(file_path)
    
    # Create a date column from Year, Month, Day
    df['Date'] = pd.to_datetime({
        'year': df['Year'],
        'month': df['Month'],
        'day': df['Day']
    })
    
    # Find the rainfall column (column names might vary)
    rainfall_col = [c for c in df.columns if 'Rainfall amount' in c][0]
    
    # Keep only relevant columns and rename for consistency
    df = df[['Date', rainfall_col, 'Quality']].rename(columns={rainfall_col: 'Rainfall'})
    
    # Add source information (extract from file path)
    location = os.path.basename(os.path.dirname(file_path))
    df['Source'] = location.split('_')[0]
    
    return df

def merge_wivenhoe_data(base_dir, output_file):
    """
    Merge Wivenhoe area rainfall data using ESK POST OFFICE as the base.
    
    Args:
        base_dir: Base directory containing the merge folder
        output_file: Path to save the merged data
    """
    print("\nProcessing Wivenhoe/Esk area data")
    
    # Define file paths
    esk_file = os.path.join(base_dir, "merge", "Esk (wivenhoe dam) Daily Rainfall", 
                           "ESK POST OFFICE_040075_1886 to 2024", "IDCJAC0009_040075_1800_Data.csv")
    somerset_file = os.path.join(base_dir, "merge", "Esk (wivenhoe dam) Daily Rainfall", 
                                "SOMERSET DAM_040189_1936 t0 2025", "IDCJAC0009_040189_1800_Data.csv")
    
    # Load ESK POST OFFICE data (base dataset)
    esk_df = load_rainfall_csv(esk_file)
    print(f"  - Loaded {len(esk_df)} records from ESK POST OFFICE")
    print(f"  - Date range: {esk_df['Date'].min()} to {esk_df['Date'].max()}")
    
    # Load SOMERSET DAM data
    somerset_df = load_rainfall_csv(somerset_file)
    print(f"  - Loaded {len(somerset_df)} records from SOMERSET DAM")
    print(f"  - Date range: {somerset_df['Date'].min()} to {somerset_df['Date'].max()}")
    
    # Find the last date in ESK data
    last_esk_date = esk_df['Date'].max()
    
    # Get SOMERSET data after the last ESK date
    somerset_recent_df = somerset_df[somerset_df['Date'] > last_esk_date]
    print(f"  - Found {len(somerset_recent_df)} records from SOMERSET DAM after {last_esk_date}")
    
    # Combine the datasets
    merged_df = pd.concat([esk_df, somerset_recent_df])
    
    # Sort by date
    merged_df = merged_df.sort_values('Date')
    
    # Save to CSV
    merged_df.to_csv(output_file, index=False)
    print(f"Merged Wivenhoe/Esk data saved to {output_file}")
    print(f"  - Total records: {len(merged_df)}")
    print(f"  - Date range: {merged_df['Date'].min()} to {merged_df['Date'].max()}")
    
    return merged_df

def merge_ipswich_data(base_dir, output_file, esk_df=None):
    """
    Merge Ipswich area rainfall data using the 1874-1994 dataset as the base.
    
    Args:
        base_dir: Base directory containing the merge folder
        output_file: Path to save the merged data
        esk_df: Optional Esk dataset to fill gaps
    """
    print("\nProcessing Ipswich area data")
    
    # Define file paths
    ipswich_historical_file = os.path.join(base_dir, "merge", "Ipswich", 
                                         "Ipswich_040101_1874 to 1994", "IDCJAC0009_040101_1800_Data.csv")
    mt_crosby_file = os.path.join(base_dir, "merge", "Ipswich", 
                                "MT CROSBY_040142_1894 to 2011", "IDCJAC0009_040142_1800_Data.csv")
    ipswich_alert_file = os.path.join(base_dir, "merge", "Ipswich", 
                                    "Ipswich alert_040831_2015 to 2025", "IDCJAC0009_040831_1800_Data.csv")
    
    # Load Ipswich historical data (base dataset)
    ipswich_df = load_rainfall_csv(ipswich_historical_file)
    
    # Filter to start from January 1, 1887 as requested
    start_date = pd.Timestamp('1887-01-01')
    ipswich_df = ipswich_df[ipswich_df['Date'] >= start_date]
    
    print(f"  - Loaded {len(ipswich_df)} records from Ipswich historical (1887-1994)")
    print(f"  - Date range: {ipswich_df['Date'].min()} to {ipswich_df['Date'].max()}")
    
    # Load MT CROSBY data
    mt_crosby_df = load_rainfall_csv(mt_crosby_file)
    print(f"  - Loaded {len(mt_crosby_df)} records from MT CROSBY")
    print(f"  - Date range: {mt_crosby_df['Date'].min()} to {mt_crosby_df['Date'].max()}")
    
    # Load Ipswich alert data
    ipswich_alert_df = load_rainfall_csv(ipswich_alert_file)
    print(f"  - Loaded {len(ipswich_alert_df)} records from Ipswich alert")
    print(f"  - Date range: {ipswich_alert_df['Date'].min()} to {ipswich_alert_df['Date'].max()}")
    
    # Find the last date in Ipswich historical data
    last_ipswich_date = ipswich_df['Date'].max()
    
    # Get MT CROSBY data after the last Ipswich historical date
    mt_crosby_recent_df = mt_crosby_df[mt_crosby_df['Date'] > last_ipswich_date]
    print(f"  - Found {len(mt_crosby_recent_df)} records from MT CROSBY after {last_ipswich_date}")
    
    # Find the last date in MT CROSBY data
    last_mt_crosby_date = mt_crosby_df['Date'].max()
    
    # Get Ipswich alert data after the last MT CROSBY date
    ipswich_alert_recent_df = ipswich_alert_df[ipswich_alert_df['Date'] > last_mt_crosby_date]
    print(f"  - Found {len(ipswich_alert_recent_df)} records from Ipswich alert after {last_mt_crosby_date}")
    
    # Combine the datasets
    merged_df = pd.concat([ipswich_df, mt_crosby_recent_df, ipswich_alert_recent_df])
    
    # Fill the gap between MT CROSBY and Ipswich alert (2011-2015) with Esk data if available
    if esk_df is not None:
        gap_start = last_mt_crosby_date
        gap_end = ipswich_alert_df['Date'].min()
        
        print(f"  - Filling gap from {gap_start} to {gap_end} with Esk data")
        
        # Get Esk data for the gap period
        esk_gap_data = esk_df[(esk_df['Date'] > gap_start) & (esk_df['Date'] < gap_end)].copy()
        
        # Mark the source as 'ESK (Gap Fill)'
        esk_gap_data['Source'] = 'ESK (Gap Fill)'
        
        # Add the gap data
        merged_df = pd.concat([merged_df, esk_gap_data])
    
    # Sort by date
    merged_df = merged_df.sort_values('Date')
    
    # Save to CSV
    merged_df.to_csv(output_file, index=False)
    print(f"Merged Ipswich data saved to {output_file}")
    print(f"  - Total records: {len(merged_df)}")
    print(f"  - Date range: {merged_df['Date'].min()} to {merged_df['Date'].max()}")
    
    return merged_df

def main():
    """Main function to merge rainfall data files."""
    print("=== Brisbane River Project - Rainfall Data Merger (Simplified) ===")
    
    # Define base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Create data directory if it doesn't exist
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Define output files
    esk_output = os.path.join(data_dir, "Wivenhoe_Area_Rainfall_Merged.csv")
    ipswich_output = os.path.join(data_dir, "Ipswich_Area_Rainfall_Merged.csv")
    
    # Process Wivenhoe/Esk data
    esk_df = merge_wivenhoe_data(base_dir, esk_output)
    
    # Process Ipswich data, using Esk data to fill gaps
    ipswich_df = merge_ipswich_data(base_dir, ipswich_output, esk_df)
    
    print("\n=== Rainfall Data Merging Complete ===")
    print(f"Merged files saved to the data directory:")
    print(f"1. {os.path.basename(esk_output)}")
    print(f"2. {os.path.basename(ipswich_output)}")
    print("\nThese files can now be used in the main Brisbane River Project.")

if __name__ == "__main__":
    main()
