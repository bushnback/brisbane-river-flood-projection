#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analyze Tributary Data

This script analyzes the existing tributary data to extract key statistics
like mean, min, max, and percentiles for river heights and discharge.
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

def analyze_tributary_data(csv_file):
    """
    Load and analyze the synthetic Brisbane River data, focusing on tributary statistics.
    
    Args:
        csv_file: Path to the CSV file containing the data
        
    Returns:
        Dictionary containing statistics for each tributary
    """
    print(f"Loading data from {csv_file}...")
    df = pd.read_csv(csv_file, parse_dates=['Date'])
    
    print(f"Loaded {len(df)} records spanning from {df['Date'].min()} to {df['Date'].max()}")
    
    # Define tributaries and their columns
    tributaries = {
        'Brisbane': ['WaterLevel'],
        'Bremer': ['Bremer_Level', 'Bremer_Discharge'],
        'Savages': ['Savages_Level', 'Savages_Discharge'],
        'Lockyer': ['Lockyer_Level', 'Lockyer_Discharge']
    }
    
    # Initialize results dictionary
    results = {}
    
    # Analyze each tributary
    for tributary, columns in tributaries.items():
        print(f"\nAnalyzing {tributary} data...")
        
        level_col = [col for col in columns if 'Level' in col or col == 'WaterLevel']
        if not level_col:
            print(f"No level column found for {tributary}")
            continue
            
        level_col = level_col[0]
        
        # Filter out NaN values
        valid_data = df[~df[level_col].isna()]
        
        if len(valid_data) == 0:
            print(f"No valid data found for {tributary}")
            continue
            
        # Calculate statistics
        stats = {
            'count': len(valid_data),
            'percentage': len(valid_data) / len(df) * 100,
            'date_range': (valid_data['Date'].min(), valid_data['Date'].max()),
            'mean': valid_data[level_col].mean(),
            'median': valid_data[level_col].median(),
            'min': valid_data[level_col].min(),
            'max': valid_data[level_col].max(),
            'std': valid_data[level_col].std(),
            'percentiles': {
                '10%': valid_data[level_col].quantile(0.1),
                '25%': valid_data[level_col].quantile(0.25),
                '75%': valid_data[level_col].quantile(0.75),
                '90%': valid_data[level_col].quantile(0.9),
                '95%': valid_data[level_col].quantile(0.95),
                '99%': valid_data[level_col].quantile(0.99)
            }
        }
        
        # Print summary
        print(f"  Records: {stats['count']} ({stats['percentage']:.2f}% of total)")
        print(f"  Date range: {stats['date_range'][0]} to {stats['date_range'][1]}")
        print(f"  Mean level: {stats['mean']:.2f}m")
        print(f"  Median level: {stats['median']:.2f}m")
        print(f"  Min level: {stats['min']:.2f}m")
        print(f"  Max level: {stats['max']:.2f}m")
        print(f"  Standard deviation: {stats['std']:.2f}m")
        print(f"  Percentiles:")
        for percentile, value in stats['percentiles'].items():
            print(f"    {percentile}: {value:.2f}m")
        
        # Store results
        results[tributary] = stats
        
        # Create histogram of levels
        plt.figure(figsize=(10, 6))
        plt.hist(valid_data[level_col], bins=50, alpha=0.7)
        plt.title(f"{tributary} River Level Distribution")
        plt.xlabel("River Level (m)")
        plt.ylabel("Frequency")
        plt.grid(True, alpha=0.3)
        
        # Add vertical lines for key statistics
        plt.axvline(stats['mean'], color='r', linestyle='--', label=f"Mean: {stats['mean']:.2f}m")
        plt.axvline(stats['median'], color='g', linestyle='--', label=f"Median: {stats['median']:.2f}m")
        
        # Add flood thresholds if available
        if tributary == 'Brisbane':
            plt.axvline(1.7, color='y', linestyle='-', label="Minor Flood: 1.7m")
            plt.axvline(2.6, color='orange', linestyle='-', label="Moderate Flood: 2.6m")
            plt.axvline(3.5, color='r', linestyle='-', label="Major Flood: 3.5m")
        elif tributary == 'Bremer':
            plt.axvline(5.0, color='y', linestyle='-', label="Minor Flood: 5.0m")
            plt.axvline(6.5, color='orange', linestyle='-', label="Moderate Flood: 6.5m")
            plt.axvline(8.5, color='r', linestyle='-', label="Major Flood: 8.5m")
        elif tributary == 'Savages':
            plt.axvline(9.0, color='y', linestyle='-', label="Minor Flood: 9.0m")
            plt.axvline(16.0, color='orange', linestyle='-', label="Moderate Flood: 16.0m")
            plt.axvline(21.0, color='r', linestyle='-', label="Major Flood: 21.0m")
        elif tributary == 'Lockyer':
            plt.axvline(10.5, color='y', linestyle='-', label="Minor Flood: 10.5m")
            plt.axvline(12.0, color='orange', linestyle='-', label="Moderate Flood: 12.0m")
            plt.axvline(13.5, color='r', linestyle='-', label="Major Flood: 13.5m")
            
        plt.legend()
        plt.tight_layout()
        
        # Create output directory if it doesn't exist
        output_dir = "analysis_output"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save the plot
        plt.savefig(os.path.join(output_dir, f"{tributary}_level_distribution.png"))
        plt.close()
        
    return results

def main():
    """Main function to run the analysis"""
    print("=== Tributary Data Analysis ===")
    
    # Analyze the data
    csv_file = os.path.join("output", "synthetic_brisbane_port_gauge.csv")
    results = analyze_tributary_data(csv_file)
    
    # Save results to CSV
    output_dir = "analysis_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create summary dataframe
    summary_data = []
    for tributary, stats in results.items():
        summary_data.append({
            'Tributary': tributary,
            'Records': stats['count'],
            'Coverage (%)': stats['percentage'],
            'Start Date': stats['date_range'][0],
            'End Date': stats['date_range'][1],
            'Mean (m)': stats['mean'],
            'Median (m)': stats['median'],
            'Min (m)': stats['min'],
            'Max (m)': stats['max'],
            'Std Dev (m)': stats['std'],
            '10th Percentile (m)': stats['percentiles']['10%'],
            '25th Percentile (m)': stats['percentiles']['25%'],
            '75th Percentile (m)': stats['percentiles']['75%'],
            '90th Percentile (m)': stats['percentiles']['90%'],
            '95th Percentile (m)': stats['percentiles']['95%'],
            '99th Percentile (m)': stats['percentiles']['99%']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(os.path.join(output_dir, "tributary_statistics.csv"), index=False)
    
    print(f"\nAnalysis complete. Results saved to {output_dir}/tributary_statistics.csv")
    print(f"Histograms saved to {output_dir}/")

if __name__ == "__main__":
    main()
