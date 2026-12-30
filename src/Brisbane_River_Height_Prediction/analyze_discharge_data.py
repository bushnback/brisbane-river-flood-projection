#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Analyze Discharge-Height Relationships

This script analyzes the relationship between river height and discharge
for each tributary to develop accurate rating curves.
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def power_law(x, a, b):
    """Power law function: y = a * x^b"""
    return a * (x ** b)

def analyze_discharge_relationship(csv_file):
    """
    Analyze the relationship between river height and discharge for each tributary.
    
    Args:
        csv_file: Path to the CSV file containing the data
    """
    print(f"Loading data from {csv_file}...")
    df = pd.read_csv(csv_file, parse_dates=['Date'])
    
    print(f"Loaded {len(df)} records spanning from {df['Date'].min()} to {df['Date'].max()}")
    
    # Define tributaries and their columns
    tributaries = [
        ('Bremer', 'Bremer_Level', 'Bremer_Discharge'),
        ('Savages', 'Savages_Level', 'Savages_Discharge'),
        ('Lockyer', 'Lockyer_Level', 'Lockyer_Discharge')
    ]
    
    # Create output directory
    output_dir = "analysis_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Analyze each tributary
    results = {}
    
    for name, level_col, discharge_col in tributaries:
        print(f"\nAnalyzing {name} River height-discharge relationship...")
        
        # Filter out rows with missing data
        valid_data = df[~df[level_col].isna() & ~df[discharge_col].isna() & (df[level_col] > 0)]
        
        if len(valid_data) == 0:
            print(f"No valid data found for {name}")
            continue
        
        print(f"Found {len(valid_data)} valid records for {name}")
        
        # Calculate basic statistics
        min_level = valid_data[level_col].min()
        max_level = valid_data[level_col].max()
        min_discharge = valid_data[discharge_col].min()
        max_discharge = valid_data[discharge_col].max()
        
        print(f"Level range: {min_level:.2f}m to {max_level:.2f}m")
        print(f"Discharge range: {min_discharge:.2f} ML/day to {max_discharge:.2f} ML/day")
        
        # Create scatter plot
        plt.figure(figsize=(12, 8))
        plt.scatter(valid_data[level_col], valid_data[discharge_col], alpha=0.5, s=10)
        plt.title(f"{name} River: Height vs Discharge Relationship")
        plt.xlabel("River Height (m)")
        plt.ylabel("Discharge (ML/day)")
        plt.grid(True, alpha=0.3)
        
        # Add log scale for better visualization
        plt.yscale('log')
        
        # Fit power law function (Q = a * H^b)
        try:
            # Filter out zero or negative values for log fitting
            fit_data = valid_data[(valid_data[level_col] > 0.1) & (valid_data[discharge_col] > 0.1)]
            
            if len(fit_data) > 10:  # Only fit if we have enough data points
                popt, pcov = curve_fit(
                    power_law, 
                    fit_data[level_col], 
                    fit_data[discharge_col],
                    p0=[10, 2.5],  # Initial guess
                    bounds=([0.1, 1.0], [1000, 5.0])  # Reasonable bounds
                )
                
                a, b = popt
                print(f"Fitted power law: Q = {a:.2f} * H^{b:.2f}")
                
                # Calculate R-squared
                y_pred = power_law(fit_data[level_col], a, b)
                ss_tot = np.sum((fit_data[discharge_col] - fit_data[discharge_col].mean()) ** 2)
                ss_res = np.sum((fit_data[discharge_col] - y_pred) ** 2)
                r_squared = 1 - (ss_res / ss_tot)
                print(f"R-squared: {r_squared:.4f}")
                
                # Plot fitted curve
                x_fit = np.linspace(min_level, max_level, 100)
                y_fit = power_law(x_fit, a, b)
                plt.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Q = {a:.2f} * H^{b:.2f}, R² = {r_squared:.4f}')
                
                # Store results
                results[name] = {
                    'a': a,
                    'b': b,
                    'r_squared': r_squared,
                    'min_level': min_level,
                    'max_level': max_level,
                    'min_discharge': min_discharge,
                    'max_discharge': max_discharge,
                    'sample_size': len(fit_data)
                }
            else:
                print(f"Not enough valid data points for curve fitting")
        except Exception as e:
            print(f"Error fitting curve: {e}")
        
        plt.legend()
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(os.path.join(output_dir, f"{name}_height_discharge_relationship.png"))
        plt.close()
        
        # Create a more detailed plot with log-log scale
        plt.figure(figsize=(12, 8))
        plt.scatter(valid_data[level_col], valid_data[discharge_col], alpha=0.5, s=10)
        plt.title(f"{name} River: Height vs Discharge Relationship (Log-Log Scale)")
        plt.xlabel("River Height (m)")
        plt.ylabel("Discharge (ML/day)")
        plt.grid(True, alpha=0.3)
        
        # Add log scales
        plt.xscale('log')
        plt.yscale('log')
        
        # Plot fitted curve if available
        if name in results:
            a, b = results[name]['a'], results[name]['b']
            x_fit = np.linspace(min_level, max_level, 100)
            y_fit = power_law(x_fit, a, b)
            plt.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Q = {a:.2f} * H^{b:.2f}, R² = {results[name]["r_squared"]:.4f}')
        
        plt.legend()
        plt.tight_layout()
        
        # Save the log-log plot
        plt.savefig(os.path.join(output_dir, f"{name}_height_discharge_loglog.png"))
        plt.close()
    
    # Create a summary table
    if results:
        summary_data = []
        for name, params in results.items():
            summary_data.append({
                'Tributary': name,
                'a_coefficient': params['a'],
                'b_exponent': params['b'],
                'R_squared': params['r_squared'],
                'Min_Level(m)': params['min_level'],
                'Max_Level(m)': params['max_level'],
                'Min_Discharge(ML/day)': params['min_discharge'],
                'Max_Discharge(ML/day)': params['max_discharge'],
                'Sample_Size': params['sample_size']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(os.path.join(output_dir, "discharge_relationship_summary.csv"), index=False)
        
        print("\nSummary of discharge relationships:")
        print(summary_df.to_string())
    
    return results

def main():
    """Main function to run the analysis"""
    print("=== Discharge-Height Relationship Analysis ===")
    
    # Analyze the data
    csv_file = os.path.join("output", "synthetic_brisbane_port_gauge.csv")
    results = analyze_discharge_relationship(csv_file)
    
    print("\nAnalysis complete. Results saved to analysis_output/")

if __name__ == "__main__":
    main()
