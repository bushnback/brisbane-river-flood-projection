import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import os
import time

# Import shared constants from data generator
from brisbane_river_core import FLOOD_LEVELS, HISTORICAL_FLOODS

def create_histogram_style_visualization(synthetic_data, output_folder="output"):
    """Create visualization similar to the BOM annual maximum chart"""
    print("\n=== Creating Historical-Style Visualization ===")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Find annual maximum values
    synthetic_data['Year'] = synthetic_data['Date'].dt.year
    annual_max = synthetic_data.groupby('Year')['WaterLevel'].max().reset_index()
    
    # Create bar plot similar to BOM chart
    plt.figure(figsize=(15, 6))
    
    # Plot bars for annual maximums
    plt.bar(annual_max['Year'], annual_max['WaterLevel'], width=1.0, color='blue')
    
    # Add flood level lines
    plt.axhline(y=FLOOD_LEVELS['Minor'], color='g', linestyle='-', label=f'Minor Flood ({FLOOD_LEVELS["Minor"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Moderate'], color='y', linestyle='-', label=f'Moderate Flood ({FLOOD_LEVELS["Moderate"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Major'], color='r', linestyle='-', label=f'Major Flood ({FLOOD_LEVELS["Major"]}m)')
    
    # Set y-axis to match the BOM chart scale (0-9m)
    plt.ylim(0, 9)
    
    # Add grid lines
    plt.grid(True, alpha=0.3)
    
    # Add labels and title
    plt.title('Brisbane R at City Gauge - Highest Annual Flood Peaks')
    plt.xlabel('Year')
    plt.ylabel('Gauge Height (m)')
    plt.legend()
    
    # Add text labels for Major, Moderate, Minor on right side
    plt.text(annual_max['Year'].max() + 2, FLOOD_LEVELS['Major'], 'Major', 
             va='center', ha='left', color='red')
    plt.text(annual_max['Year'].max() + 2, FLOOD_LEVELS['Moderate'], 'Moderate', 
             va='center', ha='left', color='y')
    plt.text(annual_max['Year'].max() + 2, FLOOD_LEVELS['Minor'], 'Minor', 
             va='center', ha='left', color='green')
    
    # Save figure
    plt.savefig(f"{output_folder}/annual_maximums_histogram.png", dpi=300)
    plt.close()
    
    return annual_max

def create_long_term_visualization(synthetic_data, output_folder="output"):
    """Create long-term river height visualization with flood levels"""
    print("Creating long-term river height visualization...")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Resample to monthly maximum for better visibility
    monthly_data = synthetic_data.copy()
    monthly_data['YearMonth'] = pd.to_datetime(monthly_data['Date']).dt.to_period('M')
    monthly_max = monthly_data.groupby('YearMonth').agg({'WaterLevel': 'max'}).reset_index()
    monthly_max['Date'] = monthly_max['YearMonth'].dt.to_timestamp()
    
    plt.figure(figsize=(15, 6))
    plt.plot(monthly_max['Date'], monthly_max['WaterLevel'], 'b-')
    
    # Add flood level lines
    plt.axhline(y=FLOOD_LEVELS['Minor'], color='g', linestyle='-', label=f'Minor Flood ({FLOOD_LEVELS["Minor"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Moderate'], color='y', linestyle='-', label=f'Moderate Flood ({FLOOD_LEVELS["Moderate"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Major'], color='r', linestyle='-', label=f'Major Flood ({FLOOD_LEVELS["Major"]}m)')
    
    plt.title('Brisbane River Heights (Monthly Maximum) 1840-Present')
    plt.xlabel('Year')
    plt.ylabel('Water Level (m)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Set y-axis to make the graph more readable
    plt.ylim(0, 10)
    
    plt.savefig(f"{output_folder}/long_term_river_heights.png", dpi=300)
    plt.close()

def create_flood_category_distribution(synthetic_data, output_folder="output"):
    """Create visualization of flood category distribution"""
    print("Creating flood category distribution chart...")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Get flood category distribution
    flood_counts = synthetic_data['FloodCategory'].value_counts()
    flood_pct = flood_counts / len(synthetic_data) * 100
    
    # Ensure all categories are present
    categories = ['No Flood', 'Minor', 'Moderate', 'Major']
    plot_data = pd.Series({cat: flood_pct.get(cat, 0) for cat in categories})
    
    plt.figure(figsize=(10, 6))
    colors = ['blue', 'green', 'yellow', 'red']
    plot_data.plot(kind='bar', color=colors)
    
    plt.title('Distribution of Flood Categories (1840-Present)')
    plt.xlabel('Flood Category')
    plt.ylabel('Percentage of Days (%)')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(plot_data):
        plt.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.savefig(f"{output_folder}/flood_category_distribution.png", dpi=300)
    plt.close()

def create_historical_flood_visualizations(synthetic_data, output_folder="output"):
    """Create detailed visualizations for key historical floods"""
    print("Creating detailed flood event visualizations...")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    major_floods = [
        ('1841-01-14', 'Highest Recorded Flood (1841)'),
        ('1893-02-06', 'Great Flood of 1893'),
        ('1974-01-29', 'Brisbane Flood of 1974'),
        ('2011-01-13', 'Brisbane Flood of 2011')  # Fixed date to match historical record
    ]
    
    for flood_date_str, flood_title in major_floods:
        flood_date = pd.to_datetime(flood_date_str)
        
        # Create a full-month visualization
        month_start = datetime(flood_date.year, flood_date.month, 1)
        if flood_date.month == 12:
            month_end = datetime(flood_date.year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = datetime(flood_date.year, flood_date.month + 1, 1) - timedelta(days=1)
        
        # Extract sample period
        sample = synthetic_data[(synthetic_data['Date'] >= month_start) & 
                              (synthetic_data['Date'] <= month_end)]
        
        if len(sample) > 0:
            # Create dual-axis plot
            fig, ax1 = plt.subplots(figsize=(15, 6))
            
            # Plot river height
            ax1.plot(sample['Date'], sample['WaterLevel'], 'b-', linewidth=2)
            ax1.set_xlabel('Date')
            ax1.set_ylabel('River Height (m)', color='b')
            ax1.tick_params(axis='y', labelcolor='b')
            
            # Add flood level lines
            ax1.axhline(y=FLOOD_LEVELS['Minor'], color='g', linestyle='-', label=f'Minor Flood ({FLOOD_LEVELS["Minor"]}m)')
            ax1.axhline(y=FLOOD_LEVELS['Moderate'], color='y', linestyle='-', label=f'Moderate Flood ({FLOOD_LEVELS["Moderate"]}m)')
            ax1.axhline(y=FLOOD_LEVELS['Major'], color='r', linestyle='-', label=f'Major Flood ({FLOOD_LEVELS["Major"]}m)')
            
            # Create second y-axis for rainfall
            ax2 = ax1.twinx()
            ax2.bar(sample['Date'], sample['Rainfall'], color='skyblue', alpha=0.6, width=1)
            ax2.set_ylabel('Rainfall (mm)', color='skyblue')
            ax2.tick_params(axis='y', labelcolor='skyblue')
            ax2.set_ylim(bottom=0, top=max(200, sample['Rainfall'].max() * 1.5))
            # Removed invert_yaxis() to keep rainfall bars pointing upward
            # This makes the relationship between rainfall and river height more clear
            
            plt.title(f'{flood_title}: {flood_date.strftime("%B %Y")}')
            ax1.legend(loc='upper right')
            plt.tight_layout()
            
            plt.savefig(f"{output_folder}/flood_event_{flood_date.strftime('%Y')}.png", dpi=300)
            plt.close()

def create_recent_data_visualization(synthetic_data, output_folder="output"):
    """Create visualization of recent data"""
    print("Creating recent data visualization...")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Extract the last 3 years
    end_date = synthetic_data['Date'].max()
    start_date = end_date - timedelta(days=365*3)
    
    recent_data = synthetic_data[(synthetic_data['Date'] >= start_date) & (synthetic_data['Date'] <= end_date)]
    
    plt.figure(figsize=(15, 6))
    plt.plot(recent_data['Date'], recent_data['WaterLevel'], 'b-')
    
    # Add flood level lines
    plt.axhline(y=FLOOD_LEVELS['Minor'], color='g', linestyle='-', label=f'Minor Flood ({FLOOD_LEVELS["Minor"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Moderate'], color='y', linestyle='-', label=f'Moderate Flood ({FLOOD_LEVELS["Moderate"]}m)')
    plt.axhline(y=FLOOD_LEVELS['Major'], color='r', linestyle='-', label=f'Major Flood ({FLOOD_LEVELS["Major"]}m)')
    
    plt.title('Recent Brisbane River Heights (3 Years)')
    plt.xlabel('Date')
    plt.ylabel('Water Level (m)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.savefig(f"{output_folder}/recent_river_heights.png", dpi=300)
    plt.close()

def create_rainfall_river_relationship_visualization(synthetic_data, output_folder="output"):
    """Create visualization to show the rainfall-river height relationship"""
    print("Creating rainfall-river height relationship visualization...")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Get a relevant period with both rainfall and river height
    # Look at 2016 data which should have both real rainfall and real gauge data
    sample_start = datetime(2016, 1, 1)
    sample_end = datetime(2016, 12, 31)
    
    sample_data = synthetic_data[(synthetic_data['Date'] >= sample_start) & 
                               (synthetic_data['Date'] <= sample_end)].copy()
    
    if len(sample_data) > 0 and 'Rainfall' in sample_data.columns:
        # Create a dual-axis plot showing the delay between rainfall and river height
        fig, ax1 = plt.subplots(figsize=(15, 6))
        
        # Plot river height
        ax1.plot(sample_data['Date'], sample_data['WaterLevel'], 'b-', linewidth=2, label='River Height')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('River Height (m)', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        
        # Create second y-axis for rainfall
        ax2 = ax1.twinx()
        ax2.bar(sample_data['Date'], sample_data['Rainfall'], color='skyblue', alpha=0.6, width=1, label='Rainfall')
        ax2.set_ylabel('Rainfall (mm)', color='skyblue')
        ax2.tick_params(axis='y', labelcolor='skyblue')
        ax2.set_ylim(bottom=0, top=max(50, sample_data['Rainfall'].max() * 1.2))
        # Removed invert_yaxis() to keep rainfall bars pointing upward
        # This makes the relationship between rainfall and river height more clear
        
        # Add a title and grid
        plt.title('Rainfall and River Height Relationship (2016)')
        ax1.grid(True, alpha=0.3)
        
        # Create a combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.tight_layout()
        plt.savefig(f"{output_folder}/rainfall_river_relationship.png", dpi=300)
        plt.close()

def main():
    print("======================================================")
    print("  Brisbane River Visualization Generator")
    print("======================================================")
    
    # Record start time
    start_time = time.time()
    
    # Load the synthetic data
    output_dir = "output"
    input_file = os.path.join(output_dir, "brisbane_river_synthetic_data.csv")
    
    try:
        synthetic_data = pd.read_csv(input_file, parse_dates=['Date'])
        print(f"Loaded data covering {synthetic_data['Date'].min().strftime('%Y-%m-%d')} to {synthetic_data['Date'].max().strftime('%Y-%m-%d')}")
        
        # Create all visualizations
        create_histogram_style_visualization(synthetic_data, output_dir)
        create_long_term_visualization(synthetic_data, output_dir)
        create_flood_category_distribution(synthetic_data, output_dir)
        create_historical_flood_visualizations(synthetic_data, output_dir)
        create_recent_data_visualization(synthetic_data, output_dir)
        create_rainfall_river_relationship_visualization(synthetic_data, output_dir)
        
        # Report total runtime
        total_time = time.time() - start_time
        print(f"\nTotal runtime: {total_time:.2f} seconds")
        print(f"\nAll visualizations saved to the '{output_dir}' directory.")
    
    except FileNotFoundError:
        print(f"Error: Could not find input file {input_file}")
        print("Please run the data generator script first to create the dataset.")

if __name__ == "__main__":
    main()