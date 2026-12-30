#!/usr/bin/env python3
# -----------------------------------------------------
# Water Level Mask Generator
# -----------------------------------------------------
# This script generates flood projection masks from DEM files
# It supports both standard and zerofix processing methods
# -----------------------------------------------------

import os
import sys
import glob
import argparse
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Default settings
DEFAULT_GEO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "geo")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "flood_projections")
DEFAULT_WATER_COLOR = (0, 102, 255, 255)  # Blue color for flooded areas (R,G,B,A)

def write_world_file(transform, world_path):
    """
    Write a world file (.pgw) given a rasterio transform.
    Uses the upper-left corner coordinates of the upper-left pixel
    for compatibility with Leaflet.js.
    """
    A = transform.a  # pixel width
    D = transform.b  # row rotation (usually 0)
    B = transform.d  # column rotation (usually 0)
    E = transform.e  # negative pixel height
    
    # Use the upper-left corner coordinates directly without the half-pixel adjustment
    C = transform.c
    F = transform.f
    
    with open(world_path, 'w') as wf:
        wf.write(f"{A:.10f}\n")
        wf.write(f"{D:.10f}\n")
        wf.write(f"{B:.10f}\n")
        wf.write(f"{E:.10f}\n")
        wf.write(f"{C:.10f}\n")
        wf.write(f"{F:.10f}\n")

def process_dem(dem_file, river_height, year, month, output_dir, water_color=DEFAULT_WATER_COLOR, use_zerofix=False):
    """
    Process a DEM file to generate flood projection masks
    
    Parameters:
    -----------
    dem_file : str
        Path to the DEM file
    river_height : float
        Height in meters (or same units as the DEM)
    year : str
        Year of the flood event
    month : str
        Month of the flood event
    output_dir : str
        Directory to save output files
    water_color : tuple
        RGBA color for water (default: blue)
    use_zerofix : bool
        Whether to use the zerofix method
    """
    # Format the river height with 2 decimal places for display
    height_formatted = f"{river_height:.2f}"
    
    print(f"Processing DEM: {dem_file}")
    print(f"River height: {height_formatted}m")
    print(f"Flood event: {year}/{month}")
    print(f"Output directory: {output_dir}")
    print(f"Using {'zerofix' if use_zerofix else 'standard'} method")
    
    try:
        print(f"Loading DEM file: {dem_file}")
        # Load DEM as masked array
        with rasterio.open(dem_file) as src:
            dem = src.read(1, masked=True)
            transform = src.transform
            crs = src.crs
            meta = src.meta.copy()

        # Convert to data and mask arrays
        data = dem.data
        mask = np.ma.getmaskarray(dem)

        # Debug: print DEM metadata
        print("--- DEM Metadata ---")
        print(f"CRS: {crs}")
        print(f"Transform: {transform}")
        print(f"Width, Height: {data.shape[1]}, {data.shape[0]}")
        print(f"Data type: {data.dtype}")
        print(f"Masked pixels: {int(mask.sum()):,} / {mask.size:,}")
        print("--------------------")
        
        # Print full GeoTIFF metadata if using zerofix
        if use_zerofix:
            print("\n--- Full GeoTIFF Metadata ---")
            for key, value in meta.items():
                print(f"{key}: {value}")
            print("-----------------------------\n")

        # Create flood mask: True where flooded and valid
        flooded = (data <= river_height) & (~mask)

        # Compute statistics
        total_valid = int((~mask).sum())
        flooded_count = int(flooded.sum())
        pixel_area = abs(transform.a * transform.e)
        flooded_area = flooded_count * pixel_area
        pct = flooded_count / total_valid * 100 if total_valid > 0 else 0

        # Print stats
        print(f"Flood threshold: {river_height} m")
        print(f"Valid pixels : {total_valid:,}")
        print(f"Flooded pixels: {flooded_count:,}")
        print(f"Flooded area: {flooded_area:,.4f} map units²  ({pct:.2f}%)")

        # Define output filenames using the expected naming convention: YEAR_MONTH_TYPE.ext
        method = 'zerofix' if use_zerofix else 'standard'
        output_basename = f"{year}_{month}_{method}"
        output_path = os.path.join(output_dir, output_basename)
        
        print(f"Output basename: {output_basename}")
        print(f"Output path: {output_path}")
        
        tif_out = f"{output_path}.tif"
        png_out = f"{output_path}.png"
        pgw_out = f"{output_path}.pgw"
        height_out = f"{output_path}.height"
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Prepare GeoTIFF metadata
        mask_meta = meta.copy()
        mask_meta.update({
            "dtype": rasterio.uint8,
            "count": 1,
            "nodata": 255,
            "crs": crs,
            "transform": transform
        })

        # Build output array: 1 = flood, 0 = non-flood, 255 = nodata
        out_arr = np.full(data.shape, 255, dtype=np.uint8)
        out_arr[~mask] = 0
        out_arr[flooded] = 1

        # Save GeoTIFF mask
        try:
            with rasterio.open(tif_out, 'w', **mask_meta) as dst:
                dst.write(out_arr, 1)
            print(f"Wrote GeoTIFF mask: {tif_out}")
        except Exception as e:
            print(f"Error writing GeoTIFF mask: {str(e)}")

        # Create colormap: transparent for no flood, water color for flood
        rgba_norm = tuple(c/255. for c in water_color)
        cmap = ListedColormap([(0, 0, 0, 0), rgba_norm])

        # Plot PNG overlay 
        try:
            height, width = data.shape
            plt.figure(figsize=(10, 10))
            plt.imshow(flooded.astype(np.uint8), cmap=cmap, interpolation='none',
                    extent=(
                        transform.c,
                        transform.c + transform.a * width,
                        transform.f + transform.e * height,
                        transform.f
                    ))
            plt.axis('off')
            plt.savefig(png_out, bbox_inches='tight', pad_inches=0,
                        transparent=True, dpi=300)
            plt.close()
            print(f"Wrote transparent PNG: {png_out}")
        except Exception as e:
            print(f"Error creating PNG: {str(e)}")

        # Write world file (.pgw) without pixel-center offsets
        try:
            write_world_file(transform, pgw_out)
            print(f"Wrote world file: {pgw_out}")
        except Exception as e:
            print(f"Error writing world file: {str(e)}")
        
        # Write height value to a file with 1 decimal place precision
        try:
            with open(height_out, 'w') as f:
                f.write(f"{river_height:.1f}")
            print(f"Wrote height file: {height_out}")
        except Exception as e:
            print(f"Error writing height file: {str(e)}")
        
        # Debug: print the content of the world file
        try:
            with open(pgw_out, 'r') as wf:
                pgw_content = wf.read()
            print("\n--- Generated World File Content ---")
            print(pgw_content)
            print("----------------------------------")
        except Exception as e:
            print(f"Error reading world file: {str(e)}")
        
        return tif_out, png_out, pgw_out, height_out
    except Exception as e:
        print(f"Error processing DEM: {str(e)}")
        return None

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Generate flood projection masks from DEM files')
    parser.add_argument('--dem', type=str, help='DEM file to process')
    parser.add_argument('--height', type=float, required=True, help='River height in meters')
    parser.add_argument('--year', type=str, required=True, help='Year of the flood event')
    parser.add_argument('--month', type=str, default='1', help='Month of the flood event (default: 1)')
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUTPUT_DIR, help='Output directory')
    parser.add_argument('--geo-dir', type=str, default=DEFAULT_GEO_DIR, help='Directory containing DEM files')
    parser.add_argument('--water-color', type=str, default='0,102,255,255', help='Water color in R,G,B,A format (0-255)')
    parser.add_argument('--zerofix', action='store_true', help='Use zerofix method')
    
    args = parser.parse_args()
    
    # Format the height with 1 decimal place for display and calculations
    height_formatted = f"{args.height:.1f}"
    print(f"Using water height: {height_formatted}m")
    
    # Parse water color
    water_color = tuple(map(int, args.water_color.split(',')))
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")
    
    # Determine DEM file to process
    dem_file = args.dem
    if not dem_file:
        # Find the most recent DEM file in the geo directory
        tif_files = glob.glob(os.path.join(args.geo_dir, '*.tif'))
        if not tif_files:
            print(f"No .tif files found in {args.geo_dir}")
            return 1
        # Sort by modification time (newest first)
        tif_files.sort(key=os.path.getmtime, reverse=True)
        dem_file = tif_files[0]
        print(f"Using most recent DEM file: {dem_file}")
    
    # Process the DEM file
    result = process_dem(
        dem_file,
        float(height_formatted),  # Use the formatted height as a float
        args.year,
        args.month,
        args.output_dir,
        water_color,
        args.zerofix
    )
    
    if result:
        tif_out, png_out, pgw_out, height_out = result
        print("\nGenerated files:")
        print(f"- GeoTIFF: {tif_out}")
        print(f"- PNG: {png_out}")
        print(f"- World file: {pgw_out}")
        print(f"- Height file: {height_out}")
        return 0
    else:
        print("Failed to generate projection files.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
