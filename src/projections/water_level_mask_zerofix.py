# -----------------------------------------------------
# SET THESE VARIABLES BEFORE RUNNING THE SCRIPT
# -----------------------------------------------------
DEM_FILENAME = "input_files/raw_lidar_5m_152p53_-27p725_153p354_-27p31_fixed.tif"  # Name of your DEM file in the same folder
RIVER_HEIGHT = 3.0  # Height in meters (or same units as your DEM)
OUTPUT_FILENAME = None  # Leave as None to auto-generate, or set to a specific filename
WATER_COLOR = (0, 102, 255, 255)  # Blue color for flooded areas (R,G,B,A)
# -----------------------------------------------------

import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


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


def main():
    # Load DEM as masked array
    with rasterio.open(DEM_FILENAME) as src:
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
    
    # Print full GeoTIFF metadata
    print("\n--- Full GeoTIFF Metadata ---")
    for key, value in meta.items():
        print(f"{key}: {value}")
    print("-----------------------------\n")

    # Create flood mask: True where flooded and valid
    flooded = (data <= RIVER_HEIGHT) & (~mask)

    # Compute statistics
    total_valid = int((~mask).sum())
    flooded_count = int(flooded.sum())
    pixel_area = abs(transform.a * transform.e)
    flooded_area = flooded_count * pixel_area
    pct = flooded_count / total_valid * 100 if total_valid > 0 else 0

    # Print stats
    print(f"Flood threshold: {RIVER_HEIGHT} m")
    print(f"Valid pixels : {total_valid:,}")
    print(f"Flooded pixels: {flooded_count:,}")
    print(f"Flooded area: {flooded_area:,.4f} map units²  ({pct:.2f}%)")

    # Determine output prefix
    basename = os.path.splitext(os.path.basename(DEM_FILENAME))[0]
    prefix = os.path.splitext(OUTPUT_FILENAME)[0] if OUTPUT_FILENAME else f"{basename}_flood_{int(RIVER_HEIGHT)}m"

    tif_out = f"{prefix}.tif"
    png_out = f"{prefix}.png"
    pgw_out = f"{prefix}.pgw"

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
    with rasterio.open(tif_out, 'w', **mask_meta) as dst:
        dst.write(out_arr, 1)
    print(f"Wrote GeoTIFF mask: {tif_out}")

    # Create colormap: transparent for no flood, water color for flood
    rgba_norm = tuple(c/255. for c in WATER_COLOR)
    cmap = ListedColormap([(0, 0, 0, 0), rgba_norm])

    # Plot PNG overlay 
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

    # Write world file (.pgw) without pixel-center offsets
    write_world_file(transform, pgw_out)
    print(f"Wrote world file: {pgw_out}")
    
    # Debug: print the content of the world file
    with open(pgw_out, 'r') as wf:
        pgw_content = wf.read()
    print("\n--- Generated World File Content ---")
    print(pgw_content)
    print("----------------------------------")


if __name__ == "__main__":
    main()