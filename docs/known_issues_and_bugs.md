# Known Issues and Bugs

This document tracks known issues, bugs, and their workarounds in the DEM Manager application. These issues are scheduled for future fixes but have documented workarounds for the time being.

## Map Rendering Issues

### PNG Files Rendered in Wrong Location When TIF File is Missing

**Issue Description:**  
When displaying PNG visualization files on the map, the application may render them in the wrong geographic location if the corresponding TIF file with the same base name is missing.

**Technical Details:**  
The `get_dem_bounds` function in `app/dem_metadata.py` attempts to determine the geographic bounds of DEM files in the following order:
1. First checks for a metadata JSON file
2. If that fails, it tries to get bounds from a TIF file using rasterio
3. If that fails, it tries to get bounds from a PNG's world file (.pgw)
4. As a last resort, it falls back to default Brisbane area bounds

When the TIF file is missing, the system should fall back to using the PNG's world file (.pgw), but there appears to be an issue with this fallback mechanism, causing the PNG to be positioned incorrectly on the map.

**Affected Files:**  
- `app/dem_metadata.py` - The `get_dem_bounds` function (lines ~228-341)
- Any PNG visualization files that don't have corresponding TIF files with the same base name

**Workaround:**  
Ensure that for every PNG visualization file, there is a corresponding TIF file with the same base name in the same directory. For example:
- `raw_lidar_5m_152p53_-27p725_153p354_-27p31_flood_7m.png`
- `raw_lidar_5m_152p53_-27p725_153p354_-27p31_flood_7m.tif`
- `raw_lidar_5m_152p53_-27p725_153p354_-27p31_flood_7m.pgw`

**Future Fix:**  
Improve the bounds determination logic in `get_dem_bounds` to better handle cases where the TIF file is missing but a valid PGW file exists. This may involve:
1. Adding more robust error handling
2. Improving the PGW file parsing logic
3. Adding more detailed logging to identify specific issues
4. Potentially modifying the priority order for bounds determination

**Priority:** Medium

**Reported:** 2025-05-07

---

*Note: This document will be updated as new issues are discovered and existing issues are resolved.*
