from flask import Flask, render_template, jsonify, request, redirect, url_for, flash, send_from_directory, send_file
import os
import json
import logging
import sys
import shutil
import time
import glob
import re
import subprocess

# Add the project root to the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Configure logging
# Set up file logging
log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
os.makedirs(log_dir, exist_ok=True)

# Initialize the logger
logger = logging.getLogger(__name__)

# Set up basic logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'app.log')),
        logging.StreamHandler()
    ]
)

# Import the DEM handlers
try:
    from src.pipeline.wcs_geotiff_handler import fetch_geotiff_dem
    from src.pipeline.wms_rgb_handler import fetch_rgb_dem
    
    # Import DEM metadata functions
    try:
        from app.dem_metadata import get_available_dems, get_dem_bounds
        logger.info("Successfully imported DEM metadata functions")
    except ImportError as e:
        logger.warning(f"Could not import DEM metadata functions: {e}")
    
    # Import DEM operations functions
    try:
        from app.dem_operations import fetch_dem, fetch_dem_api, delete_dem, check_dem_status, rename_dem
        logger.info("Successfully imported DEM operations functions")
    except ImportError as e:
        logger.warning(f"Could not import DEM operations functions: {e}")
except ImportError as e:
    logger.warning(f"Could not import DEM handlers: {e}")

# Initialize Flask app
app = Flask(__name__)
# For session management. Set FLASK_SECRET_KEY to keep sessions after a restart.
app.secret_key = os.environ.get('FLASK_SECRET_KEY') or os.urandom(32)

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEM_DIR = os.path.join(BASE_DIR, 'data', 'geo')
FLOOD_PROJECTIONS_DIR = os.path.join(BASE_DIR, 'data', 'flood_projections')
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
WATER_LEVEL_MASK_SCRIPT = os.path.join(BASE_DIR, 'src', 'projections', 'water_level_mask.py')

# Create directories if they don't exist
os.makedirs(DEM_DIR, exist_ok=True)
os.makedirs(FLOOD_PROJECTIONS_DIR, exist_ok=True)

# Define DEM types and their corresponding REST URLs
DEM_TYPES = {
    'lidar_5m': {
        'name': '5m LiDAR DEM',
        'url': 'https://services.ga.gov.au/gis/rest/services/DEM_LiDAR_5m_2025/MapServer',
        'resolution': 5,
        'description': 'High-resolution 5m LiDAR-derived Digital Elevation Model covering Brisbane and surrounds.'
    },
    'national_1s': {
        'name': '1 Second National DEM',
        'url': 'https://services.ga.gov.au/gis/rest/services/DEM_SRTM_1Second_2024/MapServer',
        'resolution': 30,
        'description': 'National 1 Second (~30m) Digital Elevation Model derived from SRTM with hydrological enforcement.'
    }
}

# Routes
@app.route('/')
def index():
    """Render the main application page."""
    dems = get_available_dems()
    return render_template('index.html', dems=dems, now=int(time.time()))

@app.route('/settings')
def settings():
    """Render the settings page."""
    dems = get_available_dems()
    dem_types = DEM_TYPES
    return render_template('settings.html', dems=dems, dem_types=dem_types, now=int(time.time()))

@app.route('/api/get-dem/<dem_id>')
def get_dem(dem_id):
    """Get information about a specific DEM."""
    dems = get_available_dems()
    
    # Find the DEM with the specified ID
    dem = next((d for d in dems if d['id'] == dem_id), None)
    
    if dem:
        # Add URL to the DEM file for the frontend to access
        dem_filename = dem['name']
        dem['url'] = f'/dem/{dem_filename}'
        return jsonify({'success': True, 'dem': dem})
    else:
        return jsonify({'success': False, 'message': 'DEM not found'})

@app.route('/dem/<filename>')
def serve_dem(filename):
    """Serve a DEM file."""
    file_path = os.path.join(DEM_DIR, filename)
    if not os.path.exists(file_path):
        return jsonify({'error': 'File not found'}), 404
    
    # Determine content type based on file extension
    content_type = 'image/tiff'
    if filename.lower().endswith('.png'):
        content_type = 'image/png'
    elif filename.lower().endswith('.json'):
        content_type = 'application/json'
    elif filename.lower().endswith('.webp'):
        content_type = 'image/webp'
    
    return send_file(file_path, mimetype=content_type)

@app.route('/dem/<path:subpath>')
def serve_dem_subpath(subpath):
    """Serve a file from a subfolder within the DEM directory."""
    file_path = os.path.join(DEM_DIR, subpath)
    if not os.path.exists(file_path):
        logger.warning(f"File not found: {file_path}")
        return jsonify({'error': 'File not found'}), 404
    
    # Determine content type based on file extension
    content_type = 'application/octet-stream'  # Default content type
    
    if file_path.lower().endswith('.png'):
        content_type = 'image/png'
    elif file_path.lower().endswith('.tif') or file_path.lower().endswith('.tiff'):
        content_type = 'image/tiff'
    elif file_path.lower().endswith('.json'):
        content_type = 'application/json'
    elif file_path.lower().endswith('.webp'):
        content_type = 'image/webp'
    
    logger.info(f"Serving file: {file_path} with content type: {content_type}")
    return send_file(file_path, mimetype=content_type)

@app.route('/api/fetch-dem', methods=['POST'])
def fetch_dem_api_route():
    """Fetch a DEM based on the specified parameters."""
    try:
        # Get parameters from the request
        data = request.json
        return jsonify(fetch_dem_api(data))
    except Exception as e:
        logger.exception("Error in fetch_dem_api_route")
        return jsonify({'success': False, 'message': f'An unexpected error occurred: {str(e)}', 'status': 'error'})

@app.route('/api/delete-dem/<filename>', methods=['POST'])
def delete_dem_route(filename):
    """Delete a DEM file."""
    result = delete_dem(filename)
    return jsonify(result)

@app.route('/api/check-dem-status/<filename>')
def check_dem_status_route(filename):
    """Check the status of a DEM download."""
    result = check_dem_status(filename)
    return jsonify(result)

@app.route('/api/rename-dem', methods=['POST'])
def rename_dem_route():
    """Rename a DEM (update display name)."""
    try:
        data = request.json
        filename = data.get('filename')
        new_display_name = data.get('display_name')
        
        result = rename_dem(filename, new_display_name)
        return jsonify(result)
    except Exception as e:
        logger.exception("Error in rename_dem_route")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/list-dems')
def list_dems():
    """List all available DEMs."""
    dems = get_available_dems()
    return jsonify({'success': True, 'dems': dems})

@app.route('/api/log', methods=['POST'])
def log_client_message():
    """Log a message from the client."""
    try:
        log_data = request.json
        
        if not log_data or not isinstance(log_data, dict):
            return jsonify({'success': False, 'message': 'Invalid log data'})
        
        level = log_data.get('level', 'info').upper()
        message = log_data.get('message', 'No message provided')
        data = log_data.get('data')
        
        log_message = f"CLIENT LOG: {message}"
        if data:
            if isinstance(data, dict) or isinstance(data, list):
                data_str = json.dumps(data)
            else:
                data_str = str(data)
            log_message += f" | Data: {data_str}"
        
        if level == 'ERROR':
            logger.error(log_message)
        elif level == 'WARNING':
            logger.warning(log_message)
        elif level == 'DEBUG':
            logger.debug(log_message)
        else:  
            logger.info(log_message)
        
        client_log_file = os.path.join(log_dir, 'client_logs.json')
        
        client_logs = []
        if os.path.exists(client_log_file):
            try:
                with open(client_log_file, 'r') as f:
                    client_logs = json.load(f)
            except json.JSONDecodeError:
                client_logs = []
        
        log_data['server_timestamp'] = time.time()
        client_logs.append(log_data)
        
        if len(client_logs) > 1000:
            client_logs = client_logs[-1000:]
        
        with open(client_log_file, 'w') as f:
            json.dump(client_logs, f)
        
        return jsonify({'success': True})
    except Exception as e:
        logger.exception("Error logging client message")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/logs')
def get_logs():
    """Get client logs."""
    try:
        client_log_file = os.path.join(log_dir, 'client_logs.json')
        
        if not os.path.exists(client_log_file):
            return jsonify({'success': True, 'logs': []})
        
        with open(client_log_file, 'r') as f:
            logs = json.load(f)
        
        logs.reverse()
        
        return jsonify({'success': True, 'logs': logs})
    except Exception as e:
        logger.exception("Error retrieving logs")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/system-info')
def get_system_info():
    """Get system information to help with debugging."""
    try:
        import platform
        import psutil
        
        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'processor': platform.processor(),
            'memory': {
                'total': psutil.virtual_memory().total,
                'available': psutil.virtual_memory().available,
                'percent': psutil.virtual_memory().percent
            },
            'disk': {
                'total': psutil.disk_usage('/').total,
                'used': psutil.disk_usage('/').used,
                'free': psutil.disk_usage('/').free,
                'percent': psutil.disk_usage('/').percent
            }
        }
        
        open_files = []
        try:
            for proc in psutil.process_iter(['pid', 'name', 'open_files']):
                for file in proc.info.get('open_files') or []:
                    if DEM_DIR in file.path:
                        open_files.append({
                            'path': file.path,
                            'process_name': proc.info['name'],
                            'pid': proc.info['pid']
                        })
        except Exception as e:
            open_files = [f"Error getting open files: {str(e)}"]
        
        system_info['open_dem_files'] = open_files
        
        return jsonify({'success': True, 'system_info': system_info})
    except Exception as e:
        logger.exception("Error getting system info")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/logs/app')
def get_app_logs():
    """Get application logs."""
    try:
        log_file = os.path.join(log_dir, 'app.log')
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                logs = f.readlines()
            
            # Return all logs without filtering - let frontend handle filtering
            # Return only the last 1000 entries to avoid excessive payload size
            logs = logs[-1000:]
            return jsonify({'success': True, 'logs': logs})
        else:
            return jsonify({'success': False, 'message': 'Log file not found'})
    except Exception as e:
        logger.exception(f"Error retrieving app logs")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/logs/clear', methods=['POST'])
def clear_logs():
    """Clear application logs."""
    try:
        log_file = os.path.join(log_dir, 'app.log')
        if os.path.exists(log_file):
            # Open the file in write mode to clear its contents
            with open(log_file, 'w') as f:
                f.write('')
            logger.info("Log file cleared")
            return jsonify({'success': True, 'message': 'Logs cleared successfully'})
        else:
            return jsonify({'success': False, 'message': 'Log file not found'})
    except Exception as e:
        logger.exception(f"Error clearing logs")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/logs/dem')
def get_dem_logs():
    """Get DEM-specific logs."""
    try:
        log_file = os.path.join(log_dir, 'app.log')
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                all_logs = f.readlines()
            
            dem_logs = [log for log in all_logs if any(term in log.lower() for term in 
                       ['dem', 'fetch', 'download', 'chunk', 'geotiff', 'export', 'service'])]
            
            dem_logs = dem_logs[-1000:]
            return jsonify({'success': True, 'logs': dem_logs})
        else:
            return jsonify({'success': False, 'message': 'Log file not found'})
    except Exception as e:
        logger.exception(f"Error retrieving DEM logs")
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/logs/filter/status', methods=['GET'])
def get_log_filtering_status():
    """Get the current status of log filtering."""
    return jsonify({
        'success': True,
        'filter_status': False
    })

@app.route('/logs')
def view_logs():
    """Render the logs viewer page."""
    return render_template('logs.html')

@app.route('/river-height-prediction')
def river_height_prediction_page():
    """Render the river height prediction page."""
    return render_template('river_height_prediction.html', now=int(time.time()))

@app.route('/mockups/river-height-prediction')
def river_height_prediction():
    """Render the river height prediction mockup page."""
    return render_template('river_height_prediction_mock.html', now=int(time.time()))

@app.route('/mockups/flood-prediction')
def flood_prediction():
    """Render the flood prediction mockup page."""
    return render_template('flood_prediction_mock.html', now=int(time.time()))

@app.route('/flood-projections')
def flood_projections():
    """Render the flood projections page."""
    dems = get_available_dems()
    return render_template('flood_projections.html', dems=dems, now=int(time.time()))

@app.route('/projection-manager')
def projection_manager():
    """Render the projection manager page."""
    dems = get_available_dems()
    dem_types = DEM_TYPES
    # Use the settings.html template but activate the projection tab
    return render_template('settings.html', dems=dems, dem_types=dem_types, now=int(time.time()), active_tab='projection')

@app.route('/flood-projections/<path:filename>')
def serve_flood_projection(filename):
    """Serve flood projection images from the data/flood_projections directory."""
    flood_projections_dir = os.path.join(project_root, 'data', 'flood_projections')
    return send_from_directory(flood_projections_dir, filename)

@app.route('/api/get-flood-bounds/<year>')
def get_flood_bounds(year):
    """Get the bounds for a specific historical flood projection."""
    try:
        # Get the month from the request args, default to 1 (January)
        month = request.args.get('month', '1')
        
        # Construct the path to the flood projection PGW file
        flood_projections_dir = os.path.join(project_root, 'data', 'flood_projections')
        pgw_file = os.path.join(flood_projections_dir, f'{year}_{month}_zerofix.pgw')
        
        if not os.path.exists(pgw_file):
            # If the specific year's file doesn't exist, return a default bounds for Brisbane
            logger.warning(f"PGW file not found for flood year {year}, using default bounds")
            return jsonify({
                'success': True,
                'bounds': {
                    'min_lat': -27.7,
                    'min_lon': 152.5,
                    'max_lat': -27.2,
                    'max_lon': 153.2
                }
            })
        
        # Read the PGW file to get the world file parameters
        with open(pgw_file, 'r') as f:
            lines = f.readlines()
            pixel_width = float(lines[0].strip())  # x scale
            row_rotation = float(lines[1].strip())  # rotation term
            col_rotation = float(lines[2].strip())  # rotation term
            pixel_height = float(lines[3].strip())  # y scale (negative)
            top_left_x = float(lines[4].strip())  # top left x
            top_left_y = float(lines[5].strip())  # top left y
        
        # Get the PNG file to determine its dimensions
        png_file = os.path.join(flood_projections_dir, f'{year}_{month}_zerofix.png')
        if not os.path.exists(png_file):
            logger.warning(f"PNG file not found for flood year {year}")
            return jsonify({
                'success': False,
                'message': f"PNG file not found for flood year {year}"
            })
        
        from PIL import Image
        with Image.open(png_file) as img:
            width, height = img.size
        
        # Calculate the bounds
        min_lon = top_left_x
        max_lat = top_left_y
        max_lon = min_lon + (width * pixel_width)
        min_lat = max_lat + (height * pixel_height)  # pixel_height is negative
        
        return jsonify({
            'success': True,
            'bounds': {
                'min_lat': min_lat,
                'min_lon': min_lon,
                'max_lat': max_lat,
                'max_lon': max_lon
            }
        })
    except Exception as e:
        logger.exception(f"Error getting flood bounds for year {year}: {str(e)}")
        return jsonify({
            'success': False,
            'message': f"Error getting flood bounds: {str(e)}"
        })

@app.route('/api/get-dem-bounds/<dem_id>', methods=['GET'])
def get_dem_bounds_route(dem_id):
    """Get the bounds for a specific DEM file."""
    return get_dem_bounds(dem_id)

@app.route('/api/regenerate-webp/<filename>', methods=['POST'])
def regenerate_webp_route(filename):
    """Regenerate WebP tiles for an RGB visualization file."""
    try:
        # Check if the file exists
        file_path = os.path.join(DEM_DIR, filename)
        if not os.path.exists(file_path):
            return jsonify({'success': False, 'message': f'File {filename} not found'})
        
        # Import the WebP tile generation function
        from src.pipeline.wms_rgb_handler import generate_webp_tiles_background
        
        # Start WebP generation in a background thread
        import threading
        webp_thread = threading.Thread(
            target=generate_webp_tiles_background,
            args=(file_path,),
            daemon=True
        )
        webp_thread.start()
        
        logger.info(f"Started WebP tile regeneration for {filename}")
        return jsonify({
            'success': True, 
            'message': f'WebP tile generation started for {filename}'
        })
        
    except Exception as e:
        logger.exception(f"Error regenerating WebP tiles: {str(e)}")
        return jsonify({'success': False, 'message': str(e)})

# Projection Manager API Routes
@app.route('/api/list-dem-files')
def list_dem_files():
    """List all DEM files in the geo directory"""
    try:
        # Get all .tif files in the geo directory
        dem_files = glob.glob(os.path.join(DEM_DIR, "*.tif"))
        
        # Format the response
        files = []
        for file_path in dem_files:
            files.append({
                'name': os.path.basename(file_path),
                'path': file_path
            })
        
        return jsonify({
            'success': True,
            'files': files
        })
    except Exception as e:
        logger.error(f"Error listing DEM files: {str(e)}")
        return jsonify({
            'success': False,
            'message': f"Error listing DEM files: {str(e)}"
        })

@app.route('/api/list-projections')
def list_projections():
    """List all flood projections"""
    try:
        projections = {}
        
        # Find all TIF files in the flood projections directory
        tif_files = glob.glob(os.path.join(FLOOD_PROJECTIONS_DIR, '*.tif'))
        
        for file_path in tif_files:
            filename = os.path.basename(file_path)
            
            # Parse filename to get year, height, and method
            match = re.match(r'(\d+)_(\d+)_(\w+)\.tif', filename)
            if match:
                year, month, method = match.groups()
                projection_id = f"{year}_{month}_{method}"
                
                # Check for corresponding PNG and PGW files
                png_path = os.path.join(FLOOD_PROJECTIONS_DIR, f"{projection_id}.png")
                pgw_path = os.path.join(FLOOD_PROJECTIONS_DIR, f"{projection_id}.pgw")
                
                # Build list of files
                files = [filename]
                if os.path.exists(png_path):
                    files.append(f"{projection_id}.png")
                if os.path.exists(pgw_path):
                    files.append(f"{projection_id}.pgw")
                
                # Read the height from the height file if it exists
                height = ''
                height_file = os.path.join(FLOOD_PROJECTIONS_DIR, f"{projection_id}.height")
                if os.path.exists(height_file):
                    with open(height_file, 'r') as f:
                        height = f.read().strip()
                
                projections[projection_id] = {
                    'id': projection_id,
                    'year': year,
                    'month': month,
                    'height': height,
                    'method': method,
                    'files': files
                }
        
        # Convert dictionary to list
        projection_list = list(projections.values())
        
        # Sort by year (descending) and height (descending)
        projection_list.sort(key=lambda x: (int(x['year']), float(x['height'])), reverse=True)
        
        return jsonify({
            'success': True,
            'projections': projection_list
        })
    except Exception as e:
        logger.error(f"Error listing projections: {str(e)}")
        return jsonify({
            'success': False,
            'message': f"Error listing projections: {str(e)}"
        })

@app.route('/api/generate-projection', methods=['POST'])
def generate_projection():
    """Generate a new flood projection"""
    try:
        data = request.json
        
        # Get parameters
        year = data.get('year')
        month = data.get('month', '1')
        height = data.get('height')
        method = data.get('method', 'zerofix')
        dem_source = data.get('dem_source', 'latest')
        dem_path = data.get('dem_path')
        water_color_data = data.get('water_color', {'r': 0, 'g': 102, 'b': 255, 'a': 0.7})
        
        # Format water color
        water_color = f"{water_color_data.get('r', 0)},{water_color_data.get('g', 102)},{water_color_data.get('b', 255)},{int(float(water_color_data.get('a', 0.7)) * 255)}"
        
        # Validate parameters
        if not year or not height:
            return jsonify({
                'success': False,
                'message': "Missing required parameters: year and height"
            })
        
        # Build command
        cmd = ['python', WATER_LEVEL_MASK_SCRIPT]
        
        # Add parameters
        cmd.extend(['--year', str(year)])
        cmd.extend(['--month', str(month)])
        cmd.extend(['--height', str(height)])
        cmd.extend(['--water-color', water_color])
        cmd.extend(['--output-dir', FLOOD_PROJECTIONS_DIR])
        
        # Add processing method
        if method == 'zerofix':
            cmd.append('--zerofix')
        
        # Add DEM source
        if dem_source == 'specific_dem' and dem_path:
            cmd.extend(['--dem', dem_path])
        else:
            cmd.extend(['--geo-dir', DEM_DIR])
        
        # Run command
        logger.info(f"Running command: {' '.join(cmd)}")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        stdout, stderr = process.communicate()
        
        # Check if command was successful
        if process.returncode == 0:
            # Generate projection ID
            projection_id = f"{year}_{month}_{method}"
            
            # Save the height value to a file for future reference with 1 decimal place
            output_prefix = os.path.join(FLOOD_PROJECTIONS_DIR, f"{year}_{month}_{method}")
            with open(f"{output_prefix}.height", 'w') as f:
                f.write(f"{float(height):.1f}")
            
            return jsonify({
                'success': True,
                'message': f"Successfully generated projection for {year} with height {height}m",
                'projection_id': projection_id,
                'stdout': stdout,
                'stderr': stderr
            })
        else:
            logger.error(f"Error generating projection: {stderr}")
            return jsonify({
                'success': False,
                'message': f"Error generating projection: {stderr}",
                'stdout': stdout,
                'stderr': stderr
            })
    except Exception as e:
        logger.error(f"Error generating projection: {str(e)}")
        return jsonify({
            'success': False,
            'message': f"Error generating projection: {str(e)}"
        })

@app.route('/api/delete-projection/<projection_id>', methods=['DELETE'])
def delete_projection(projection_id):
    """Delete a flood projection"""
    try:
        # Validate projection ID format
        if not re.match(r'\d+_\d+_\w+', projection_id):
            return jsonify({
                'success': False,
                'message': "Invalid projection ID format"
            })
        
        # Find all files with this projection ID
        files_to_delete = glob.glob(os.path.join(FLOOD_PROJECTIONS_DIR, f"{projection_id}.*"))
        
        if not files_to_delete:
            return jsonify({
                'success': False,
                'message': f"No files found for projection {projection_id}"
            })
        
        # Delete all files
        for file_path in files_to_delete:
            os.remove(file_path)
        
        return jsonify({
            'success': True,
            'message': f"Successfully deleted projection {projection_id}",
            'deleted_files': [os.path.basename(f) for f in files_to_delete]
        })
    except Exception as e:
        logger.error(f"Error deleting projection: {str(e)}")
        return jsonify({
            'success': False,
            'message': f"Error deleting projection: {str(e)}"
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
