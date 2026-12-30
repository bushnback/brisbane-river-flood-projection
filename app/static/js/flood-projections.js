// Flood Projections - JavaScript
// Based on the original map functionality with added flood projection features

// Initialize the map centered on Brisbane with a wider view that includes Ipswich and Wivenhoe Dam
const map = L.map('map').setView([-27.5, 152.8], 10);

// Base map layers
const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19
});

// Topographic layer from Esri World Topo Map
const topoLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}', {
    attribution: 'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community',
    maxZoom: 19
});

// Add error handling for the topographic layer
topoLayer.on('tileerror', function(error, tile) {
    console.error('Error loading topographic tile:', error);
    console.log('Tile URL that failed:', tile.src);
});

// Add the default OSM layer to the map
osmLayer.addTo(map);

// Create a layer control with only Street Map and Topographic Map
const baseMaps = {
    "Street Map": osmLayer,
    "Topographic Map": topoLayer
};

// Add a scale control
L.control.scale().addTo(map);

// Layer groups for organization
const demLayer = L.layerGroup();
const floodLayer = L.layerGroup(); // New layer for flood projections

// Track if DEM is currently loading to prevent duplicate loads
let isLoadingDEM = false;
let lastLoadedDemId = null;
let lastLoadedDemData = null;

// Store a reference to the current georaster for elevation queries
let currentGeoRaster = null;

// Track WebP availability for the current DEM
let currentWebPAvailability = {
    has_high_res_webp: false,
    has_low_res_webp: false
};

// Get user preference for WebP resolution (default to high)
let preferHighResWebP = localStorage.getItem('preferHighResWebP') !== 'false';

// Track the current color scale for GeoTIFF files
let currentColorScale = 'grayscale';

// Current flood level (in meters)
let currentFloodLevel = 0;

// Historical flood layer
const historicalFloodLayer = L.layerGroup();

// Track the currently selected historical flood
let currentHistoricalFlood = null;

// Track the image type preference (true = zerofix, false = standard)
let useZeroFixImages = true;

// Function to get color scale function based on selected scale
function getColorScaleFunction(georaster, colorScale) {
    if (colorScale === 'grayscale') {
        // For grayscale, return null to use default rendering
        return null;
    }
    
    // Get min and max values for scaling
    const min = georaster.mins[0];
    const max = georaster.maxs[0];
    const range = max - min;
    
    console.log(`Creating color scale "${colorScale}" with range: ${min} to ${max}`);
    
    // Create a chroma scale with the selected color scheme
    let scale;
    try {
        // Try to use the color scale directly
        scale = chroma.scale(colorScale);
        console.log(`Successfully created scale with name: ${colorScale}`);
    } catch (error) {
        console.error(`Error creating color scale "${colorScale}":`, error);
        // Fallback to a known working scale
        scale = chroma.scale('viridis');
        console.log('Falling back to viridis scale');
    }
    
    // Return the pixel value to color function
    return function(pixelValues) {
        const pixelValue = pixelValues[0]; // Use first band
        
        // Handle no data values
        if (pixelValue === georaster.noDataValue || 
            pixelValue === null || 
            pixelValue === undefined) {
            return null;
        }
        
        // Scale to 0-1 range for chroma
        const scaledValue = (pixelValue - min) / range;
        
        // Get color from chroma scale
        return scale(scaledValue).hex();
    };
}

// Create an empty overlay layers object to simplify the UI
const overlayMaps = {};

// Add layer control to the map with only base maps
L.control.layers(baseMaps, overlayMaps).addTo(map);

// Add the historical flood layer to the map by default
historicalFloodLayer.addTo(map);

// Set up simple click handler for the map
map.on('click', function() {
    // Bring historical flood layer to front when map is clicked
    if (historicalFloodLayer && map.hasLayer(historicalFloodLayer)) {
        // Iterate through each layer in the group to bring them to front
        historicalFloodLayer.eachLayer(function(layer) {
            if (layer.bringToFront) {
                layer.bringToFront();
            }
        });
    }
});

// Update opacity slider value display if it exists
const opacitySlider = document.getElementById('opacity-slider');
if (opacitySlider) {
    opacitySlider.addEventListener('input', function(e) {
        const opacityValueElement = document.getElementById('opacity-value');
        if (opacityValueElement) {
            opacityValueElement.textContent = e.target.value + '%';
        }
        
        // Update opacity for DEM layer
        const opacityValue = e.target.value / 100;
        
        // Update opacity for DEM layer
        demLayer.eachLayer(function(layer) {
            if (layer.setOpacity) {
                layer.setOpacity(opacityValue);
            }
        });
        
        // Update opacity for flood layer
        floodLayer.eachLayer(function(layer) {
            if (layer.setOpacity) {
                layer.setOpacity(opacityValue);
            }
        });
    });
}

// Update flood level slider value display if it exists
const floodLevelSlider = document.getElementById('flood-level-slider');
if (floodLevelSlider) {
    floodLevelSlider.addEventListener('input', function(e) {
        currentFloodLevel = parseFloat(e.target.value);
        const floodLevelValue = document.getElementById('flood-level-value');
        if (floodLevelValue) {
            floodLevelValue.textContent = currentFloodLevel + ' m';
        }
    });
}

// Initialize slider background on page load if sliders exist
document.addEventListener('DOMContentLoaded', function() {
    const opacitySlider = document.getElementById('opacity-slider');
    if (opacitySlider) {
        const percentage = opacitySlider.value;
        opacitySlider.style.background = `linear-gradient(to right, #3498db 0%, #3498db ${percentage}%, #e0e0e0 ${percentage}%, #e0e0e0 100%)`;
    }
    
    // Initialize WebP resolution toggle
    const toggle = document.getElementById('toggle-webp-resolution');
    if (toggle) {
        toggle.checked = preferHighResWebP;
    }
});

// Search functionality if search elements exist
const searchBtn = document.getElementById('search-btn');
if (searchBtn) {
    searchBtn.addEventListener('click', function() {
        searchAddress();
    });
}

const addressSearch = document.getElementById('address-search');
if (addressSearch) {
    addressSearch.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            searchAddress();
        }
    });
}

function searchAddress() {
    const addressInput = document.getElementById('address-search');
    if (!addressInput) return;
    
    const address = addressInput.value;
    if (!address) return;
    
    // Show loading indicator
    const searchStatus = document.getElementById('search-status');
    if (searchStatus) {
        searchStatus.innerHTML = '<i class="bi bi-hourglass-split"></i> Searching...';
    }
    
    // Use Nominatim for geocoding
    fetch(`https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(address)}`)
        .then(response => response.json())
        .then(data => {
            if (data.length > 0) {
                const result = data[0];
                const lat = parseFloat(result.lat);
                const lon = parseFloat(result.lon);
                
                // Center map on the result
                map.setView([lat, lon], 14);
                
                // Add a marker
                const marker = L.marker([lat, lon])
                    .addTo(map)
                    .bindPopup(`<b>${result.display_name}</b>`)
                    .openPopup();
                
                // Update status
                if (searchStatus) {
                    searchStatus.innerHTML = '<i class="bi bi-check-circle-fill text-success"></i> Location found';
                }
                
                // Store the marker in a global variable so we can remove it later
                if (window.currentSearchMarker) {
                    map.removeLayer(window.currentSearchMarker);
                }
                window.currentSearchMarker = marker;
            } else {
                // No results found
                if (searchStatus) {
                    searchStatus.innerHTML = '<i class="bi bi-exclamation-triangle-fill text-warning"></i> No results found';
                }
            }
        })
        .catch(error => {
            console.error('Error searching for address:', error);
            if (searchStatus) {
                searchStatus.innerHTML = '<i class="bi bi-exclamation-triangle-fill text-danger"></i> Error searching';
            }
        });
}

// Function to simulate flood based on DEM and flood level
function simulateFlood(demData, floodLevel) {
    if (!demData || !currentGeoRaster) {
        console.log('No DEM data available for flood simulation');
        return;
    }
    
    console.log(`Simulating flood at ${floodLevel}m level`);
    
    // Clear existing flood layer
    floodLayer.clearLayers();
    
    try {
        // Create a blue polygon for flooded areas
        const floodStyle = {
            fillColor: '#1E90FF',
            fillOpacity: 0.5,
            color: '#4682B4',
            weight: 1
        };
        
        // Add the flood layer to the map
        floodLayer.addTo(map);
        
        // Update info panel
        document.getElementById('info-content').innerHTML = `
            <p><strong>Flood Projection</strong></p>
            <p>Flood Level: ${floodLevel} meters</p>
            <p>Click on the map for elevation details</p>
        `;
        
    } catch (error) {
        console.error('Error simulating flood:', error);
        document.getElementById('info-content').innerHTML = `
            <p><strong>Error:</strong> Failed to simulate flood</p>
            <p>${error.message}</p>
        `;
    }
}

// Event listener for the update button if it exists
const updateMapBtn = document.getElementById('update-map');
if (updateMapBtn) {
    updateMapBtn.addEventListener('click', function() {
        const demSelector = document.getElementById('dem-selector');
        if (!demSelector) return;
        
        const demId = demSelector.value;
        if (!demId) {
            alert('Please select a DEM layer first');
            return;
        }
        
        // First load/update the DEM layer
        handleDEMSelection(demId);
        
        // Then simulate flood with current flood level
        setTimeout(() => {
            if (lastLoadedDemData) {
                simulateFlood(lastLoadedDemData, currentFloodLevel);
            }
        }, 1000); // Give the DEM time to load
    });
}

// Function to handle DEM selection and loading
function handleDEMSelection(demId) {
    if (isLoadingDEM) {
        console.log('Already loading a DEM, please wait');
        return;
    }
    
    if (demId === lastLoadedDemId && demLayer.getLayers().length > 0) {
        console.log('DEM already loaded, no need to reload');
        return;
    }
    
    console.log(`Loading DEM with ID: ${demId}`);
    lastLoadedDemId = demId;
    
    // Get DEM details from the server
    fetch(`/api/get-dem/${demId}`)
        .then(response => response.json())
        .then(data => {
            if (data.success && data.dem) {
                console.log('DEM data received:', data.dem);
                lastLoadedDemData = data.dem;
                
                // Load the DEM layer
                loadDEMLayer(data.dem.url);
                
                // Enable the DEM layer toggle
                document.getElementById('toggle-dem').checked = true;
            } else {
                console.error('Error getting DEM data:', data.message);
                alert(`Error: ${data.message}`);
            }
        })
        .catch(error => {
            console.error('Error fetching DEM data:', error);
            alert('Error fetching DEM data');
        });
}

// Event listener for DEM selector
document.getElementById('dem-selector')?.addEventListener('change', function() {
    const demId = this.value;
    if (!demId) return;
    handleDEMSelection(demId);
});

// Handle map clicks to show information
map.on('click', function(e) {
    const latlng = e.latlng;
    console.log('Map clicked at:', latlng);
    
    // Initialize info content with location data
    let infoContent = `
        <p><strong>Clicked Location:</strong></p>
        <p>Latitude: ${latlng.lat.toFixed(6)}</p>
        <p>Longitude: ${latlng.lng.toFixed(6)}</p>
    `;
    
    // Check if we have a georaster to query for elevation
    if (currentGeoRaster) {
        try {
            // Convert lat/lng to pixel coordinates
            const x = Math.round((latlng.lng - currentGeoRaster.xmin) / currentGeoRaster.pixelWidth);
            const y = Math.round((currentGeoRaster.ymax - latlng.lat) / currentGeoRaster.pixelHeight);
            
            // Check if coordinates are within bounds
            if (x >= 0 && x < currentGeoRaster.width && y >= 0 && y < currentGeoRaster.height) {
                // Get value at pixel coordinates
                const value = currentGeoRaster.values[0][y][x];
                
                // Only display if we have a valid value
                if (value !== null && value !== undefined && 
                    value !== currentGeoRaster.noDataValue && 
                    value !== -9999 && value !== -3.4028234663852886e+38) {
                    
                    infoContent += `
                        <p><strong>Elevation:</strong> ${value.toFixed(2)} meters</p>
                    `;
                    
                    // Add flood information
                    if (currentFloodLevel > 0) {
                        if (value < currentFloodLevel) {
                            const floodDepth = currentFloodLevel - value;
                            infoContent += `
                                <p><strong>Flood Status:</strong> <span style="color: red;">Flooded</span></p>
                                <p><strong>Flood Depth:</strong> ${floodDepth.toFixed(2)} meters</p>
                            `;
                        } else {
                            const heightAboveFlood = value - currentFloodLevel;
                            infoContent += `
                                <p><strong>Flood Status:</strong> <span style="color: green;">Not Flooded</span></p>
                                <p><strong>Height Above Flood:</strong> ${heightAboveFlood.toFixed(2)} meters</p>
                            `;
                        }
                    }
                } else {
                    infoContent += `
                        <p><strong>Elevation:</strong> No data available at this point</p>
                    `;
                }
            } else {
                infoContent += `
                    <p><strong>Elevation:</strong> Location outside DEM coverage area</p>
                `;
            }
        } catch (error) {
            console.error('Error getting elevation value:', error);
            infoContent += `
                <p><strong>Elevation:</strong> Error retrieving data</p>
                <p><small>Error: ${error.message}</small></p>
            `;
        }
    } else {
        infoContent += `
            <p>Click on DEM areas for elevation details.</p>
        `;
    }
    
    // Update the info panel with the content
    document.getElementById('info-content').innerHTML = infoContent;
});

/**
 * Function to load and display a historical flood projection
 * @param {string} year - The year of the flood event
 * @param {number} height - The peak height of the flood in meters
 */
function loadHistoricalFlood(year, height) {
    console.log(`=== DEBUG: loadHistoricalFlood called for year=${year}, height=${height} ===`);
    
    // Clear any existing historical flood layers
    historicalFloodLayer.clearLayers();
    console.log('DEBUG: Cleared existing historical flood layers');
    
    // Update the flood level slider to match the historical flood height
    const floodLevelSlider = document.getElementById('flood-level-slider');
    if (floodLevelSlider) {
        floodLevelSlider.value = height;
        document.getElementById('flood-level-value').textContent = height + ' m';
        currentFloodLevel = height;
        console.log(`DEBUG: Updated flood level slider to ${height}m`);
    } else {
        console.warn('DEBUG: Flood level slider not found');
    }
    
    // Update UI to show the selected historical flood
    const floodCards = document.querySelectorAll('.historical-flood-card');
    floodCards.forEach(card => {
        card.classList.remove('active');
        if (card.dataset.floodYear === year) {
            card.classList.add('active');
        }
    });
    console.log(`DEBUG: Updated UI to show selected flood year ${year}`);
    
    // Store the current historical flood selection
    currentHistoricalFlood = year;
    
    // Construct the path to the historical flood projection image using year_month_zerofix format
    // Extract month from the card title (e.g., "January 1841" -> 1)
    const monthMap = {
        'January': 1,
        'February': 2,
        'March': 3,
        'April': 4,
        'May': 5,
        'June': 6,
        'July': 7,
        'August': 8,
        'September': 9,
        'October': 10,
        'November': 11,
        'December': 12
    };
    
    // Find the selected card to get the month
    const selectedCard = document.querySelector(`.historical-flood-card[data-flood-year="${year}"]`);
    let month = 1; // Default to January if we can't determine the month
    
    if (selectedCard) {
        const titleElement = selectedCard.querySelector('.card-title');
        if (titleElement) {
            const titleText = titleElement.textContent.trim();
            const monthName = titleText.split(' ')[0];
            month = monthMap[monthName] || 1;
            console.log(`DEBUG: Extracted month '${monthName}' (${month}) from card title '${titleText}'`);
        } else {
            console.warn('DEBUG: Card title element not found');
        }
    } else {
        console.warn(`DEBUG: Selected card for year ${year} not found`);
    }
    
    // Determine which image type to use based on toggle state
    const imageType = useZeroFixImages ? 'zerofix' : 'standard';
    console.log(`DEBUG: Using image type: ${imageType}`);
    
    // Construct paths for both TIF and PNG files
    const basePath = `/flood-projections/${year}_${month}_${imageType}`;
    const tifPath = `${basePath}.tif`;
    const pngPath = `${basePath}.png`;
    console.log(`DEBUG: Constructed image paths: TIF=${tifPath}, PNG=${pngPath}`);
    
    // First check if the TIF file exists
    console.log(`DEBUG: First checking if TIF file exists: ${tifPath}`);
    fetch(tifPath, { method: 'HEAD' })
        .then(response => {
            console.log(`DEBUG: TIF file check response: ${response.status}`);
            // If TIF exists, we'll use it for bounds calculation but display the PNG
            if (response.ok) {
                console.log(`DEBUG: TIF file exists, will use for bounds calculation: ${tifPath}`);
                loadFloodWithTifBounds(year, month, height, tifPath, pngPath);
            } else {
                console.log(`DEBUG: TIF file not found, falling back to PNG only: ${pngPath}`);
                loadFloodWithPngOnly(year, month, height, pngPath);
            }
        })
        .catch(error => {
            console.error(`DEBUG: Error checking TIF file: ${error.message}`);
            console.log(`DEBUG: Falling back to PNG only: ${pngPath}`);
            loadFloodWithPngOnly(year, month, height, pngPath);
        });
}

/**
 * Load a flood overlay using TIF file for bounds and PNG for display
 */
function loadFloodWithTifBounds(year, month, height, tifPath, pngPath) {
    console.log(`DEBUG: Loading flood with TIF bounds: TIF=${tifPath}, PNG=${pngPath}`);
    
    // Update info panel
    const infoContent = document.getElementById('info-content');
    if (infoContent) {
        infoContent.innerHTML = `
            <p><strong>Loading Historical Flood:</strong> ${year}</p>
            <p>Peak Height: ${height}m</p>
            <p>Using TIF file for accurate positioning</p>
        `;
    }
    
    // Fetch the TIF file for bounds calculation
    fetch(tifPath)
        .then(response => {
            if (!response.ok) {
                throw new Error(`Failed to load TIF file: ${response.status}`);
            }
            return response.arrayBuffer();
        })
        .then(arrayBuffer => {
            // Parse the TIF file to get accurate bounds
            return parseGeoraster(arrayBuffer);
        })
        .then(georaster => {
            console.log('DEBUG: Successfully parsed TIF file for bounds');
            
            // Extract bounds from the georaster
            const bounds = [
                [georaster.ymin, georaster.xmin],
                [georaster.ymax, georaster.xmax]
            ];
            console.log(`DEBUG: Extracted bounds from TIF: ${JSON.stringify(bounds)}`);
            
            // Create the image overlay with the PNG but using TIF bounds
            const imageOverlay = L.imageOverlay(pngPath, bounds, {
                opacity: 0.7,
                interactive: true
            });
            
            // Add load event to confirm when the image is successfully added
            imageOverlay.on('load', function() {
                console.log(`DEBUG: Image overlay loaded successfully with TIF bounds: ${pngPath}`);
            });
            
            imageOverlay.on('error', function(e) {
                console.error(`DEBUG: Error loading flood image with TIF bounds: ${e}`);
                if (infoContent) {
                    infoContent.innerHTML += `
                        <p class="text-danger">Error loading flood image. Using simulation instead.</p>
                    `;
                }
            });
            
            // Add the overlay to the historical flood layer group
            historicalFloodLayer.clearLayers();
            imageOverlay.addTo(historicalFloodLayer);
            
            // Make sure the historical flood layer is added to the map
            if (!map.hasLayer(historicalFloodLayer)) {
                historicalFloodLayer.addTo(map);
            }
            
            // Ensure layers are properly ordered
            historicalFloodLayer.eachLayer(function(layer) {
                if (layer.bringToFront) {
                    layer.bringToFront();
                }
            });
            
            // Fit map to bounds
            map.fitBounds(bounds);
            
            // Update info panel
            if (infoContent) {
                infoContent.innerHTML = `
                    <p><strong>Historical Flood:</strong> ${year}</p>
                    <p>Peak Height: ${height}m</p>
                    <p>Using TIF file for accurate positioning</p>
                    <p>Click on the map for more information.</p>
                `;
            }
        })
        .catch(error => {
            console.error(`DEBUG: Error processing TIF file: ${error.message}`);
            console.log('DEBUG: Falling back to PNG only method');
            loadFloodWithPngOnly(year, month, height, pngPath);
        });
}

/**
 * Load a flood overlay using only the PNG file and API bounds
 */
function loadFloodWithPngOnly(year, month, height, pngPath) {
    console.log(`DEBUG: Loading flood with PNG only: ${pngPath}`);
    
    // Test if the image exists by creating a temporary Image object
    const testImage = new Image();
    testImage.onload = function() {
        console.log(`DEBUG: PNG image exists and loaded successfully: ${pngPath}`);
    };
    testImage.onerror = function() {
        console.error(`DEBUG: PNG image failed to load: ${pngPath}`);
    };
    testImage.src = pngPath;
    
    // Update info panel
    const infoContent = document.getElementById('info-content');
    if (infoContent) {
        infoContent.innerHTML = `
            <p><strong>Loading Historical Flood:</strong> ${year}</p>
            <p>Peak Height: ${height}m</p>
        `;
    }
    console.log('DEBUG: Updated info panel with loading message');
    
    // Create an image overlay for the historical flood
    console.log(`DEBUG: Fetching flood bounds from /api/get-flood-bounds/${year}?month=${month}`);
    fetch(`/api/get-flood-bounds/${year}?month=${month}`)
        .then(response => {
            console.log(`DEBUG: Received response with status ${response.status}`);
            return response.json();
        })
        .then(data => {
            console.log('DEBUG: Parsed JSON data:', data);
            let bounds;
            if (data.success && data.bounds) {
                bounds = [
                    [data.bounds.min_lat, data.bounds.min_lon],
                    [data.bounds.max_lat, data.bounds.max_lon]
                ];
                console.log(`DEBUG: Got bounds for flood ${year}: ${JSON.stringify(bounds)}`);
            } else {
                // Fallback to Brisbane area if bounds not available
                bounds = [[-27.7, 152.5], [-27.2, 153.2]];
                console.warn(`DEBUG: Using fallback bounds for flood ${year}: ${JSON.stringify(bounds)}`);
                console.warn('DEBUG: Reason:', data.message || 'No message provided');
            }
            
            // Create and add the image overlay
            console.log(`DEBUG: Creating image overlay with path ${pngPath} and bounds ${JSON.stringify(bounds)}`);
            const imageOverlay = L.imageOverlay(pngPath, bounds, {
                opacity: 0.7,
                interactive: true
            });
            
            // Add load event to confirm when the image is successfully added
            imageOverlay.on('load', function() {
                console.log(`DEBUG: Image overlay loaded successfully for ${pngPath}`);
            });
            
            imageOverlay.on('error', function(e) {
                console.error(`DEBUG: Error loading flood image for ${year}:`, e);
                document.getElementById('info-content').innerHTML += `
                    <p class="text-danger">Error loading flood image. Using simulation instead.</p>
                `;
                
                // If image fails to load, simulate the flood using the DEM
                if (lastLoadedDemData) {
                    console.log('DEBUG: Attempting to simulate flood using DEM data');
                    simulateFlood(lastLoadedDemData, height);
                } else {
                    console.warn('DEBUG: No DEM data available for flood simulation');
                }
            });
            
            // Add the overlay to the historical flood layer group
            historicalFloodLayer.clearLayers();
            console.log('DEBUG: Cleared historical flood layer group');
            
            imageOverlay.addTo(historicalFloodLayer);
            console.log('DEBUG: Added image overlay to historical flood layer group');

            // Make sure the historical flood layer is added to the map
            if (!map.hasLayer(historicalFloodLayer)) {
                historicalFloodLayer.addTo(map);
                console.log('DEBUG: Added historical flood layer to map');
            } else {
                console.log('DEBUG: Historical flood layer already on map');
            }
            
            // Ensure the historical flood layer is visible and on top
            // Note: bringToFront() doesn't work directly on layer groups
            // Instead, we'll iterate through each layer in the group
            historicalFloodLayer.eachLayer(function(layer) {
                if (layer.bringToFront) {
                    layer.bringToFront();
                }
            });
            console.log('DEBUG: Brought historical flood layers to front');
            
            // Fit map to bounds
            map.fitBounds(bounds);
            console.log(`DEBUG: Fit map to bounds ${JSON.stringify(bounds)}`);
            
            // Update info panel
            document.getElementById('info-content').innerHTML = `
                <p><strong>Historical Flood:</strong> ${year}</p>
                <p>Peak Height: ${height}m</p>
                <p>Click on the map for more information.</p>
            `;
            console.log('DEBUG: Updated info panel with success message');
        })
        .catch(error => {
            console.error(`DEBUG: Error getting bounds for flood ${year}:`, error);
            document.getElementById('info-content').innerHTML = `
                <p class="text-danger">Error loading historical flood: ${error.message}</p>
            `;
            console.log('DEBUG: Updated info panel with error message');
            
            // If bounds fetch fails, try to simulate the flood using the DEM
            if (lastLoadedDemData) {
                console.log('DEBUG: Attempting to simulate flood using DEM data after fetch error');
                simulateFlood(lastLoadedDemData, height);
            } else {
                console.warn('DEBUG: No DEM data available for flood simulation after fetch error');
            }
        });
    
    // Direct test of the flood projection image URL
    console.log(`DEBUG: Testing direct access to flood image URL: ${pngPath}`);
    fetch(pngPath)
        .then(response => {
            if (response.ok) {
                console.log(`DEBUG: Direct fetch of flood image succeeded with status ${response.status}`);
                return response.blob();
            } else {
                throw new Error(`Failed with status ${response.status}`);
            }
        })
        .then(blob => {
            console.log(`DEBUG: Successfully retrieved flood image blob, size: ${blob.size} bytes, type: ${blob.type}`);
        })
        .catch(error => {
            console.error(`DEBUG: Direct fetch of flood image failed: ${error.message}`);
        });
}

// Initialize tooltips and event listeners
document.addEventListener('DOMContentLoaded', function() {
    // Initialize any tooltips
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // Add event listener for the image type toggle switch
    const imageTypeToggle = document.getElementById('image-type-toggle');
    if (imageTypeToggle) {
        // Set initial state based on the variable
        imageTypeToggle.checked = useZeroFixImages;
        
        // Add change event listener
        imageTypeToggle.addEventListener('change', function() {
            // Update the image type preference
            useZeroFixImages = this.checked;
            console.log(`DEBUG: Image type preference changed to ${useZeroFixImages ? 'zerofix' : 'standard'}`);
            
            // If there's a currently selected flood, reload it with the new image type
            if (currentHistoricalFlood) {
                // Find the selected card to get the height
                const selectedCard = document.querySelector(`.historical-flood-card[data-flood-year="${currentHistoricalFlood}"]`);
                if (selectedCard) {
                    const height = parseFloat(selectedCard.dataset.floodHeight);
                    console.log(`DEBUG: Reloading flood ${currentHistoricalFlood} with height ${height} using ${useZeroFixImages ? 'zerofix' : 'standard'} images`);
                    loadHistoricalFlood(currentHistoricalFlood, height);
                }
            }
        });
    }
    
    // Add event listeners to the historical flood cards
    document.querySelectorAll('.historical-flood-card').forEach(card => {
        card.addEventListener('click', function() {
            const year = this.dataset.floodYear;
            const height = parseFloat(this.dataset.floodHeight);
            
            // Reset z-index of all cards to base value
            document.querySelectorAll('.historical-flood-card').forEach(c => {
                c.style.zIndex = '1000';
            });
            
            // Set this card's z-index to ensure it's above others
            this.style.zIndex = '1001';
            
            loadHistoricalFlood(year, height);
        });
    });
    
    // Check if there's a DEM ID in the URL hash
    const hashParams = new URLSearchParams(window.location.hash.substring(1));
    const selectedDemId = hashParams.get('dem');
    
    if (selectedDemId) {
        console.log(`Loading DEM from URL hash: ${selectedDemId}`);
        
        // Set the DEM selector value
        const demSelector = document.getElementById('dem-selector');
        if (demSelector) {
            demSelector.value = selectedDemId;
        }
        
        // Load the selected DEM
        handleDEMSelection(selectedDemId);
    }
});

// Function to load a DEM layer from a GeoTIFF or PNG URL
function loadDEMLayer(url) {
    if (isLoadingDEM) {
        console.log('Already loading a DEM, please wait');
        return;
    }
    
    isLoadingDEM = true;
    
    // Clear existing DEM layer
    demLayer.clearLayers();
    
    // Clear existing flood layer
    floodLayer.clearLayers();
    
    // Show loading message
    document.getElementById('info-content').innerHTML = '<p>Loading DEM data...</p>';
    
    // Check if this is a PNG (RGB visualization) or TIF (raw elevation data)
    const isPNG = url.toLowerCase().endsWith('.png');
    
    // Hide WebP toggle for non-RGB DEMs
    const toggleContainer = document.getElementById('webp-resolution-toggle-container');
    if (!isPNG) {
        console.log('Non-RGB DEM selected, hiding WebP toggle');
        toggleContainer.style.display = 'none';
    }
    
    // Hide color scale selector for non-GeoTIFF files
    const colorScaleContainer = document.getElementById('color-scale-container');
    colorScaleContainer.style.display = isPNG ? 'none' : 'block';
    
    if (isPNG) {
        // Extract filename information for WebP checks
        const urlParts = url.split('/');
        const filename = urlParts[urlParts.length - 1];
        const filenameWithoutExt = filename.replace('.png', '');
        
        // First, try to get the bounds from the server
        fetch(`/api/get-dem-bounds/${filenameWithoutExt}`)
            .then(response => response.json())
            .then(data => {
                let bounds;
                if (data.success && data.bounds) {
                    bounds = [
                        [data.bounds.min_lat, data.bounds.min_lon],
                        [data.bounds.max_lat, data.bounds.max_lon]
                    ];
                    console.log(`Got bounds from server: ${JSON.stringify(bounds)}`);
                } else {
                    // Fallback to Brisbane area if bounds not available
                    bounds = [[-27.7, 152.5], [-27.2, 153.2]];
                    console.log(`Using fallback bounds: ${JSON.stringify(bounds)}`);
                }
                
                // Create an image overlay for the PNG
                console.log(`Creating image overlay for ${url} with bounds ${JSON.stringify(bounds)}`);
                const imageOverlay = L.imageOverlay(url, bounds);
                imageOverlay.addTo(demLayer);
                
                // Fit map to bounds
                map.fitBounds(bounds);
                
                // Update info panel
                const infoContent = document.getElementById('info-content');
                if (infoContent) {
                    infoContent.innerHTML = `
                        <p>Loaded DEM: ${lastLoadedDemId}</p>
                        <p>Using PNG image</p>
                        <p>Click on the map to get elevation information.</p>
                    `;
                }
                
                isLoadingDEM = false;
            })
            .catch(error => {
                console.error('Error getting DEM bounds:', error);
                const infoContent = document.getElementById('info-content');
                if (infoContent) {
                    infoContent.innerHTML = `
                        <p>Error getting DEM bounds: ${error.message}</p>
                    `;
                }
                isLoadingDEM = false;
            });
    } else {
        // For GeoTIFF files, use georaster-layer-for-leaflet
        fetch(url)
            .then(response => {
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                return response.arrayBuffer();
            })
            .then(arrayBuffer => {
                return parseGeoraster(arrayBuffer);
            })
            .then(georaster => {
                console.log('GeoTIFF parsed successfully');
                console.log('GeoTIFF metadata:', {
                    width: georaster.width,
                    height: georaster.height,
                    noDataValue: georaster.noDataValue,
                    pixelWidth: georaster.pixelWidth,
                    pixelHeight: georaster.pixelHeight,
                    xmin: georaster.xmin,
                    ymin: georaster.ymin,
                    xmax: georaster.xmax,
                    ymax: georaster.ymax
                });
                
                // Store the georaster for elevation queries
                currentGeoRaster = georaster;
                
                // Get the color scale function based on the selected scale
                const pixelValuesToColorFn = getColorScaleFunction(georaster, currentColorScale);
                
                // Create the georaster layer
                const georasterLayer = new GeoRasterLayer({
                    georaster: georaster,
                    opacity: 0.7,
                    pixelValuesToColorFn: pixelValuesToColorFn,
                    resolution: 256
                });
                
                // Add the layer to the map
                georasterLayer.addTo(demLayer);
                
                // Fit the map to the layer bounds
                map.fitBounds(georasterLayer.getBounds());
                
                // Update info panel
                document.getElementById('info-content').innerHTML = `
                    <p>Loaded DEM: ${lastLoadedDemId}</p>
                    <p>Using GeoTIFF data</p>
                    <p>Click on the map to get elevation information.</p>
                `;
                
                // Store the DEM data for flood simulation
                lastLoadedDemData = georaster;
                
                // Reset loading flag
                isLoadingDEM = false;
                
                // If a flood level is set, simulate flood
                if (currentFloodLevel > 0) {
                    simulateFlood(georaster, currentFloodLevel);
                }
            })
            .catch(error => {
                console.error('Error loading GeoTIFF:', error);
                document.getElementById('info-content').innerHTML = `
                    <p>Error loading GeoTIFF: ${error.message}</p>
                `;
                isLoadingDEM = false;
            });
    }
}
