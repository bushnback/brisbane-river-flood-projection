/**
 * Projection Manager - Handles flood projection uploads and management
 * Part of the Brisbane Flood Visualization project
 */

document.addEventListener('DOMContentLoaded', function() {
    // Only initialize if we're on the settings page with the projection tab
    if (!document.getElementById('projection-settings')) {
        return;
    }
    
    console.log('Initializing Projection Manager...');
    
    // DOM Elements
    const createProjectionForm = document.getElementById('create-projection-form');
    const demList = document.getElementById('dem-list');
    const floodYear = document.getElementById('flood-year');
    const floodMonth = document.getElementById('flood-month');
    const floodHeight = document.getElementById('flood-height');
    const methodStandard = document.getElementById('method-standard');
    const methodZerofix = document.getElementById('method-zerofix');
    const generateButton = document.getElementById('generate-projection-btn');
    const processingIndicator = document.getElementById('processing-indicator');
    const projectionsContainer = document.getElementById('projections-container');
    const refreshButton = document.getElementById('refresh-projections-btn');
    
    // Event Listeners
    // Load DEM files automatically when the page loads
    loadDemFiles();
    
    if (createProjectionForm) {
        createProjectionForm.addEventListener('submit', handleProjectionGeneration);
    }
    
    if (refreshButton) {
        refreshButton.addEventListener('click', loadProjections);
    }
    
    // Initialize the projections list
    loadProjections();
    
    // Load DEM files if specific DEM option is selected
    if (demSource && demSource.value === 'specific_dem') {
        loadDemFiles();
    }
    
    /**
     * Load DEM files from the server
     */
    function loadDemFiles() {
        if (!demList) return;
        
        demList.innerHTML = '<div class="text-center text-muted py-3"><i class="bi bi-info-circle"></i> Loading DEM files...</div>';
        
        fetch('/api/list-dem-files')
            .then(response => response.json())
            .then(data => {
                if (data.success && data.files.length > 0) {
                    demList.innerHTML = '';
                    data.files.forEach(file => {
                        const demItem = document.createElement('div');
                        demItem.className = 'dem-item';
                        demItem.dataset.path = file.path;
                        demItem.textContent = file.name;
                        demItem.addEventListener('click', function() {
                            // Remove selected class from all items
                            document.querySelectorAll('.dem-item').forEach(item => {
                                item.classList.remove('selected');
                            });
                            // Add selected class to clicked item
                            this.classList.add('selected');
                        });
                        demList.appendChild(demItem);
                    });
                } else {
                    demList.innerHTML = '<div class="text-center text-muted py-3"><i class="bi bi-exclamation-triangle"></i> No DEM files found</div>';
                }
            })
            .catch(error => {
                console.error('Error loading DEM files:', error);
                demList.innerHTML = '<div class="text-center text-danger py-3"><i class="bi bi-exclamation-triangle"></i> Error loading DEM files</div>';
            });
    }
    
    /**
     * Handle projection generation form submission
     * @param {Event} e - Form submit event
     */
    function handleProjectionGeneration(e) {
        e.preventDefault();
        
        // Validate form
        if (!floodYear.value) {
            showAlert('danger', 'Please enter a flood event year');
            floodYear.focus();
            return;
        }
        
        if (!floodHeight.value) {
            showAlert('danger', 'Please enter a peak flood height');
            floodHeight.focus();
            return;
        }
        
        // Get form values
        const floodMonthValue = floodMonth.value;
        const floodYearValue = floodYear.value;
        const floodHeightValue = floodHeight.value;
        const methodValue = methodStandard.checked ? 'standard' : 'zerofix';
        
        // Get selected DEM file
        const selectedDem = document.querySelector('.dem-item.selected');
        if (!selectedDem) {
            showAlert('danger', 'Please select a DEM file');
            return;
        }
        const selectedDemPath = selectedDem.dataset.path;
        
        // Show processing indicator
        processingIndicator.style.display = 'block';
        generateButton.disabled = true;
        
        // Prepare data for API call
        const formData = {
            year: floodYearValue,
            month: floodMonthValue,
            height: floodHeightValue,
            method: methodValue,
            dem_source: 'specific_dem',  // Always using specific DEM now
            dem_path: selectedDemPath
            // Water color is now handled by the backend with default values
        };
        
        // Send API request
        fetch('/api/generate-projection', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        })
        .then(response => response.json())
        .then(data => {
            // Hide processing indicator
            processingIndicator.style.display = 'none';
            generateButton.disabled = false;
            
            if (data.success) {
                // Show success message
                showAlert('success', data.message);
                
                // Reload projections list
                loadProjections();
            } else {
                // Show error message
                showAlert('danger', data.message);
            }
        })
        .catch(error => {
            console.error('Error generating projection:', error);
            processingIndicator.style.display = 'none';
            generateButton.disabled = false;
            
            // Show error message
            showAlert('danger', 'An error occurred while generating the projection.');
        });
    }
    
    /**
     * Load the list of available projections
     */
    function loadProjections() {
        if (!projectionsContainer) {
            console.error('Projections container not found!');
            return;
        }
        
        // Show loading state
        projectionsContainer.innerHTML = `
            <div class="text-center py-4">
                <div class="spinner-border text-primary" role="status">
                    <span class="visually-hidden">Loading...</span>
                </div>
                <p class="mt-2">Loading projections...</p>
            </div>
        `;
        
        // Fetch projections from the server
        fetch('/api/list-projections')
            .then(response => response.json())
            .then(data => {
                if (data.success && data.projections && data.projections.length > 0) {
                    renderProjections(data.projections);
                } else {
                    projectionsContainer.innerHTML = `
                        <div class="text-center py-4">
                            <i class="bi bi-info-circle"></i>
                            <p>No projections found. Create a new projection to get started.</p>
                        </div>
                    `;
                }
            })
            .catch(error => {
                console.error('Error loading projections:', error);
                projectionsContainer.innerHTML = `
                    <div class="text-center text-danger py-4">
                        <i class="bi bi-exclamation-triangle"></i>
                        <p>Error loading projections.</p>
                    </div>
                `;
            });
    }
    
    /**
     * Render the list of projections
     * @param {Array} projections - List of projection objects
     */
    function renderProjections(projections) {
        if (!projections || projections.length === 0) {
            projectionsContainer.innerHTML = `
                <div class="text-center py-4">
                    <i class="bi bi-info-circle"></i>
                    <p>No projections found. Create a new projection to get started.</p>
                </div>
            `;
            return;
        }
        
        // Sort projections by year (descending) and height (descending)
        projections.sort((a, b) => {
            if (a.year !== b.year) {
                return b.year - a.year;
            }
            return b.height - a.height;
        });
        
        let html = '<div class="projection-list row">';
        
        projections.forEach(projection => {
            const monthNames = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
            const monthName = monthNames[parseInt(projection.month) - 1] || 'Unknown';
            
            html += `
                <div class="col-md-6 col-lg-4 mb-3">
                    <div class="card h-100">
                        <div class="card-header bg-primary text-white">
                            <h5 class="mb-0">${projection.year} Flood (${projection.height}m)</h5>
                        </div>
                        <div class="card-body">
                            <p><strong>Method:</strong> ${projection.method}</p>
                            <p><strong>Files:</strong> ${projection.files ? projection.files.join(', ') : 'N/A'}</p>
                        </div>
                        <div class="card-footer d-flex justify-content-between">
                            <button class="btn btn-sm btn-outline-primary view-btn" data-projection-id="${projection.id}">
                                <i class="bi bi-eye"></i> View
                            </button>
                            <button class="btn btn-sm btn-outline-danger delete-btn" data-projection-id="${projection.id}">
                                <i class="bi bi-trash"></i> Delete
                            </button>
                        </div>
                    </div>
                </div>
            `;
        });
        
        html += '</div>';
        projectionsContainer.innerHTML = html;
        
        // Add event listeners for view and delete buttons
        document.querySelectorAll('.view-btn').forEach(button => {
            button.addEventListener('click', function() {
                const projectionId = this.dataset.projectionId;
                window.location.href = `/flood-projections?projection=${projectionId}`;
            });
        });
        
        document.querySelectorAll('.delete-btn').forEach(button => {
            button.addEventListener('click', handleDeleteProjection);
        });
    }
    
    /**
     * Handle delete projection button click
     * @param {Event} e - Click event
     */
    function handleDeleteProjection(e) {
        const projectionId = e.currentTarget.dataset.projectionId;
        
        if (confirm('Are you sure you want to delete this projection? This action cannot be undone.')) {
            fetch(`/api/delete-projection/${projectionId}`, {
                method: 'DELETE'
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    showAlert('success', 'Projection deleted successfully!');
                    loadProjections();
                } else {
                    showAlert('danger', `Error: ${data.message}`);
                }
            })
            .catch(error => {
                console.error('Error deleting projection:', error);
                showAlert('danger', 'An error occurred while deleting the projection.');
            });
        }
    }
    
    /**
     * Show an alert message
     * @param {string} type - Alert type (success, danger, warning, info)
     * @param {string} message - Alert message
     */
    function showAlert(type, message) {
        const alertContainer = document.getElementById('alert-container');
        
        if (!alertContainer) {
            console.error('Alert container not found!');
            return;
        }
        
        const alertElement = document.createElement('div');
        alertElement.className = `alert alert-${type} alert-dismissible fade show`;
        alertElement.setAttribute('role', 'alert');
        
        alertElement.innerHTML = `
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
        `;
        
        alertContainer.appendChild(alertElement);
        
        // Auto-dismiss after 5 seconds
        setTimeout(() => {
            const dismissButton = alertElement.querySelector('.btn-close');
            if (dismissButton) {
                dismissButton.click();
            }
        }, 5000);
    }
});
