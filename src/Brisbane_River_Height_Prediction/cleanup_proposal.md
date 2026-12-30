# Brisbane River Project: File Cleanup Proposal

## 1. Essential Core Files

These files form the backbone of the project and should be preserved:

### Data Generation Component
- **brisbane_river_generator.py** - Main orchestration script
- **brisbane_river_core.py** - Core hydrological modeling
- **brisbane_river_data_processor.py** - Tributary and dam data processing
- **brisbane_river_visualizations.py** - Creates visualizations
- **fill_tributary_data.py** - Fills missing tributary data

### Machine Learning Component
- **ml_scripts/preprocess_data.py** - Feature engineering
- **ml_scripts/linear_regression_model.py** - Linear regression implementation
- **ml_scripts/random_forest_model.py** - Random forest implementation
- **ml_scripts/xgboost_model.py** - XGBoost implementation
- **ml_scripts/model_evaluation.py** - Evaluation metrics
- **ml_scripts/run_ml_pipeline.py** - ML workflow orchestration
- **ml_scripts/save_models_for_inference.py** - Saves models for deployment
- **ml_scripts/run_experiments.py** - Experiment framework
- **ml_scripts/evaluate_flood_metrics.py** - Flood-specific evaluation

### Web Application
- **prediction_app.py** - Flask web app for predictions
- **templates/index.html** - Web interface

### Documentation
- All `.md` files in the root directory
- **inference/INFERENCE.md** - Inference documentation

## 2. Essential Data Files

These data files are referenced directly in the code:

- **data/Brisbane City Gauge -BNA8552015 to 2024.csv** - Main gauge data
- **data/IDCJAC0009_040214_1800_Data.csv** - Rainfall data
- **data/IDCJAC0009_040237_1800_Data.csv** - Rainfall data
- **data/143107A Bremer River at Walloon 1961.csv** - Bremer River data
- **data/143210B - Lockyer Creek at Rifle Range Road form 1988.csv** - Lockyer Creek data
- **data/Savages Crossing River Monitorting 1958.csv** - Savages Crossing data
- **data/Wivenhoe.csv** - Wivenhoe Dam data
- **data/Ipswich_Area_Rainfall_Merged.csv** - Merged rainfall data (generated)
- **data/Wivenhoe_Area_Rainfall_Merged.csv** - Merged rainfall data (generated)

## 3. Essential Generated Files

These files are critical outputs that should be preserved:

### Inference Models
- **inference/linear_regression_model.pkl**
- **inference/random_forest_model.pkl**
- **inference/xgboost_model.json**
- **inference/scaler.pkl**
- **inference/feature_names.pkl**
- **inference/model_metadata.pkl**

### Output Data
- **output/brisbane_river_synthetic_data.csv** - Main synthetic dataset
- **output/brisbane_river_synthetic_data_reversed.csv** - Reversed dataset for ML

## 4. Files That Can Be Archived

These files are likely temporary or redundant and can be archived:

### Temporary Experiment Results
- **ml_scripts/experiment_results/experiment_results_progress.csv** - Intermediate results
- **ml_scripts/experiment_results/experiment_results_initial.csv** - Initial results
- **ml_scripts/experiment_results/experiment_results_intermediate.csv** - Intermediate results
- Most files in **ml_scripts/experiment_results/** except the final results and recommendations

### Cached and Intermediate Data
- **ml_scripts/processed_data/cv_folds/** - Cross-validation folds (regenerated as needed)
- **ml_scripts/processed_data/X_normalized.npy** - Normalized features (can be regenerated)
- **ml_scripts/__pycache__/** - Python cache files (automatically regenerated)
- **__pycache__/** - Python cache files (automatically regenerated)

### Duplicate Outputs
- **output/brisbane_river_synthetic_data_filled.csv** - Filled version (can be regenerated)
- Any duplicate model files in **ml_scripts/model_results/** that also exist in **inference/**

### Old Experiment Results
- Files in **ml_scripts/flood_evaluation_results/** from previous runs
- Files in **ml_scripts/flood_metrics/** from previous runs
- Files in **ml_scripts/full_dataset_evaluation/** from previous runs

## 5. Cleanup Strategy

Based on my analysis, I recommend this phased approach:

### Phase 1: Create Archive Structure
1. Create an "archive" directory in the project root
2. Create subdirectories matching the original structure:
   - archive/ml_scripts/processed_data
   - archive/ml_scripts/experiment_results
   - archive/ml_scripts/model_results
   - archive/output

### Phase 2: Move Files to Archive
1. Move all files from **ml_scripts/processed_data/cv_folds/** to archive
2. Move all files from **ml_scripts/experiment_results/** except:
   - experiment_results_final.csv
   - model_recommendation.txt
   - flood_metrics_summary.csv
3. Move all **__pycache__/** directories to archive
4. Move duplicate output files to archive

### Phase 3: Clean Up Generated Files
1. Remove all **.pyc** files (Python bytecode)
2. Remove any temporary files with extensions like **.bak**, **.old**, **.tmp**
3. Remove any files with "backup" or "temp" in their names

### Phase 4: Test Core Functionality
1. Run the data generation component to verify it still works
2. Run a small subset of experiments to verify ML pipeline still works
3. Run the prediction app to verify inference still works

## 6. Implementation Recommendation

I recommend creating a Python script that implements this cleanup strategy with these features:
1. Identifies files based on the categorization above
2. Creates the archive structure
3. Moves files to archive rather than deleting them
4. Logs all actions taken
5. Has a "dry run" mode to preview changes before executing them

## 7. Potential Cleanup Script

Here's a sketch of what the cleanup script could look like:

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Brisbane River Project Cleanup Script

This script implements the cleanup strategy outlined in cleanup_proposal.md.
It identifies files for archiving, creates an archive structure, and moves
files to the archive rather than deleting them.

Usage:
    python cleanup_project.py [--dry-run] [--verbose]

Options:
    --dry-run   Preview changes without executing them
    --verbose   Show detailed information about each file processed
"""

import os
import shutil
import argparse
import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cleanup_log.txt'),
        logging.StreamHandler()
    ]
)

def create_archive_structure(project_root, dry_run=False):
    """Create the archive directory structure"""
    archive_root = os.path.join(project_root, "archive")
    
    # Define subdirectories to create
    subdirs = [
        "ml_scripts/processed_data",
        "ml_scripts/experiment_results",
        "ml_scripts/model_results",
        "ml_scripts/flood_evaluation_results",
        "ml_scripts/flood_metrics",
        "ml_scripts/full_dataset_evaluation",
        "output"
    ]
    
    if dry_run:
        logging.info("DRY RUN: Would create archive directory: %s", archive_root)
        for subdir in subdirs:
            logging.info("DRY RUN: Would create archive subdirectory: %s", os.path.join(archive_root, subdir))
        return archive_root
    
    # Create archive root if it doesn't exist
    if not os.path.exists(archive_root):
        os.makedirs(archive_root)
        logging.info("Created archive directory: %s", archive_root)
    
    # Create subdirectories
    for subdir in subdirs:
        full_path = os.path.join(archive_root, subdir)
        if not os.path.exists(full_path):
            os.makedirs(full_path)
            logging.info("Created archive subdirectory: %s", full_path)
    
    return archive_root

def should_archive_file(file_path):
    """Determine if a file should be archived based on its path and name"""
    # Always archive __pycache__ directories
    if "__pycache__" in file_path:
        return True
    
    # Archive Python bytecode files
    if file_path.endswith(".pyc"):
        return True
    
    # Archive temporary files
    if any(ext in file_path for ext in [".bak", ".old", ".tmp"]):
        return True
    
    # Archive files with "backup" or "temp" in their names
    basename = os.path.basename(file_path)
    if any(word in basename.lower() for word in ["backup", "temp"]):
        return True
    
    # Archive specific experiment result files
    if "ml_scripts/experiment_results" in file_path:
        # Keep only these specific files
        keep_files = [
            "experiment_results_final.csv",
            "model_recommendation.txt",
            "flood_metrics_summary.csv"
        ]
        if os.path.basename(file_path) not in keep_files:
            return True
    
    # Archive cross-validation folds
    if "ml_scripts/processed_data/cv_folds" in file_path:
        return True
    
    # Archive normalized features
    if file_path.endswith("X_normalized.npy"):
        return True
    
    # Archive duplicate output files
    if "output/brisbane_river_synthetic_data_filled.csv" in file_path:
        return True
    
    # Archive old experiment results
    if any(dir_name in file_path for dir_name in [
        "ml_scripts/flood_evaluation_results",
        "ml_scripts/flood_metrics",
        "ml_scripts/full_dataset_evaluation"
    ]):
        return True
    
    return False

def archive_files(project_root, archive_root, dry_run=False, verbose=False):
    """Move files to the archive directory"""
    files_archived = 0
    bytes_archived = 0
    
    for root, dirs, files in os.walk(project_root):
        # Skip the archive directory itself
        if "archive" in root.split(os.sep):
            continue
        
        # Process directories
        for dir_name in dirs:
            dir_path = os.path.join(root, dir_name)
            if dir_name == "__pycache__":
                rel_path = os.path.relpath(dir_path, project_root)
                archive_path = os.path.join(archive_root, rel_path)
                
                if dry_run:
                    logging.info("DRY RUN: Would archive directory: %s", rel_path)
                else:
                    if os.path.exists(archive_path):
                        shutil.rmtree(archive_path)
                    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
                    shutil.move(dir_path, archive_path)
                    logging.info("Archived directory: %s", rel_path)
        
        # Process files
        for file_name in files:
            file_path = os.path.join(root, file_name)
            if should_archive_file(file_path):
                rel_path = os.path.relpath(file_path, project_root)
                archive_path = os.path.join(archive_root, rel_path)
                
                # Get file size for statistics
                file_size = os.path.getsize(file_path)
                
                if dry_run:
                    if verbose:
                        logging.info("DRY RUN: Would archive file: %s (%d bytes)", rel_path, file_size)
                    files_archived += 1
                    bytes_archived += file_size
                else:
                    # Create directory structure in archive if needed
                    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
                    
                    # Move file to archive
                    shutil.move(file_path, archive_path)
                    
                    if verbose:
                        logging.info("Archived file: %s (%d bytes)", rel_path, file_size)
                    
                    files_archived += 1
                    bytes_archived += file_size
    
    return files_archived, bytes_archived

def main():
    parser = argparse.ArgumentParser(description="Brisbane River Project Cleanup Script")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without executing them")
    parser.add_argument("--verbose", action="store_true", help="Show detailed information about each file processed")
    args = parser.parse_args()
    
    # Get project root directory
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    logging.info("Starting Brisbane River Project cleanup")
    logging.info("Project root: %s", project_root)
    
    if args.dry_run:
        logging.info("Running in DRY RUN mode - no files will be moved")
    
    # Create archive structure
    archive_root = create_archive_structure(project_root, args.dry_run)
    
    # Archive files
    files_archived, bytes_archived = archive_files(
        project_root, archive_root, args.dry_run, args.verbose
    )
    
    # Log summary
    mb_archived = bytes_archived / (1024 * 1024)
    logging.info("Cleanup completed")
    logging.info("Files archived: %d", files_archived)
    logging.info("Data archived: %.2f MB", mb_archived)
    
    if args.dry_run:
        logging.info("This was a dry run - no files were actually moved")
        logging.info("Run without --dry-run to perform the actual cleanup")

if __name__ == "__main__":
    main()
```

This script would implement the cleanup strategy outlined above, with safeguards to prevent accidental deletion of important files.
