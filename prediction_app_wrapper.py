#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Wrapper for the River Height Prediction app
This script imports the Flask app from the original prediction_app.py
and runs it on port 5001 with the correct template path.
"""

import os
import sys

# Add the prediction app directory to the path
APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'Brisbane_River_Height_Prediction')
sys.path.insert(0, APP_DIR)

# Import the app from the original file
from prediction_app import app

if __name__ == '__main__':
    # Make sure Flask knows where to find the templates
    app.template_folder = os.path.join(APP_DIR, 'templates')
    
    # Run the app on port 5001
    app.run(debug=True, port=5001, use_reloader=False)
