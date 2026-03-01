# Weed Detection 4-Model Comparison

A web application to compare different YOLOv8 and YOLO11 architectures for weed detection side-by-side.

## Features
- **4-Model Comparison**: Baseline YOLOv8, BiFPN YOLOv8, Baseline YOLO11, and BiFPN YOLO11.
- **Light Interface**: Modern, clean UI for analyzing prediction results.
- **Flask Backend**: Handles image processing and model inference.
- **Interactive Frontend**: Easy image upload and metrics display.

## Setup
1. Install dependencies:
   ```bash
   pip install flask flask-cors ultralytics opencv-python
   ```
2. Place your model weights in the expected directories (see `app.py`).
3. Run the backend:
   ```bash
   python app.py
   ```
4. Open `index.html` in your browser.
