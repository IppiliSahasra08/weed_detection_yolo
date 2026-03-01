import cv2
import numpy as np
import base64
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import io
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load both models
model1 = YOLO('d:/yolo_review/yolov8_custom3/weights/best.pt')
model2 = YOLO('d:/yolo_review/yolov8n_bifpn_stage3/weights/best.pt')
model3 = YOLO('d:/yolo_review/yolo11_backbone/best.pt')
model4 = YOLO('d:/yolo_review/yolo11_bifpn_backbone/best.pt')

def process_prediction(model, image_np):
    start_time = time.time()
    results = model.predict(image_np)
    end_time = time.time()
    
    inference_time = (end_time - start_time) * 1000 # in ms
    
    # Draw results on a copy of the image
    res_plotted = results[0].plot()
    
    # Convert plotted image to base64
    _, buffer = cv2.imencode('.jpg', res_plotted)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    # Extract metrics
    boxes = results[0].boxes
    detections = []
    for box in boxes:
        detections.append({
            'conf': float(box.conf[0]),
            'cls': int(box.cls[0]),
            'name': model.names[int(box.cls[0])]
        })
    
    return {
        'image': img_base64,
        'inference_time': f"{inference_time:.2f}ms",
        'detection_count': len(detections),
        'detections': detections
    }

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    
    # Convert to numpy array for CV2
    nparr = np.frombuffer(img_bytes, np.uint8)
    image_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Run predictions for all 4 models
    res1 = process_prediction(model1, image_np)
    res2 = process_prediction(model2, image_np)
    res3 = process_prediction(model3, image_np)
    res4 = process_prediction(model4, image_np)
    
    return jsonify({
        'model1': res1,
        'model2': res2,
        'model3': res3,
        'model4': res4
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
