from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import os

def get_recall_curve_data(model_path, data_yaml):
    model = YOLO(model_path)
    # Run validation in a temporary directory to avoid cluttering main runs
    results = model.val(data=data_yaml, plots=False, save=False, verbose=False)
    
    # In Ultralytics YOLOv8, the metrics object contains the values
    # The recall curve data is found in results.curves_results
    # It stores [precision, recall, f1, confidence] for each class and mean at [0]
    
    # However, a more reliable way if internal API changes is to use the results.box
    # Ultralytics validation logic stores curve data in results.box.px and results.box.curves
    # px is Confidence thresholds (typically 0 to 1)
    
    metrics = results.box
    # Confidence thresholds
    confidence = np.linspace(0, 1, 1000)
    
    # results.box.curves['R'] contains the recall values at these thresholds
    # It's a numpy array [n_classes + 1, 1000]
    # index 0 is the 'all' classes mean
    
    if hasattr(metrics, 'curves') and 'R' in metrics.curves:
        recall_all = metrics.curves['R'][0]
        return confidence, recall_all
    else:
        # Fallback if structure is different
        print(f"Warning: Could not find curve data for {model_path}")
        return None, None

plt.figure(figsize=(10, 8))

# Process Baseline
print("Validating Baseline model...")
conf1, rec1 = get_recall_curve_data('d:/yolo_review/yolov8_custom3/weights/best.pt', 'd:/yolo_review/custom_data.yaml')
if conf1 is not None:
    plt.plot(conf1, rec1, color='blue', linewidth=3, label='YOLOv8 Baseline (all classes)')

# Process BiFPN
print("Validating BiFPN model...")
conf2, rec2 = get_recall_curve_data('d:/yolo_review/yolov8n_bifpn_stage3/weights/best.pt', 'd:/yolo_review/custom_data.yaml')
if conf2 is not None:
    plt.plot(conf2, rec2, color='red', linewidth=3, label='YOLOv8 + BiFPN (all classes)')

plt.xlabel('Confidence')
plt.ylabel('Recall')
plt.title('Recall-Confidence Curve Comparison')
plt.legend()
plt.grid(True)
plt.xlim(0, 1)
plt.ylim(0, 1)

output_path = 'd:/yolo_review/combined_recall_curve.png'
plt.savefig(output_path, dpi=300)
plt.close()

print(f"Successfully generated combined curve at {output_path}")
