# 🌿 Weed Detection: Enhanced YOLO Architectures with DSG Backbone

**A Comparative Study of Feature Fusion (BiFPN) and Advanced Backbones (DSG) for Multi-Class Agricultural Weed Detection**

[![Paper Status](https://img.shields.io/badge/paper-under%20review-yellow)]()
[![Python](https://img.shields.io/badge/python-3.8+-blue)]()
[![Framework](https://img.shields.io/badge/YOLO-v8%20%7C%2011-green)]()

This repository accompanies our research paper *"Comparative Analysis of Enhanced YOLO Architectures with DSG Backbone for Multi-Class Weed Detection"* (currently under review). It contains an interactive web application for comparing four YOLO model variants side-by-side on real weed detection imagery, along with the full experimental results.

📊 **[View the full results presentation](#-full-presentation)**

---

## 📌 Overview

Weeds compete with crops for nutrients, light, and water, and manual identification across dense multi-species fields is slow and error-prone. This project systematically evaluates whether two popular architectural upgrades — a **DSG (Depthwise Separable Group convolution) backbone** and a **BiFPN (Bidirectional Feature Pyramid Network) neck** — actually improve YOLO-based weed detection on a challenging 15-class field dataset, or whether they add complexity without benefit.

We trained and evaluated **four configurations**:

| Model | Backbone | Neck |
|---|---|---|
| YOLOv8 (Baseline) | Standard | Standard (PANet) |
| YOLOv8 + BiFPN | Standard | BiFPN |
| YOLO11 + DSG | DSG | Standard |
| YOLO11 + DSG + BiFPN | DSG | BiFPN |

---

## 🏆 Key Results

| Configuration | mAP@0.5 | Optimal Confidence |
|---|---|---|
| YOLOv8 (Baseline) | 0.542 | 0.287 |
| YOLOv8 + BiFPN | 0.538 | 0.291 |
| YOLO11 + DSG + BiFPN | 0.556 | 0.298 |
| **YOLO11 + DSG** | **0.610** ★ | 0.312 |

![mAP@0.5 comparison across all four model configurations](readme_assets/04_map50_comparison_chart.png)
*mAP@0.5 comparison across all four model configurations*

**Findings:**
- **YOLO11 + DSG is the best-performing configuration**, delivering a **7.4% relative improvement** in mAP@0.5 over the YOLOv8 baseline, alongside a **~40% reduction in parameter count**.
- **BiFPN integration was consistently detrimental** in both YOLOv8 and YOLO11 variants — likely due to added overfitting risk on a dataset with highly visually similar classes.
- **Feature extraction quality (backbone) mattered more than feature fusion complexity (neck)** for this domain: *quality beats complexity*.

<details>
<summary><b>Precision-Recall trade-off (best two configurations)</b></summary>

| YOLOv8 + BiFPN (mAP@0.5: 0.560) | YOLO11 + DSG (mAP@0.5: 0.610 ★) |
|---|---|
| ![PR curve YOLOv8 + BiFPN](readme_assets/05_pr_curve_yolov8_bifpn.png) | ![PR curve YOLO11 + DSG](readme_assets/06_pr_curve_yolo11_dsg.png) |

YOLO11 + DSG shows the highest area under the curve, maintaining higher precision across nearly all recall levels — confirming its superior mAP.
</details>

<details>
<summary><b>Confusion matrices: error pattern analysis</b></summary>

| YOLOv8 Baseline | YOLO11 + DSG (Best ★) |
|---|---|
| ![Confusion matrix YOLOv8 baseline](readme_assets/07_confusion_matrix_yolov8_baseline.png) | ![Confusion matrix YOLO11 + DSG](readme_assets/08_confusion_matrix_yolo11_dsg.png) |

YOLO11 + DSG shows visibly reduced off-diagonal values (fewer misclassifications), with the correct-prediction diagonal noticeably more pronounced. Remaining error sources: mutual confusion between visually similar classes (0–2, 6–7) and background false positives from data sparsity.
</details>

---

## 📂 Dataset

- **Content:** Field images spanning **15 distinct plant classes** (indexed 0–14)
- **Annotation format:** Standard YOLO bounding-box format (`.txt` per image)
- **Split:** 70% train / 20% validation / 10% test

![Class distribution across the 15-class weed dataset](readme_assets/03_class_distribution.jpeg)
*Class distribution across the 15-class weed dataset*

**Evaluation metrics used:** mAP@0.5 (primary), Precision-Recall curves, F1-Confidence curves, confusion matrices.

![Representative precision-recall curve from evaluation](readme_assets/01_precision_recall_curve.jpeg)

---

## 🧠 Architectural Components

**DSG Backbone** — uses depthwise separable convolutions organized in groups for efficient feature processing. Cuts parameter count by ~40% while preserving rich feature extraction, particularly benefiting small-object detection.

**BiFPN Neck** — introduces bidirectional, weighted cross-scale feature fusion instead of a standard top-down FPN/PANet pathway. In this study, the added complexity did not translate into better results — see [Key Results](#-key-results) and the presentation's discussion section for the full analysis of why.

---

## 🖥️ Web Application (this repo)

This repository provides an interactive **4-model comparison tool**: upload a field image and view side-by-side predictions from all four trained configurations.

### Features
- **4-Model Comparison:** Baseline YOLOv8, BiFPN YOLOv8, Baseline YOLO11, YOLO11 + DSG (+ optional BiFPN)
- **Flask backend** for image processing and model inference
- **Interactive, lightweight frontend** for image upload and metrics display

### Setup

```bash
# 1. Install dependencies
pip install flask flask-cors ultralytics opencv-python

# 2. Place your trained model weights in the directories expected by app.py
#    (see app.py for exact paths)

# 3. Run the backend
python app.py

# 4. Open index.html in your browser
```

---

## 📄 Full Presentation

The complete slide deck — including the study objectives, architecture diagrams, per-class error analysis, and discussion of why BiFPN underperformed — is available here:

**[📥 View/Download the full results presentation (PDF)](docs/presentation.pdf)**

> See [Linking the presentation](#linking-the-presentation) below for how this file gets into the repo.

---

## 🔮 Future Work

- Statistical validation with 3× runs per configuration
- Parameter count and inference speed benchmarking across all four models
- Targeted data augmentation for lower-performing classes (13, 14)
- Ablation studies to isolate the individual contribution of each architectural component

---

## 📖 Citation

This work is currently **under review**. A formal citation will be added once the paper is published — for now, please reference this repository directly if you build on it.

```bibtex
@misc{weed_detection_yolo_dsg,
  title  = {Comparative Analysis of Enhanced YOLO Architectures with DSG Backbone for Multi-Class Weed Detection},
  author = {Ippili Sahasra},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/IppiliSahasra08/weed_detection_yolo}
}
```

---

## 📜 License

Add a license of your choice (MIT/Apache-2.0 are common for research code) — currently unspecified.
