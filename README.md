# EcoVision AI — Smart Waste Classification System

**EcoVision AI** is a full-stack deep learning and computer vision web application that classifies waste materials into six categories (**Cardboard**, **Glass**, **Metal**, **Paper**, **Plastic**, **Trash**) from uploaded images and live webcam frames, with on-demand **Grad-CAM** visual explanations and an interactive **Model Performance Dashboard**.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Model & Dataset Summary](#model--dataset-summary)
4. [Actual Test Evaluation Results](#actual-test-evaluation-results)
5. [Installation & Execution (Windows PowerShell)](#installation--execution-windows-powershell)
6. [API Documentation Overview](#api-documentation-overview)
7. [Screenshots](#screenshots)
8. [Limitations](#limitations)
9. [Additional Documentation](#additional-documentation)

---

## Project Overview

- **Problem Statement:** Manual waste sorting is error-prone and inefficient, leading to contamination of recyclable streams. Automated visual classification helps identify material types quickly at the point of disposal.
- **Objectives:**
  - Build a reproducible PyTorch transfer-learning pipeline on TrashNet without data leakage.
  - Address class imbalance (especially the underrepresented `trash` category) using training-split class weights.
  - Serve a single shared CPU-efficient inference pipeline via a Flask REST API for both image uploads and live webcam frames.
  - Provide transparent model interpretability (Grad-CAM) and verified held-out evaluation metrics in a clean web dashboard.
- **Technology Stack:** Python 3.13, PyTorch, Torchvision (`ResNet18`), OpenCV, Pillow, NumPy, Scikit-learn, Matplotlib, Seaborn, Flask, HTML5, CSS3, Vanilla JavaScript, Pytest.

---

## Features

- **Six-Class Waste Classification:** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
- **Tabbed Input Workspace:** Switch cleanly between **Upload Image** (drag-and-drop or file browser) and **Live Webcam** (`getUserMedia` + `<canvas>` frame capture with configurable 1.5s–3.0s interval and non-overlapping request lock).
- **Grad-CAM Explainable AI ("Why This Prediction?"):** On-demand visual activation heatmaps and overlays targeting ResNet18 `layer4`.
- **Model Performance Dashboard:** Displays verified held-out test metrics, per-class precision/recall/F1, a color-scaled `6×6` confusion matrix, and model metadata.
- **Prediction History & CSV Export:** Persists upload and deduplicated webcam predictions in browser `localStorage` with schema validation, live session statistics, clear confirmation, and RFC-4180 CSV export.
- **REST API:** Clean JSON endpoints with strict file-type, MIME, size-limit, and image-decoding validation.

---

## Model & Dataset Summary

- **Architecture:** `ResNet18` pretrained on ImageNet (`ResNet18_Weights.DEFAULT`), with a 6-class linear head (`Dropout(0.2) + Linear(512, 6)`).
- **Dataset:** TrashNet (`2,527` original `512×384` RGB JPEGs). During Phase 2–3 inspection, `3` cross-class exact duplicate files (`metal91.jpg`, `glass176.jpg`, `plastic332.jpg`) were identified and excluded from split manifests (leaving `2,524` unique images) to guarantee zero cross-split leakage.
- **Stratified 70 / 15 / 15 Split (`seed=42`):** `1,766` train / `379` validation / `379` untouched test.
- **Preprocessing:** Deterministic resize to `224 × 224` and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), shared identically across evaluation, image upload, and webcam inference.
- **Selected Experiment:** `exp_02_resnet18_class_weighted` (Epoch 14, `AdamW`, `lr=1e-4`, `weight_decay=1e-4`, `ReduceLROnPlateau`, balanced class weights computed strictly from `train.csv`).

---

## Actual Test Evaluation Results

Evaluated **once** on the untouched `379`-image held-out TrashNet test set (`data/splits/test.csv`):

| Metric | Value |
|---|---:|
| **Test Accuracy** | **92.88%** (`352 / 379` correct) |
| **Macro Precision** | **93.33%** |
| **Macro Recall** | **92.68%** |
| **Macro F1** | **92.83%** |
| **Weighted F1** | **92.93%** |
| **Misclassified** | **27** |

> **Important:** These metrics are measured on the held-out TrashNet test set and are **not** guaranteed real-world webcam accuracy, which depends on camera quality, lighting, background clutter, and framing.

---

## Installation & Execution (Windows PowerShell)

### 1. Create & Activate Virtual Environment
```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

### 3. Configure Environment
```powershell
Copy-Item .env.example .env
```

### 4. Obtaining / Training the Model Checkpoint
Large `.pth` checkpoints are excluded from Git by `.gitignore`. To generate `models/checkpoints/best_model.pth` from scratch:
```powershell
python -m src.data.split_dataset
python -m src.training.train --experiment-id exp_02_resnet18_class_weighted --epochs 15 --batch-size 16 --num-workers 0 --lr 1e-4 --weight-decay 1e-4 --seed 42 --patience 5 --use-class-weights
python -m src.evaluation.evaluate
```

### 5. Start the Flask Application
```powershell
python run.py
```
Open your browser to `http://127.0.0.1:5000` (local development server).

### 6. Run Automated Tests
```powershell
pytest tests/ -v
```

---

## API Documentation Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the EcoVision AI web dashboard |
| `GET` | `/api/health` | Returns model readiness (`model_loaded`, `architecture`, 6 `classes`) |
| `GET` | `/api/model-performance` | Returns verified held-out test metrics and confusion matrix |
| `POST` | `/api/predict` | Classifies an uploaded image (`multipart/form-data`) |
| `POST` | `/api/predict/webcam` | Classifies a webcam frame (`application/json` base64 or `multipart/form-data`) |
| `POST` | `/api/explain` | Returns prediction + Grad-CAM original, heatmap, and overlay PNGs |

See [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for full schemas, validation rules, and curl/PowerShell examples.

---

## Screenshots

### 1. Main Dashboard
![EcoVision AI Main Dashboard](docs/images/dashboard.png)
*Header branding, live model readiness indicator, session statistics, and the six supported waste categories.*

### 2. Image Upload & Classification Result
![EcoVision AI Image Classification](docs/images/image-classification.png)
*Drag-and-drop / file upload workspace paired with the predicted waste category, confidence score, and six-class probability bars.*

### 3. Live Webcam Classification
![EcoVision AI Live Webcam](docs/images/live-webcam.png)
*Real-time webcam capture tab with configurable prediction interval and non-overlapping API requests.*

### 4. Grad-CAM Explainable AI ("Why This Prediction?")
![EcoVision AI Grad-CAM Explainability](docs/images/gradcam-explainability.png)
*On-demand Grad-CAM visualization showing the original image, ResNet18 `layer4` activation heatmap, and blended overlay.*

### 5. Model Performance Dashboard
![EcoVision AI Model Performance Dashboard](docs/images/model-performance.png)
*Held-out TrashNet test set KPIs, per-class precision/recall/F1 table, `6×6` confusion matrix, and model metadata.*

---

## Limitations

- **TrashNet Domain Scope:** Trained on single-object, clean-background `512×384` photos; multi-object or heavily cluttered real-world scenes are out of distribution.
- **Six Fixed Categories:** Only classifies `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.
- **CPU Inference Latency:** ResNet18 CPU inference (~40–70 ms/frame; ~160 ms with Grad-CAM) is suited for 1.5s–2.0s webcam intervals rather than high-FPS video.
- **Environmental Sensitivity:** Reflective/transparent materials (`glass`, `metal`, `plastic`) are sensitive to glare, lighting, and camera angle.
- **Grad-CAM Scope:** Highlights coarse `7×7` spatial regions from `layer4` that influenced the prediction; it does not produce exact pixel-level object segmentation or prove causal reasoning.

---

## Additional Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture & Mermaid data-flow diagram
- [MODEL_CARD.md](MODEL_CARD.md) — Model card, training details, and per-class metrics
- [EXPLAINABILITY.md](EXPLAINABILITY.md) — Grad-CAM technical guide and interpretation
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — Complete REST API reference
- [DATASET_REPORT.md](DATASET_REPORT.md) — Dataset inspection, duplicate resolution, and split manifests
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) — Experiment 1 vs. Experiment 2 comparison
- [TEST_EVALUATION_REPORT.md](reports/evaluation/TEST_EVALUATION_REPORT.md) — Untouched test set evaluation report
