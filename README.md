# EcoVision AI — Smart Waste Classification System

An AI-powered waste classification web application that identifies waste materials from uploaded images and live webcam feeds using Deep Learning.

Classifies **6 waste categories** with **92.88% accuracy** on an untouched held-out TrashNet test dataset.

- **GitHub Repository:** [SahanaRSetty/EcoVision-AI](https://github.com/SahanaRSetty/EcoVision-AI)

---

## Key Features

- **Image Classification:** Upload or drag and drop an image to identify its waste category.
- **Live Webcam Detection:** Classify waste using real-time webcam captures with non-overlapping requests.
- **Explainable AI:** Visualize model attention using on-demand Grad-CAM heatmaps.
- **Performance Dashboard:** Explore accuracy, precision, recall, F1-score, and the `6×6` confusion matrix.
- **Prediction History:** Track previous predictions in browser `localStorage` and export results to CSV.
- **REST API:** Flask-based endpoints for image prediction, webcam inference, and Grad-CAM explanations.

---

## Technology Stack

- **Languages:** Python, JavaScript, HTML5, CSS3
- **AI / ML:** PyTorch, Torchvision, ResNet18, OpenCV, Scikit-learn, Grad-CAM
- **Backend:** Flask, REST API
- **Testing:** Pytest

---

## Model Performance

Trained using transfer learning with **ResNet18** on the TrashNet dataset (`exp_02_resnet18_class_weighted`).

| Metric | Result |
|---|---:|
| **Test Accuracy** | **92.88%** |
| **Macro Precision** | **93.33%** |
| **Macro Recall** | **92.68%** |
| **Macro F1-Score** | **92.83%** |
| **Test Images** | **379** |

**Supported Categories (6):** `Cardboard` · `Glass` · `Metal` · `Paper` · `Plastic` · `Trash`

> Evaluation was performed on an untouched held-out TrashNet test set. Real-world webcam performance may vary depending on lighting, camera quality, and image conditions.

---

## Application Screenshots

### Main Dashboard
![Main Dashboard](docs/images/dashboard.png)

### Image Classification
![Image Classification](docs/images/image-classification.png)

### Live Webcam
![Live Webcam](docs/images/live-webcam.png)

### Grad-CAM Explainability
![Grad-CAM Explainability](docs/images/gradcam-explainability.png)

### Model Performance
![Model Performance](docs/images/model-performance.png)

---

## Run Locally (Windows PowerShell)

### 1. Clone the repository
```powershell
git clone https://github.com/SahanaRSetty/EcoVision-AI.git
cd EcoVision-AI
```

### 2. Create and activate a virtual environment
```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

### 4. Configure environment
```powershell
Copy-Item .env.example .env
```

### 5. Obtain the trained model
Trained `.pth` model checkpoints are excluded from Git because of their size. Generate `models/checkpoints/best_model.pth` locally using the documented training and evaluation pipeline:
```powershell
python -m src.data.split_dataset
python -m src.training.train --experiment-id exp_02_resnet18_class_weighted --epochs 15 --batch-size 16 --num-workers 0 --lr 1e-4 --weight-decay 1e-4 --seed 42 --patience 5 --use-class-weights
python -m src.evaluation.evaluate
```

### 6. Start the application
```powershell
python run.py
```
Open: `http://127.0.0.1:5000`

### 7. Run tests
```powershell
pytest tests/ -v
```

---

## Project Documentation

- [Architecture](ARCHITECTURE.md)
- [Model Card](MODEL_CARD.md)
- [Explainable AI](EXPLAINABILITY.md)
- [API Documentation](API_DOCUMENTATION.md)
- [Dataset Report](DATASET_REPORT.md)
- [Experiment Log](EXPERIMENT_LOG.md)
- [Test Evaluation Report](reports/evaluation/TEST_EVALUATION_REPORT.md)

---

## Future Scope

- Improve classification on cluttered real-world waste images.
- Expand the supported waste categories.
- Explore deployment on edge devices.

---

*Developed as a Deep Learning and Computer Vision project using Python and PyTorch.*
