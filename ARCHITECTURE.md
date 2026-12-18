# EcoVision AI — System Architecture

## 1. High-Level Architecture Diagram

```mermaid
flowchart TD
    User["User Browser (HTML5 / CSS3 / Vanilla JS)"] -->|"GET /"| FlaskRoutes["Flask Routes (app/routes.py)"]
    User -->|"GET /api/health"| FlaskRoutes
    User -->|"GET /api/model-performance"| FlaskRoutes
    User -->|"POST /api/predict (Upload)"| FlaskRoutes
    User -->|"POST /api/predict/webcam (Canvas JPEG)"| FlaskRoutes
    User -->|"POST /api/explain (On-Demand)"| FlaskRoutes

    FlaskRoutes --> EvalService["EvaluationDataService (app/services/evaluation_service.py)"]
    FlaskRoutes --> InfService["BackendInferenceService (app/services/inference_service.py)"]

    EvalService -->|"Read-only JSON/CSV"| EvalArtifacts["reports/evaluation/ (test_metrics.json, confusion_matrix.csv)"]

    InfService --> Predictor["WastePredictor Singleton (src/inference/predictor.py)"]
    Predictor --> Preproc["Shared Preprocessing (224x224 + ImageNet Norm)"]
    Predictor -->|"torch.inference_mode()"| ResNet18["WasteClassifier ResNet18 (models/checkpoints/best_model.pth)"]
    Predictor -->|"torch.enable_grad() + layer4 hooks"| GradCAM["GradCAMExplainer (src/inference/gradcam.py)"]
```

---

## 2. Component Breakdown

### Frontend (`app/templates/index.html`, `app/static/css/styles.css`, `app/static/js/app.js`)
- **Tabbed Input Workspace:** Switches between drag-and-drop/file upload and live webcam capture (`navigator.mediaDevices.getUserMedia` + `<canvas>`).
- **Concurrency & Cleanup:** Uses `isPredicting` for uploads, `isWebcamPredicting` + `AbortController` + `cameraSessionToken` for webcam frames, and stops all `MediaStream` tracks on stop/tab-switch/page-unload.
- **Safe DOM & History:** All dynamic updates use `textContent` / `createElement` / `replaceChildren` (zero `innerHTML`). Prediction history is validated before rendering from `localStorage` with an in-memory fallback and RFC-4180 CSV export.

### Flask Backend (`app/__init__.py`, `app/routes.py`)
- **Application Factory:** `create_app()` loads environment configuration via `python-dotenv`, configures logging and `MAX_CONTENT_LENGTH`, preloads the `WastePredictor` singleton once at startup, and registers JSON error handlers (`413`, `HTTPException`, `500`) that never expose local paths or stack traces.
- **Validation:** `_extract_validated_upload()` enforces filename presence, allowed extensions (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`), allowed MIME types, non-empty payloads, and upload size limits.

### Inference & Explainability (`src/inference/`)
- **`preprocessing.py`:** Validates image bytes (`PIL.Image.verify()` + EXIF transpose + RGB conversion) and OpenCV webcam frames (`BGR → RGB`), then applies `get_eval_transform(224)` from `src/data/preprocessing.py`.
- **`predictor.py`:** Thread-safe `get_predictor()` singleton loads `best_model.pth` once and serves both `predict_*` (`torch.inference_mode()`) and `explain_*` (on-demand Grad-CAM).
- **`gradcam.py`:** Attaches forward and full backward hooks to `backbone.layer4`, computes ReLU-normalized activation maps, resizes to original image dimensions, and returns base64 PNG data URLs.

### Evaluation Service (`app/services/evaluation_service.py`)
- Reads verified held-out test metrics from `reports/evaluation/test_metrics.json` and `reports/evaluation/confusion_matrix.csv` without recalculating metrics or exposing server paths.
