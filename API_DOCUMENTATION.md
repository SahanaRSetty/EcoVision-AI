# EcoVision AI — REST API Documentation

Base URL (local development): `http://127.0.0.1:5000`

All JSON error responses share a consistent structure without exposing local filesystem paths or stack traces:
```json
{
  "status": "error",
  "error": "error_code",
  "message": "Human-readable explanation."
}
```

---

## 1. `GET /api/health`
Returns model readiness and configuration metadata.

- **Success (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "architecture": "resnet18",
  "num_classes": 6,
  "classes": ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
  "image_size": 224,
  "confidence_threshold_percent": 50.0
}
```
- **Degraded (`503 Service Unavailable`):** Returned when `model_loaded` is `false`.

---

## 2. `GET /api/model-performance`
Returns verified held-out TrashNet test set metrics and the `6×6` confusion matrix loaded from `reports/evaluation/test_metrics.json` and `reports/evaluation/confusion_matrix.csv`.

- **Success (`200 OK`):**
```json
{
  "status": "success",
  "evaluation_scope": "Held-out TrashNet test set (not live webcam accuracy)",
  "overall": {
    "test_accuracy_percent": 92.88,
    "macro_precision_percent": 93.33,
    "macro_recall_percent": 92.68,
    "macro_f1_percent": 92.83,
    "weighted_f1_percent": 92.93,
    "total_samples": 379,
    "correct_predictions": 352,
    "misclassified_predictions": 27
  },
  "per_class": [ ... ],
  "confusion_matrix": {
    "labels": ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
    "matrix": [ ... ]
  },
  "model_info": {
    "architecture": "ResNet18",
    "num_classes": 6,
    "input_size": "224 × 224",
    "preprocessing": "ImageNet normalization",
    "training_approach": "Transfer learning",
    "inference_device": "CPU",
    "selected_experiment": "exp_02_resnet18_class_weighted",
    "best_epoch": 14
  }
}
```
- **Unavailable (`503 Service Unavailable`):** `{"status": "error", "error": "evaluation_unavailable", ...}` if evaluation artifacts are missing or malformed.

---

## 3. `POST /api/predict`
Classifies an uploaded waste image using the shared `WastePredictor` singleton.

- **Request (`multipart/form-data`):** Form field `file` (or `image`).
  - Allowed extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`
  - Allowed MIME types: `image/jpeg`, `image/jpg`, `image/png`, `image/webp`, `image/bmp`
  - Max size: `MAX_CONTENT_LENGTH_MB` (default `10 MB`)
- **Example (PowerShell):**
```powershell
curl.exe -X POST -F "file=@sample.jpg" http://127.0.0.1:5000/api/predict
```
- **Success (`200 OK`):**
```json
{
  "status": "success",
  "source": "upload",
  "predicted_class": "paper",
  "confidence": 0.999985,
  "confidence_percent": 100.0,
  "probabilities": {
    "cardboard": 0.000012,
    "glass": 0.0,
    "metal": 0.0,
    "paper": 0.999985,
    "plastic": 0.000003,
    "trash": 0.0
  },
  "probabilities_percent": {
    "cardboard": 0.0,
    "glass": 0.0,
    "metal": 0.0,
    "paper": 100.0,
    "plastic": 0.0,
    "trash": 0.0
  },
  "inference_duration_ms": 36.79,
  "low_confidence_warning": false,
  "confidence_threshold_percent": 50.0,
  "warning_message": null
}
```
- **Validation Errors:**
  - `400`: `missing_file`, `empty_filename`, `empty_file`, `invalid_image`
  - `413`: `file_too_large`
  - `415`: `unsupported_extension`, `unsupported_media_type`

---

## 4. `POST /api/predict/webcam`
Classifies a live webcam frame using the same shared `WastePredictor` and preprocessing pipeline.

- **Request:**
  - **JSON (`application/json`):** `{"image": "data:image/jpeg;base64,..."}` (or `"frame"`)
  - **OR Multipart (`multipart/form-data`):** Form field `frame`, `file`, or `image`
- **Success (`200 OK`):** Same schema as `/api/predict` with `"source": "webcam"`.
- **Errors (`400` / `413`):** `missing_frame`, `empty_frame`, `invalid_frame`, `file_too_large`.

---

## 5. `POST /api/explain`
Runs prediction and generates on-demand Grad-CAM visualizations (`layer4`).

- **Request:** Accepts either `multipart/form-data` (`file` / `image`, same validation as `/api/predict`) or `application/json` (`{"image": "data:image/jpeg;base64,..."}`).
- **Success (`200 OK`):** Returns the standard prediction fields plus:
```json
{
  "gradcam": {
    "target_layer": "layer4",
    "target_class": "paper",
    "heatmap_shape": [384, 512],
    "original_image": "data:image/png;base64,...",
    "heatmap_image": "data:image/png;base64,...",
    "overlay_image": "data:image/png;base64,...",
    "explanation_duration_ms": 159.58
  }
}
```
- **Errors:** Same validation codes as `/api/predict` and `/api/predict/webcam`.
