"""REST API and root routes for EcoVision AI."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, jsonify, render_template, request

from app.services.evaluation_service import EvaluationDataError, EvaluationDataService
from app.services.inference_service import BackendInferenceService
from src.inference.preprocessing import InvalidImageError

api_bp = Blueprint("ecovision", __name__)


def _get_service() -> BackendInferenceService:
    return current_app.extensions["inference_service"]


def _get_evaluation_service() -> EvaluationDataService:
    return current_app.extensions["evaluation_service"]


def _error_response(code: str, message: str, status_code: int):
    return jsonify({"status": "error", "error": code, "message": message}), status_code


def _extract_validated_upload():
    """Validate multipart image upload and return (raw_bytes, None) or (None, error_response)."""
    file_storage = request.files.get("file") or request.files.get("image")
    if file_storage is None:
        return None, _error_response(
            "missing_file",
            "No image file provided. Upload an image using form field 'file' or 'image'.",
            400,
        )

    filename = (file_storage.filename or "").strip()
    if not filename:
        return None, _error_response("empty_filename", "Uploaded file has an empty filename.", 400)

    ext = Path(filename).suffix.lower().lstrip(".")
    allowed_exts = current_app.config["ALLOWED_EXTENSIONS"]
    if ext not in allowed_exts:
        return None, _error_response(
            "unsupported_extension",
            f"Unsupported file extension '.{ext}'. Allowed: {sorted(allowed_exts)}.",
            415,
        )

    mime_type = (file_storage.mimetype or "").lower()
    allowed_mimes = current_app.config["ALLOWED_MIME_TYPES"]
    if mime_type and mime_type not in allowed_mimes:
        return None, _error_response(
            "unsupported_media_type",
            f"Unsupported MIME type '{mime_type}'. Allowed: {sorted(allowed_mimes)}.",
            415,
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        return None, _error_response("empty_file", "Uploaded image file is empty.", 400)

    return raw_bytes, None


@api_bp.get("/")
def index():
    """Render the EcoVision AI web dashboard."""
    return render_template("index.html")


@api_bp.get("/api/health")
def health():
    """Return service health and model readiness status."""
    info = _get_service().health_info()
    status_code = 200 if info["model_loaded"] else 503
    return jsonify(info), status_code


@api_bp.get("/api/model-performance")
def model_performance():
    """Return verified held-out test evaluation metrics and confusion matrix."""
    try:
        payload = _get_evaluation_service().get_performance_summary()
        return jsonify(payload), 200
    except EvaluationDataError as exc:
        return _error_response("evaluation_unavailable", str(exc), 503)


@api_bp.post("/api/predict")
def predict_upload():
    """Classify an uploaded waste image."""
    raw_bytes, err_resp = _extract_validated_upload()
    if err_resp is not None:
        return err_resp

    try:
        result = _get_service().predict_upload(raw_bytes)
        return jsonify(result), 200
    except InvalidImageError as exc:
        return _error_response("invalid_image", str(exc), 400)


@api_bp.post("/api/predict/webcam")
def predict_webcam():
    """Classify a live webcam frame sent as JSON base64 or multipart file."""
    service = _get_service()

    if request.is_json:
        data = request.get_json(silent=True) or {}
        b64_payload = data.get("image") or data.get("frame")
        if not b64_payload:
            return _error_response(
                "missing_frame",
                "JSON payload must include 'image' or 'frame' base64 data.",
                400,
            )
        try:
            result = service.predict_webcam_base64(b64_payload)
            return jsonify(result), 200
        except InvalidImageError as exc:
            return _error_response("invalid_frame", str(exc), 400)

    file_storage = request.files.get("frame") or request.files.get("file") or request.files.get("image")
    if file_storage is None:
        return _error_response(
            "missing_frame",
            "Provide a webcam frame via JSON ('image'/'frame') or multipart form-data.",
            400,
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        return _error_response("empty_frame", "Uploaded webcam frame is empty.", 400)

    try:
        result = service.predict_webcam_bytes(raw_bytes)
        return jsonify(result), 200
    except InvalidImageError as exc:
        return _error_response("invalid_frame", str(exc), 400)


@api_bp.post("/api/explain")
def explain_prediction():
    """Return prediction and Grad-CAM visual explanation for an upload or webcam frame."""
    service = _get_service()

    if request.is_json:
        data = request.get_json(silent=True) or {}
        b64_payload = data.get("image") or data.get("frame")
        if not b64_payload:
            return _error_response(
                "missing_frame",
                "JSON payload must include 'image' or 'frame' base64 data.",
                400,
            )
        try:
            result = service.explain_webcam_base64(b64_payload)
            return jsonify(result), 200
        except InvalidImageError as exc:
            return _error_response("invalid_frame", str(exc), 400)

    raw_bytes, err_resp = _extract_validated_upload()
    if err_resp is not None:
        return err_resp

    try:
        result = service.explain_upload(raw_bytes)
        return jsonify(result), 200
    except InvalidImageError as exc:
        return _error_response("invalid_image", str(exc), 400)
