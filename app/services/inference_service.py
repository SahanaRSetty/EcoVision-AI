"""Shared inference service wrapper for the EcoVision AI Flask backend."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.inference.predictor import WastePredictor, get_predictor
from src.inference.preprocessing import InvalidImageError


class BackendInferenceService:
    """Thin backend service delegating upload and webcam inference to WastePredictor."""

    def __init__(self, checkpoint_path: str | Path, confidence_threshold: float = 0.50) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.confidence_threshold = float(confidence_threshold)
        self._predictor: WastePredictor | None = None

    def get_model(self) -> WastePredictor:
        """Lazily obtain (or reuse) the singleton WastePredictor."""
        if self._predictor is None:
            self._predictor = get_predictor(
                checkpoint_path=self.checkpoint_path,
                confidence_threshold=self.confidence_threshold,
            )
        return self._predictor

    def health_info(self) -> dict[str, Any]:
        """Return safe health metadata without exposing local filesystem paths."""
        try:
            predictor = self.get_model()
            return {
                "status": "healthy",
                "model_loaded": True,
                "architecture": predictor.arch,
                "num_classes": len(predictor.class_names),
                "classes": list(predictor.class_names),
                "image_size": predictor.image_size,
                "confidence_threshold_percent": round(predictor.confidence_threshold * 100.0, 2),
            }
        except Exception:
            return {
                "status": "degraded",
                "model_loaded": False,
                "architecture": None,
                "num_classes": 0,
                "classes": [],
                "image_size": None,
                "confidence_threshold_percent": round(self.confidence_threshold * 100.0, 2),
            }

    def predict_upload(self, image_bytes: bytes) -> dict[str, Any]:
        """Run inference on uploaded image bytes."""
        predictor = self.get_model()
        result = predictor.predict_from_bytes(image_bytes)
        return {"status": "success", "source": "upload", **result}

    def predict_webcam_bytes(self, frame_bytes: bytes) -> dict[str, Any]:
        """Decode raw image bytes into an OpenCV BGR frame and run shared inference."""
        if not frame_bytes:
            raise InvalidImageError("Empty webcam frame payload.")
        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidImageError("Unable to decode webcam frame image.")
        predictor = self.get_model()
        result = predictor.predict_from_frame(frame, is_bgr=True)
        return {"status": "success", "source": "webcam", **result}

    def predict_webcam_base64(self, payload: str) -> dict[str, Any]:
        """Decode a base64 or data-URL webcam frame and run shared inference."""
        if not payload or not isinstance(payload, str):
            raise InvalidImageError("Missing base64 image string.")
        encoded = payload.split(",", 1)[1] if "," in payload else payload
        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidImageError(f"Invalid base64 image encoding: {exc}") from exc
        return self.predict_webcam_bytes(raw_bytes)

    def explain_upload(self, image_bytes: bytes) -> dict[str, Any]:
        """Run prediction and Grad-CAM explanation on uploaded image bytes."""
        predictor = self.get_model()
        result = predictor.explain_from_bytes(image_bytes)
        return {"status": "success", "source": "upload", **result}

    def explain_webcam_bytes(self, frame_bytes: bytes) -> dict[str, Any]:
        """Decode webcam bytes to BGR frame and run prediction + Grad-CAM."""
        if not frame_bytes:
            raise InvalidImageError("Empty webcam frame payload.")
        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidImageError("Unable to decode webcam frame image.")
        predictor = self.get_model()
        result = predictor.explain_from_frame(frame, is_bgr=True)
        return {"status": "success", "source": "webcam", **result}

    def explain_webcam_base64(self, payload: str) -> dict[str, Any]:
        """Decode base64/data-URL webcam frame and run prediction + Grad-CAM."""
        if not payload or not isinstance(payload, str):
            raise InvalidImageError("Missing base64 image string.")
        encoded = payload.split(",", 1)[1] if "," in payload else payload
        try:
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidImageError(f"Invalid base64 image encoding: {exc}") from exc
        return self.explain_webcam_bytes(raw_bytes)
