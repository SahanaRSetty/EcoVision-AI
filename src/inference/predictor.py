"""Reusable inference service for EcoVision AI."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.inference.gradcam import GradCAMExplainer
from src.inference.preprocessing import (
    InvalidImageError,
    decode_image_bytes,
    decode_image_path,
    decode_webcam_frame,
    preprocess_pil_image,
)
from src.models.model_factory import load_checkpoint

DEFAULT_PRODUCTION_CHECKPOINT = (
    Path(__file__).resolve().parent.parent.parent
    / "models"
    / "checkpoints"
    / "best_model.pth"
)


class WastePredictor:
    """Singleton-friendly inference wrapper around the trained EcoVision AI model."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_PRODUCTION_CHECKPOINT,
        confidence_threshold: float = 0.50,
        device: str | torch.device | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        self.checkpoint_path = Path(checkpoint_path)
        self.confidence_threshold = float(confidence_threshold)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model, meta = load_checkpoint(self.checkpoint_path, device=self.device)
        self.model.eval()

        self.arch: str = str(meta["arch"])
        self.class_names: list[str] = list(meta["class_names"])
        self.image_size: int = int(meta["image_size"])
        norm = meta["normalization"]
        self.mean: tuple[float, float, float] = tuple(float(v) for v in norm["mean"])
        self.std: tuple[float, float, float] = tuple(float(v) for v in norm["std"])
        self.best_val_metrics: dict[str, Any] = dict(meta.get("best_val_metrics", {}))
        self.epoch: int = int(meta.get("epoch", 0))
        self._explainer = GradCAMExplainer(self.model)

    def predict_pil(
        self,
        image: Image.Image,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run inference on a validated PIL Image using torch.inference_mode()."""
        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        start = time.perf_counter()
        tensor = preprocess_pil_image(
            image,
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs_tensor = F.softmax(logits, dim=1).squeeze(0).cpu()

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        probs_list = probs_tensor.tolist()
        top_idx = int(torch.argmax(probs_tensor).item())
        top_prob = float(probs_list[top_idx])
        predicted_class = self.class_names[top_idx]

        probabilities = {
            cls_name: round(float(p), 6)
            for cls_name, p in zip(self.class_names, probs_list)
        }
        probabilities_percent = {
            cls_name: round(float(p) * 100.0, 2)
            for cls_name, p in zip(self.class_names, probs_list)
        }

        low_confidence = top_prob < threshold
        warning_message = (
            f"Low confidence prediction ({top_prob * 100:.2f}% < {threshold * 100:.0f}% threshold). "
            "Try improving lighting or centering the waste item."
            if low_confidence
            else None
        )

        return {
            "predicted_class": predicted_class,
            "confidence": round(top_prob, 6),
            "confidence_percent": round(top_prob * 100.0, 2),
            "probabilities": probabilities,
            "probabilities_percent": probabilities_percent,
            "inference_duration_ms": duration_ms,
            "low_confidence_warning": low_confidence,
            "confidence_threshold_percent": round(threshold * 100.0, 2),
            "warning_message": warning_message,
        }

    def predict_from_bytes(
        self,
        data: bytes,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Predict waste class from uploaded image bytes."""
        img = decode_image_bytes(data)
        return self.predict_pil(img, confidence_threshold=confidence_threshold)

    def predict_from_path(
        self,
        path: str | Path,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Predict waste class from an image file on disk."""
        img = decode_image_path(path)
        return self.predict_pil(img, confidence_threshold=confidence_threshold)

    def predict_from_frame(
        self,
        frame: np.ndarray,
        is_bgr: bool = True,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Predict waste class from an OpenCV/NumPy webcam frame."""
        img = decode_webcam_frame(frame, is_bgr=is_bgr)
        return self.predict_pil(img, confidence_threshold=confidence_threshold)

    def _build_prediction_payload(
        self,
        probs_list: list[float],
        duration_ms: float,
        threshold: float,
    ) -> dict[str, Any]:
        top_idx = int(np.argmax(probs_list))
        top_prob = float(probs_list[top_idx])
        predicted_class = self.class_names[top_idx]

        probabilities = {
            cls_name: round(float(p), 6)
            for cls_name, p in zip(self.class_names, probs_list)
        }
        probabilities_percent = {
            cls_name: round(float(p) * 100.0, 2)
            for cls_name, p in zip(self.class_names, probs_list)
        }

        low_confidence = top_prob < threshold
        warning_message = (
            f"Low confidence prediction ({top_prob * 100:.2f}% < {threshold * 100:.0f}% threshold). "
            "Try improving lighting or centering the waste item."
            if low_confidence
            else None
        )

        return {
            "predicted_class": predicted_class,
            "confidence": round(top_prob, 6),
            "confidence_percent": round(top_prob * 100.0, 2),
            "probabilities": probabilities,
            "probabilities_percent": probabilities_percent,
            "inference_duration_ms": duration_ms,
            "low_confidence_warning": low_confidence,
            "confidence_threshold_percent": round(threshold * 100.0, 2),
            "warning_message": warning_message,
        }

    def explain_pil(
        self,
        image: Image.Image,
        target_class_idx: int | None = None,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Generate prediction and Grad-CAM explanation for a validated PIL Image."""
        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        start = time.perf_counter()
        tensor = preprocess_pil_image(
            image,
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
        ).to(self.device)

        cam_result = self._explainer.generate(
            tensor,
            original_image=image,
            target_class_idx=target_class_idx,
        )
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        pred_payload = self._build_prediction_payload(
            cam_result["probabilities"],
            duration_ms=duration_ms,
            threshold=threshold,
        )
        return {
            **pred_payload,
            "gradcam": {
                "target_layer": cam_result["target_layer"],
                "target_class": self.class_names[cam_result["target_class_idx"]],
                "heatmap_shape": cam_result["heatmap_shape"],
                "original_image": cam_result["original_image"],
                "heatmap_image": cam_result["heatmap_image"],
                "overlay_image": cam_result["overlay_image"],
                "explanation_duration_ms": duration_ms,
            },
        }

    def explain_from_bytes(
        self,
        data: bytes,
        target_class_idx: int | None = None,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Generate prediction and Grad-CAM explanation from uploaded image bytes."""
        img = decode_image_bytes(data)
        return self.explain_pil(
            img,
            target_class_idx=target_class_idx,
            confidence_threshold=confidence_threshold,
        )

    def explain_from_frame(
        self,
        frame: np.ndarray,
        is_bgr: bool = True,
        target_class_idx: int | None = None,
        confidence_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Generate prediction and Grad-CAM explanation from a webcam BGR/RGB frame."""
        img = decode_webcam_frame(frame, is_bgr=is_bgr)
        return self.explain_pil(
            img,
            target_class_idx=target_class_idx,
            confidence_threshold=confidence_threshold,
        )


_PREDICTOR_LOCK = threading.Lock()
_PREDICTOR_INSTANCE: WastePredictor | None = None


def get_predictor(
    checkpoint_path: str | Path = DEFAULT_PRODUCTION_CHECKPOINT,
    confidence_threshold: float = 0.50,
    force_reload: bool = False,
) -> WastePredictor:
    """Return a shared WastePredictor instance, loading the model only once."""
    global _PREDICTOR_INSTANCE
    resolved = Path(checkpoint_path).resolve()
    with _PREDICTOR_LOCK:
        if (
            _PREDICTOR_INSTANCE is None
            or force_reload
            or _PREDICTOR_INSTANCE.checkpoint_path.resolve() != resolved
        ):
            _PREDICTOR_INSTANCE = WastePredictor(
                checkpoint_path=checkpoint_path,
                confidence_threshold=confidence_threshold,
            )
        return _PREDICTOR_INSTANCE
