"""Automated tests for EcoVision AI Phase 8 reusable inference pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.dataset import CLASS_NAMES
from src.inference.predictor import DEFAULT_PRODUCTION_CHECKPOINT, WastePredictor, get_predictor
from src.inference.preprocessing import InvalidImageError

VAL_MANIFEST = Path(r"D:\EcoVision\data\splits\val.csv")


def _first_val_image_per_class() -> dict[str, Path]:
    found: dict[str, Path] = {}
    with VAL_MANIFEST.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cls = row["class_name"]
            if cls not in found:
                found[cls] = Path(row["path"])
            if len(found) == len(CLASS_NAMES):
                break
    return found


@pytest.fixture(scope="module")
def predictor() -> WastePredictor:
    return get_predictor(DEFAULT_PRODUCTION_CHECKPOINT, confidence_threshold=0.50)


def test_checkpoint_loads_once_and_matches_metadata(predictor: WastePredictor) -> None:
    assert predictor.arch == "resnet18"
    assert predictor.class_names == list(CLASS_NAMES)
    assert predictor.image_size == 224
    assert predictor.model.training is False

    second_ref = get_predictor(DEFAULT_PRODUCTION_CHECKPOINT)
    assert second_ref is predictor


def test_all_six_classes_and_valid_probabilities(predictor: WastePredictor) -> None:
    samples = _first_val_image_per_class()
    assert set(samples.keys()) == set(CLASS_NAMES)

    predicted_classes = set()
    for cls_name, img_path in samples.items():
        result = predictor.predict_from_path(img_path)
        assert result["predicted_class"] in CLASS_NAMES
        predicted_classes.add(result["predicted_class"])

        probs = result["probabilities"]
        assert list(probs.keys()) == list(CLASS_NAMES)
        assert all(0.0 <= v <= 1.0 for v in probs.values())
        assert abs(sum(probs.values()) - 1.0) < 1e-3
        assert 0.0 <= result["confidence_percent"] <= 100.0
        assert result["inference_duration_ms"] >= 0.0

    # On clean validation samples, the trained model should cover all 6 classes
    assert predicted_classes == set(CLASS_NAMES)


def test_repeat_predictions_are_deterministic(predictor: WastePredictor) -> None:
    sample_path = _first_val_image_per_class()["cardboard"]
    raw_bytes = sample_path.read_bytes()

    r1 = predictor.predict_from_bytes(raw_bytes)
    r2 = predictor.predict_from_bytes(raw_bytes)
    assert r1["predicted_class"] == r2["predicted_class"]
    assert r1["confidence"] == r2["confidence"]
    assert r1["probabilities"] == r2["probabilities"]


def test_upload_and_webcam_frame_consistency(predictor: WastePredictor) -> None:
    sample_path = _first_val_image_per_class()["glass"]
    raw_bytes = sample_path.read_bytes()
    bgr_frame = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    assert bgr_frame is not None

    upload_res = predictor.predict_from_bytes(raw_bytes)
    webcam_res = predictor.predict_from_frame(bgr_frame, is_bgr=True)

    assert upload_res["predicted_class"] == webcam_res["predicted_class"]
    for cls_name in CLASS_NAMES:
        assert abs(upload_res["probabilities"][cls_name] - webcam_res["probabilities"][cls_name]) < 0.01


def test_low_confidence_warning_threshold(predictor: WastePredictor) -> None:
    sample_path = _first_val_image_per_class()["paper"]
    high_thresh = predictor.predict_from_path(sample_path, confidence_threshold=0.999999)
    assert high_thresh["low_confidence_warning"] is True
    assert high_thresh["warning_message"] is not None

    low_thresh = predictor.predict_from_path(sample_path, confidence_threshold=0.01)
    assert low_thresh["low_confidence_warning"] is False
    assert low_thresh["warning_message"] is None


def test_invalid_and_corrupted_inputs(predictor: WastePredictor) -> None:
    with pytest.raises(InvalidImageError):
        predictor.predict_from_bytes(b"")

    with pytest.raises(InvalidImageError):
        predictor.predict_from_bytes(b"not-a-valid-image")

    with pytest.raises(InvalidImageError):
        predictor.predict_from_path(r"D:\EcoVision\nonexistent_image.jpg")

    with pytest.raises(InvalidImageError):
        predictor.predict_from_frame(np.zeros((0, 0, 3), dtype=np.uint8))

    with pytest.raises(InvalidImageError):
        predictor.predict_from_frame(np.zeros((100, 100), dtype=np.uint8))
