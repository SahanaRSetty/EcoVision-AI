"""Automated tests for EcoVision AI Feature 1: Grad-CAM Explainable AI."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import create_app
from src.data.dataset import CLASS_NAMES
from src.inference.gradcam import GradCAMExplainer
from src.inference.predictor import DEFAULT_PRODUCTION_CHECKPOINT, get_predictor
from src.inference.preprocessing import InvalidImageError, preprocess_pil_image

VAL_MANIFEST = Path(r"D:\EcoVision\data\splits\val.csv")


def _sample_image_path() -> Path:
    with VAL_MANIFEST.open("r", encoding="utf-8", newline="") as f:
        return Path(next(csv.DictReader(f))["path"])


@pytest.fixture(scope="module")
def predictor():
    return get_predictor(DEFAULT_PRODUCTION_CHECKPOINT, confidence_threshold=0.50)


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def test_gradcam_dimensions_normalization_and_overlay(predictor) -> None:
    sample_path = _sample_image_path()
    with Image.open(sample_path) as img:
        orig_w, orig_h = img.size
        tensor = preprocess_pil_image(img, image_size=predictor.image_size)
        explainer = GradCAMExplainer(predictor.model)
        result = explainer.generate(tensor, original_image=img)

    assert result["target_layer"] == "layer4"
    assert result["heatmap_shape"] == [orig_h, orig_w]
    heatmap = result["heatmap"]
    assert heatmap.shape == (orig_h, orig_w)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    assert result["original_image"].startswith("data:image/png;base64,")
    assert result["heatmap_image"].startswith("data:image/png;base64,")
    assert result["overlay_image"].startswith("data:image/png;base64,")


def test_gradcam_target_class_and_hook_cleanup(predictor) -> None:
    sample_path = _sample_image_path()
    with Image.open(sample_path) as img:
        tensor = preprocess_pil_image(img, image_size=predictor.image_size)
        explainer = GradCAMExplainer(predictor.model)

        res_class_0 = explainer.generate(tensor, original_image=img, target_class_idx=0)
        assert res_class_0["target_class_idx"] == 0

        # Hooks must be cleanly removed after normal execution
        assert len(explainer.target_layer._forward_hooks) == 0
        assert len(explainer.target_layer._backward_hooks) == 0
        assert len(explainer.target_layer._backward_pre_hooks) == 0

        # Hooks must also be removed if an invalid target class raises ValueError
        with pytest.raises(ValueError):
            explainer.generate(tensor, original_image=img, target_class_idx=99)
        assert len(explainer.target_layer._forward_hooks) == 0
        assert len(explainer.target_layer._backward_hooks) == 0


def test_predictor_explain_matches_normal_prediction_and_handles_invalid(predictor) -> None:
    sample_bytes = _sample_image_path().read_bytes()
    normal_pred = predictor.predict_from_bytes(sample_bytes)
    explain_pred = predictor.explain_from_bytes(sample_bytes)

    assert explain_pred["predicted_class"] == normal_pred["predicted_class"]
    assert explain_pred["confidence"] == normal_pred["confidence"]
    assert explain_pred["gradcam"]["target_class"] == normal_pred["predicted_class"]
    assert explain_pred["gradcam"]["explanation_duration_ms"] >= 0.0

    # Normal prediction must remain unaltered after Grad-CAM
    normal_after = predictor.predict_from_bytes(sample_bytes)
    assert normal_after["predicted_class"] == normal_pred["predicted_class"]
    assert normal_after["probabilities"] == normal_pred["probabilities"]

    with pytest.raises(InvalidImageError):
        predictor.explain_from_bytes(b"corrupt-image-data")

    with pytest.raises(InvalidImageError):
        predictor.explain_from_frame(np.zeros((0, 0, 3), dtype=np.uint8))


def test_explain_api_upload_webcam_and_validation(client) -> None:
    img_bytes = _sample_image_path().read_bytes()

    # Upload explain
    resp = client.post(
        "/api/explain",
        data={"file": (io.BytesIO(img_bytes), "sample.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["source"] == "upload"
    assert data["predicted_class"] in CLASS_NAMES
    assert data["gradcam"]["target_layer"] == "layer4"
    assert data["gradcam"]["overlay_image"].startswith("data:image/png;base64,")

    # Ensure no filesystem paths exposed
    raw_text = resp.get_data(as_text=True)
    assert "D:\\" not in raw_text
    assert "C:\\" not in raw_text

    # Webcam base64 explain
    b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
    wc_resp = client.post("/api/explain", json={"image": b64})
    assert wc_resp.status_code == 200
    wc_data = wc_resp.get_json()
    assert wc_data["source"] == "webcam"
    assert wc_data["predicted_class"] == data["predicted_class"]

    # Validation errors
    bad_ext = client.post(
        "/api/explain",
        data={"file": (io.BytesIO(b"123"), "bad.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 415

    missing_wc = client.post("/api/explain", json={})
    assert missing_wc.status_code == 400


def test_gradcam_frontend_elements_present(client) -> None:
    html = client.get("/").get_data(as_text=True)
    assert "Why This Prediction?" in html
    for el_id in (
        "gradcam-details",
        "explain-btn",
        "gradcam-original",
        "gradcam-heatmap",
        "gradcam-overlay",
        "gradcam-caption",
    ):
        assert f'id="{el_id}"' in html

    js_text = Path(r"D:\EcoVision\app\static\js\app.js").read_text(encoding="utf-8")
    assert "/api/explain" in js_text
    assert "requestGradcamExplanation" in js_text
    assert "Highlighted regions indicate image areas that contributed most to the model's prediction" in js_text
    assert "Warmer colors represent stronger activation." in js_text


def test_gradcam_representative_images_all_six_classes(predictor) -> None:
    samples: dict[str, Path] = {}
    with VAL_MANIFEST.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cls = row["class_name"]
            if cls not in samples:
                samples[cls] = Path(row["path"])
            if len(samples) == len(CLASS_NAMES):
                break

    assert set(samples.keys()) == set(CLASS_NAMES)
    for cls_name, img_path in samples.items():
        res = predictor.explain_from_bytes(img_path.read_bytes())
        assert res["predicted_class"] in CLASS_NAMES
        assert res["gradcam"]["target_layer"] == "layer4"
        assert res["gradcam"]["target_class"] == res["predicted_class"]
        assert res["gradcam"]["heatmap_shape"] == [384, 512]
        assert res["gradcam"]["overlay_image"].startswith("data:image/png;base64,")
