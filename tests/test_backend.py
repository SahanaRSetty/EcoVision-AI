"""Automated tests for EcoVision AI Phase 9 Flask backend and REST API."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path

import pytest

from app import create_app
from src.data.dataset import CLASS_NAMES

VAL_MANIFEST = Path(r"D:\EcoVision\data\splits\val.csv")


def _sample_image_path() -> Path:
    with VAL_MANIFEST.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
        return Path(row["path"])


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def test_root_endpoint(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"EcoVision AI" in resp.data


def test_health_endpoint_loaded_and_safe(client) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["architecture"] == "resnet18"
    assert data["classes"] == list(CLASS_NAMES)
    assert data["num_classes"] == 6

    raw_text = resp.get_data(as_text=True)
    assert "D:\\" not in raw_text
    assert "C:\\" not in raw_text
    assert "best_model.pth" not in raw_text


def test_health_endpoint_degraded_when_checkpoint_missing() -> None:
    app = create_app(
        {
            "TESTING": True,
            "DEFER_MODEL_LOAD": True,
            "MODEL_CHECKPOINT_PATH": r"D:\EcoVision\models\checkpoints\missing_model.pth",
        }
    )
    c = app.test_client()
    resp = c.get("/api/health")
    assert resp.status_code == 503
    data = resp.get_json()
    assert data["status"] == "degraded"
    assert data["model_loaded"] is False


def test_predict_upload_valid_and_webcam_consistent(client) -> None:
    img_bytes = _sample_image_path().read_bytes()

    # Upload prediction
    up_resp = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(img_bytes), "sample.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert up_resp.status_code == 200
    up_data = up_resp.get_json()
    assert up_data["status"] == "success"
    assert up_data["source"] == "upload"
    assert up_data["predicted_class"] in CLASS_NAMES
    assert set(up_data["probabilities"].keys()) == set(CLASS_NAMES)
    assert abs(sum(up_data["probabilities"].values()) - 1.0) < 1e-3
    assert up_data["inference_duration_ms"] >= 0.0

    # Webcam base64 prediction on same image
    b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii")
    wc_resp = client.post("/api/predict/webcam", json={"image": b64})
    assert wc_resp.status_code == 200
    wc_data = wc_resp.get_json()
    assert wc_data["status"] == "success"
    assert wc_data["source"] == "webcam"
    assert wc_data["predicted_class"] == up_data["predicted_class"]
    for cls in CLASS_NAMES:
        assert abs(wc_data["probabilities"][cls] - up_data["probabilities"][cls]) < 0.01

    # Webcam multipart prediction on same image
    wc_mp_resp = client.post(
        "/api/predict/webcam",
        data={"frame": (io.BytesIO(img_bytes), "frame.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert wc_mp_resp.status_code == 200
    assert wc_mp_resp.get_json()["predicted_class"] == up_data["predicted_class"]


def test_predict_upload_validation_errors(client) -> None:
    # Missing file
    r1 = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert r1.status_code == 400
    assert r1.get_json()["error"] == "missing_file"

    # Empty filename (Werkzeug test_client omits "" from request.files; whitespace tests FileStorage path)
    r2 = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"123"), "", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400
    assert r2.get_json()["error"] in ("missing_file", "empty_filename")

    r2b = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"123"), "   ", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r2b.status_code == 400
    assert r2b.get_json()["error"] == "empty_filename"

    # Unsupported extension
    r3 = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"123"), "notes.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert r3.status_code == 415
    assert r3.get_json()["error"] == "unsupported_extension"

    # Unsupported MIME type with valid extension
    r4 = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"123"), "fake.jpg", "application/pdf")},
        content_type="multipart/form-data",
    )
    assert r4.status_code == 415
    assert r4.get_json()["error"] == "unsupported_media_type"

    # Empty file bytes
    r5 = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b""), "empty.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r5.status_code == 400
    assert r5.get_json()["error"] == "empty_file"

    # Corrupted image bytes
    r6 = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"corrupt-bytes"), "bad.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r6.status_code == 400
    assert r6.get_json()["error"] == "invalid_image"


def test_predict_oversized_upload_returns_413() -> None:
    app = create_app({"TESTING": True, "MAX_CONTENT_LENGTH": 100})
    c = app.test_client()
    r = c.post(
        "/api/predict",
        data={"file": (io.BytesIO(b"x" * 500), "big.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 413
    assert r.get_json()["error"] == "file_too_large"


def test_webcam_validation_errors(client) -> None:
    r1 = client.post("/api/predict/webcam", json={})
    assert r1.status_code == 400
    assert r1.get_json()["error"] == "missing_frame"

    r2 = client.post("/api/predict/webcam", json={"image": "not-valid-base64!!!"})
    assert r2.status_code == 400
    assert r2.get_json()["error"] == "invalid_frame"

    r3 = client.post(
        "/api/predict/webcam",
        data={"frame": (io.BytesIO(b"corrupt"), "bad.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert r3.status_code == 400
    assert r3.get_json()["error"] == "invalid_frame"

    # Malformed JSON body
    r4 = client.post(
        "/api/predict/webcam",
        data="{not-valid-json",
        content_type="application/json",
    )
    assert r4.status_code == 400
    assert r4.get_json()["error"] == "missing_frame"


def test_run_entrypoint_imports_cleanly() -> None:
    import run
    assert run.app is not None
    assert run.app.extensions["inference_service"].health_info()["model_loaded"] is True
