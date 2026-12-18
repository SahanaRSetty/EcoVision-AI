"""Automated tests for EcoVision AI Phase 10 frontend dashboard & upload UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import create_app

APP_JS = Path(r"D:\EcoVision\app\static\js\app.js")
STYLES_CSS = Path(r"D:\EcoVision\app\static\css\styles.css")


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def test_dashboard_html_served_with_required_elements(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "EcoVision AI" in html
    for category in ("Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"):
        assert category in html
    for element_id in (
        "drop-zone",
        "file-input",
        "browse-btn",
        "image-preview",
        "predict-btn",
        "result-class",
        "result-confidence",
        "probability-bars",
        "low-confidence-warning",
        "history-tbody",
        "export-csv-btn",
        "clear-history-btn",
    ):
        assert f'id="{element_id}"' in html


def test_static_assets_served(client) -> None:
    css_resp = client.get("/static/css/styles.css")
    assert css_resp.status_code == 200
    assert "--primary" in css_resp.get_data(as_text=True)

    js_resp = client.get("/static/js/app.js")
    assert js_resp.status_code == 200
    assert "/api/predict" in js_resp.get_data(as_text=True)


def test_frontend_js_uses_safe_dom_updates_and_valid_structure() -> None:
    js_text = APP_JS.read_text(encoding="utf-8")
    assert "innerHTML" not in js_text
    assert "localStorage" in js_text
    assert "exportHistoryCsv" in js_text
    assert "/api/health" in js_text
    assert "/api/predict" in js_text
    assert "isPredicting" in js_text


def test_webcam_ui_and_js_cleanup_locking_present(client) -> None:
    html = client.get("/").get_data(as_text=True)
    for element_id in (
        "tab-upload-btn",
        "tab-webcam-btn",
        "panel-upload",
        "panel-webcam",
        "webcam-video",
        "webcam-canvas",
        "webcam-status-badge",
        "webcam-error",
        "start-camera-btn",
        "stop-camera-btn",
        "webcam-interval-select",
    ):
        assert f'id="{element_id}"' in html

    js_text = APP_JS.read_text(encoding="utf-8")
    assert "navigator.mediaDevices.getUserMedia" in js_text
    assert "/api/predict/webcam" in js_text
    assert "isWebcamPredicting" in js_text
    assert "AbortController" in js_text
    assert "track.stop()" in js_text
    assert "beforeunload" in js_text
    assert "shouldRecordWebcamHistory" in js_text
    assert "cameraSessionToken" in js_text
    assert "clearImageBtn.disabled" in js_text
    assert "switchInputMode" in js_text


def test_webcam_canvas_jpeg_encoding_matches_upload(client) -> None:
    import base64
    import csv
    import io
    from PIL import Image
    from src.data.dataset import CLASS_NAMES

    with Path(r"D:\EcoVision\data\splits\val.csv").open("r", encoding="utf-8", newline="") as f:
        sample_path = Path(next(csv.DictReader(f))["path"])

    # Simulate browser canvas.toDataURL("image/jpeg", 0.85)
    with Image.open(sample_path) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        jpeg_bytes = buf.getvalue()

    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
    wc_resp = client.post("/api/predict/webcam", json={"image": data_url})
    assert wc_resp.status_code == 200
    wc_data = wc_resp.get_json()
    assert wc_data["source"] == "webcam"
    assert wc_data["predicted_class"] in CLASS_NAMES

    up_resp = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(jpeg_bytes), "canvas_frame.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert up_resp.status_code == 200
    up_data = up_resp.get_json()
    assert wc_data["predicted_class"] == up_data["predicted_class"]
    for cls in CLASS_NAMES:
        assert abs(wc_data["probabilities"][cls] - up_data["probabilities"][cls]) < 0.01


def test_history_persistence_validation_csv_and_deduplication() -> None:
    import subprocess

    js_script = r'''
    const assert = require('assert');
    const store = {};
    global.window = {
      localStorage: {
        getItem: (k) => (k in store ? store[k] : null),
        setItem: (k, v) => { store[k] = String(v); },
        removeItem: (k) => { delete store[k]; },
      },
    };
    const app = require('D:/EcoVision/app/static/js/app.js');

    // 1. Unique IDs
    const id1 = app.generatePredictionId();
    const id2 = app.generatePredictionId();
    assert.ok(id1 && id2 && id1 !== id2);

    // 2. Entry validation
    const validUpload = {
      id: id1,
      timestamp: new Date().toISOString(),
      source: 'upload',
      filename: 'bottle, "1".jpg',
      predicted_class: 'glass',
      confidence_percent: 94.25,
      inference_duration_ms: 42.1,
    };
    assert.strictEqual(app.isValidHistoryEntry(validUpload), true);
    assert.strictEqual(app.isValidHistoryEntry(null), false);
    assert.strictEqual(app.isValidHistoryEntry({ ...validUpload, predicted_class: 'unknown' }), false);
    assert.strictEqual(app.isValidHistoryEntry({ ...validUpload, confidence_percent: 150 }), false);
    assert.strictEqual(app.isValidHistoryEntry({ ...validUpload, timestamp: 'bad-date' }), false);

    // 3. Persistence & filtering invalid entries from localStorage (simulates refresh)
    store[app.STORAGE_KEY] = JSON.stringify([validUpload, { bad: true }]);
    const loaded = app.loadHistory();
    assert.strictEqual(loaded.length, 1);
    assert.strictEqual(loaded[0].id, id1);

    // 4. Unavailable / full localStorage fallback
    global.window.localStorage.setItem = () => { throw new Error('QuotaExceededError'); };
    app.saveHistory([validUpload]);
    global.window.localStorage.getItem = () => { throw new Error('SecurityError'); };
    assert.strictEqual(app.loadHistory().length, 1);

    // 5. Clear history
    app.clearHistoryStorage();
    assert.strictEqual(app.loadHistory().length, 0);

    // 6. Webcam duplicate prevention
    assert.strictEqual(app.shouldRecordWebcamHistory('plastic'), true);
    assert.strictEqual(app.shouldRecordWebcamHistory('plastic'), false);
    assert.strictEqual(app.shouldRecordWebcamHistory('metal'), true);

    // 7. CSV escaping & empty handling
    assert.strictEqual(app.escapeCsvCell('a,b'), '"a,b"');
    assert.strictEqual(app.escapeCsvCell('say "hi"'), '"say ""hi"""');
    const csv = app.buildHistoryCsvContent([validUpload]);
    assert.ok(csv.includes('id,timestamp,timestamp_local,source,filename,predicted_class,confidence_percent,inference_duration_ms'));
    assert.ok(csv.includes('"bottle, ""1"".jpg"'));
    assert.strictEqual(app.buildHistoryCsvContent([]).split('\n').length, 1);
    '''

    proc = subprocess.run(
        ["node", "-e", js_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
    assert "window.confirm" in APP_JS.read_text(encoding="utf-8")
