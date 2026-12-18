"""Automated tests for EcoVision AI Feature 2: Model Performance Dashboard."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from app import create_app
from src.data.dataset import CLASS_NAMES

EVAL_DIR = Path(r"D:\EcoVision\reports\evaluation")


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def test_model_performance_endpoint_matches_artifacts(client) -> None:
    resp = client.get("/api/model-performance")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert "Held-out TrashNet test set" in data["evaluation_scope"]

    # Ensure no filesystem paths exposed
    raw_text = resp.get_data(as_text=True)
    assert "D:\\" not in raw_text
    assert "C:\\" not in raw_text
    assert "best_model.pth" not in raw_text

    # Compare overall metrics against test_metrics.json
    raw_json = json.loads((EVAL_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    tm = raw_json["test_metrics"]
    ov = data["overall"]
    assert ov["test_accuracy_percent"] == 92.88
    assert ov["macro_precision_percent"] == 93.33
    assert ov["macro_recall_percent"] == 92.68
    assert ov["macro_f1_percent"] == 92.83
    assert ov["weighted_f1_percent"] == 92.93
    assert ov["total_samples"] == 379
    assert ov["correct_predictions"] == 352
    assert ov["misclassified_predictions"] == 27

    # Per-class breakdown
    per_class = data["per_class"]
    assert [row["class_name"] for row in per_class] == list(CLASS_NAMES)
    for row in per_class:
        src = tm["per_class"][row["class_name"]]
        assert abs(row["precision_percent"] - src["precision"] * 100.0) < 0.01
        assert abs(row["recall_percent"] - src["recall"] * 100.0) < 0.01
        assert abs(row["f1_percent"] - src["f1"] * 100.0) < 0.01
        assert row["support"] == src["support"]

    # Confusion matrix matches confusion_matrix.csv
    with (EVAL_DIR / "confusion_matrix.csv").open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))
    expected_labels = csv_rows[0][1:]
    expected_matrix = [[int(x) for x in r[1:]] for r in csv_rows[1:]]
    assert data["confusion_matrix"]["labels"] == expected_labels
    assert data["confusion_matrix"]["matrix"] == expected_matrix
    assert len(expected_matrix) == 6 and all(len(r) == 6 for r in expected_matrix)

    # Model info
    info = data["model_info"]
    assert info["architecture"] == "ResNet18"
    assert info["num_classes"] == 6
    assert info["input_size"] == "224 × 224"
    assert info["preprocessing"] == "ImageNet normalization"
    assert info["training_approach"] == "Transfer learning"
    assert info["inference_device"] == "CPU"
    assert info["selected_experiment"] == "exp_02_resnet18_class_weighted"


def test_missing_or_malformed_evaluation_files_handled_safely(tmp_path: Path) -> None:
    # Missing directory
    app_missing = create_app(
        {
            "TESTING": True,
            "DEFER_MODEL_LOAD": True,
            "EVALUATION_DIR": tmp_path / "nonexistent",
        }
    )
    r1 = app_missing.test_client().get("/api/model-performance")
    assert r1.status_code == 503
    assert r1.get_json()["error"] == "evaluation_unavailable"

    # Malformed JSON
    bad_dir = tmp_path / "bad_eval"
    bad_dir.mkdir()
    (bad_dir / "test_metrics.json").write_text("{not-valid-json", encoding="utf-8")
    (bad_dir / "confusion_matrix.csv").write_text("true\\pred,a\na,1\n", encoding="utf-8")
    app_bad = create_app(
        {
            "TESTING": True,
            "DEFER_MODEL_LOAD": True,
            "EVALUATION_DIR": bad_dir,
        }
    )
    r2 = app_bad.test_client().get("/api/model-performance")
    assert r2.status_code == 503
    assert r2.get_json()["error"] == "evaluation_unavailable"


def test_model_performance_frontend_elements_present(client) -> None:
    html = client.get("/").get_data(as_text=True)
    assert "Model Performance" in html
    for el_id in (
        "model-performance-section",
        "perf-kpi-grid",
        "perf-per-class-tbody",
        "perf-cm-table",
        "perf-model-info",
    ):
        assert f'id="{el_id}"' in html

    js_text = Path(r"D:\EcoVision\app\static\js\app.js").read_text(encoding="utf-8")
    assert "/api/model-performance" in js_text
    assert "renderModelPerformance" in js_text
    assert "innerHTML" not in js_text
