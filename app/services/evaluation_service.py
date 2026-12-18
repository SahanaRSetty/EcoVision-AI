"""Read-only evaluation artifact loader for EcoVision AI Model Performance Dashboard."""

from __future__ import annotations

import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


def _to_percent(value: float) -> float:
    """Convert a [0, 1] metric to a 2-decimal percentage using half-up rounding."""
    return float((Decimal(str(value)) * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


class EvaluationDataError(RuntimeError):
    """Raised when evaluation artifacts are missing or malformed."""


class EvaluationDataService:
    """Loads verified held-out test metrics and confusion matrix without exposing paths."""

    def __init__(self, evaluation_dir: str | Path | None = None) -> None:
        if evaluation_dir is None:
            project_root = Path(__file__).resolve().parent.parent.parent
            self.evaluation_dir = project_root / "reports" / "evaluation"
        else:
            self.evaluation_dir = Path(evaluation_dir)

    def _load_confusion_matrix_csv(self, csv_path: Path) -> tuple[list[str], list[list[int]]]:
        if not csv_path.exists() or not csv_path.is_file():
            raise EvaluationDataError("Confusion matrix artifact is unavailable.")
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
        except OSError as exc:
            raise EvaluationDataError("Failed to read confusion matrix artifact.") from exc

        if len(rows) < 2:
            raise EvaluationDataError("Confusion matrix CSV has insufficient rows.")

        header_labels = rows[0][1:]
        matrix: list[list[int]] = []
        row_labels: list[str] = []
        for row in rows[1:]:
            if len(row) != len(header_labels) + 1:
                raise EvaluationDataError("Confusion matrix CSV row width mismatch.")
            row_labels.append(row[0])
            try:
                matrix.append([int(val) for val in row[1:]])
            except ValueError as exc:
                raise EvaluationDataError("Confusion matrix CSV contains non-integer values.") from exc

        if row_labels != header_labels:
            raise EvaluationDataError("Confusion matrix CSV row/column labels do not match.")

        return header_labels, matrix

    def get_performance_summary(self) -> dict[str, Any]:
        """Return structured model performance metrics from verified evaluation artifacts."""
        metrics_path = self.evaluation_dir / "test_metrics.json"
        cm_path = self.evaluation_dir / "confusion_matrix.csv"

        if not metrics_path.exists() or not metrics_path.is_file():
            raise EvaluationDataError("Evaluation metrics artifact is unavailable.")

        try:
            raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationDataError("Evaluation metrics artifact is malformed.") from exc

        if not isinstance(raw, dict) or "test_metrics" not in raw:
            raise EvaluationDataError("Evaluation metrics JSON is missing required fields.")

        tm = raw["test_metrics"]
        if not isinstance(tm, dict) or "per_class" not in tm:
            raise EvaluationDataError("Evaluation metrics JSON is missing per_class breakdown.")

        cm_labels, cm_matrix = self._load_confusion_matrix_csv(cm_path)
        class_names = list(raw.get("class_names") or cm_labels)
        if cm_labels != class_names or len(cm_matrix) != len(class_names):
            raise EvaluationDataError("Confusion matrix dimensions do not match class names.")

        total_samples = int(tm["total_samples"])
        misclassified = int(raw.get("misclassified_count", 0))
        correct_count = total_samples - misclassified

        per_class_formatted: list[dict[str, Any]] = []
        for cls_name in class_names:
            cls_stats = tm["per_class"].get(cls_name)
            if not isinstance(cls_stats, dict):
                raise EvaluationDataError(f"Missing per-class metrics for '{cls_name}'.")
            per_class_formatted.append(
                {
                    "class_name": cls_name,
                    "precision_percent": _to_percent(float(cls_stats["precision"])),
                    "recall_percent": _to_percent(float(cls_stats["recall"])),
                    "f1_percent": _to_percent(float(cls_stats["f1"])),
                    "support": int(cls_stats["support"]),
                }
            )

        ckpt_str = str(raw.get("checkpoint_evaluated", ""))
        selected_experiment = "exp_02_resnet18_class_weighted"
        if "exp_02_resnet18_class_weighted" in ckpt_str:
            selected_experiment = "exp_02_resnet18_class_weighted"
        elif "exp_" in ckpt_str:
            for part in Path(ckpt_str).parts:
                if part.startswith("exp_"):
                    selected_experiment = part
                    break

        arch_raw = str(raw.get("arch", "resnet18")).lower()
        arch_display = "ResNet18" if arch_raw == "resnet18" else arch_raw
        img_size = int(raw.get("preprocessing", {}).get("image_size", 224))
        device_raw = str(raw.get("hardware", {}).get("device", "cpu")).upper()

        return {
            "status": "success",
            "evaluation_scope": "Held-out TrashNet test set (not live webcam accuracy)",
            "overall": {
                "test_accuracy_percent": _to_percent(float(tm["test_accuracy"])),
                "macro_precision_percent": _to_percent(float(tm["macro_precision"])),
                "macro_recall_percent": _to_percent(float(tm["macro_recall"])),
                "macro_f1_percent": _to_percent(float(tm["macro_f1"])),
                "weighted_f1_percent": _to_percent(float(tm["weighted_f1"])),
                "total_samples": total_samples,
                "correct_predictions": correct_count,
                "misclassified_predictions": misclassified,
            },
            "per_class": per_class_formatted,
            "confusion_matrix": {
                "labels": cm_labels,
                "matrix": cm_matrix,
            },
            "model_info": {
                "architecture": arch_display,
                "num_classes": len(class_names),
                "input_size": f"{img_size} × {img_size}",
                "preprocessing": "ImageNet normalization",
                "training_approach": "Transfer learning",
                "inference_device": device_raw,
                "selected_experiment": selected_experiment,
                "best_epoch": int(raw.get("best_epoch", 14)),
            },
        }
