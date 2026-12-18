"""Comprehensive classification metrics for EcoVision AI test evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_full_evaluation_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall, macro, weighted, and per-class classification metrics."""
    labels = list(range(len(class_names)))
    per_prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    supports = [sum(1 for t in y_true if t == idx) for idx in labels]
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(per_prec[idx]), 6),
            "recall": round(float(per_rec[idx]), 6),
            "f1": round(float(per_f1[idx]), 6),
            "support": int(supports[idx]),
        }

    return {
        "total_samples": len(y_true),
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "weighted_precision": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "weighted_recall": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "per_class": per_class,
    }


def save_metrics_csv(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Save summary and per-class test metrics to a clean CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "metric", "value", "support"])
        for key in (
            "test_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
        ):
            writer.writerow(["overall", key, metrics[key], metrics["total_samples"]])

        for cls_name, cls_vals in metrics["per_class"].items():
            for m_key in ("precision", "recall", "f1"):
                writer.writerow([cls_name, m_key, cls_vals[m_key], cls_vals["support"]])
    return path
