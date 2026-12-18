"""Single-pass untouched test set evaluation for EcoVision AI."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import CLASS_NAMES, WasteDataset
from src.data.preprocessing import get_eval_transform
from src.evaluation.classification_report import (
    plot_training_curves,
    save_classification_report,
)
from src.evaluation.confusion_matrix import generate_confusion_matrix
from src.evaluation.metrics import compute_full_evaluation_metrics, save_metrics_csv
from src.models.model_factory import load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "exp_02_resnet18_class_weighted"
    / "checkpoints"
    / "best_model.pth"
)
DEFAULT_TEST_MANIFEST = PROJECT_ROOT / "data" / "splits" / "test.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"
DEFAULT_FINAL_MODEL_COPY = PROJECT_ROOT / "models" / "checkpoints" / "best_model.pth"
DEFAULT_HISTORY_JSON = (
    PROJECT_ROOT / "experiments" / "exp_02_resnet18_class_weighted" / "history.json"
)


def evaluate_on_test_set(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    test_manifest: Path = DEFAULT_TEST_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    final_model_copy: Path | None = DEFAULT_FINAL_MODEL_COPY,
    history_json_path: Path | None = DEFAULT_HISTORY_JSON,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Verify checkpoint, run single evaluation pass on test.csv, and save all reports."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_manifest.exists():
        raise FileNotFoundError(f"Test manifest not found: {test_manifest}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(checkpoint_path, device=device)

    ckpt_classes = list(meta["class_names"])
    expected_classes = list(CLASS_NAMES)
    if ckpt_classes != expected_classes:
        raise ValueError(
            f"Class mapping mismatch: checkpoint={ckpt_classes} vs expected={expected_classes}"
        )

    image_size = int(meta["image_size"])
    norm = meta["normalization"]
    transform = get_eval_transform(
        image_size=image_size,
        mean=tuple(norm["mean"]),
        std=tuple(norm["std"]),
    )

    test_ds = WasteDataset(test_manifest, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    y_true: list[int] = []
    y_pred: list[int] = []
    misclassified: list[dict[str, Any]] = []

    sample_offset = 0
    eval_start = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).cpu()
            preds = torch.argmax(probs, dim=1).tolist()
            labels_list = labels.tolist()

            for i, (true_idx, pred_idx) in enumerate(zip(labels_list, preds)):
                y_true.append(true_idx)
                y_pred.append(pred_idx)
                if true_idx != pred_idx:
                    img_path, _ = test_ds.samples[sample_offset + i]
                    prob_row = probs[i].tolist()
                    misclassified.append(
                        {
                            "filename": img_path.name,
                            "path": str(img_path),
                            "true_class": ckpt_classes[true_idx],
                            "predicted_class": ckpt_classes[pred_idx],
                            "predicted_confidence": round(float(prob_row[pred_idx]), 6),
                            "true_class_probability": round(float(prob_row[true_idx]), 6),
                        }
                    )
            sample_offset += len(labels_list)

    eval_duration = round(time.time() - eval_start, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_full_evaluation_metrics(y_true, y_pred, ckpt_classes)
    cm_info = generate_confusion_matrix(y_true, y_pred, ckpt_classes, output_dir)
    report_text, report_path = save_classification_report(
        y_true, y_pred, ckpt_classes, output_dir
    )
    curves = (
        plot_training_curves(history_json_path, output_dir)
        if history_json_path is not None
        else {}
    )

    mis_json = output_dir / "misclassified_images.json"
    mis_json.write_text(json.dumps(misclassified, indent=2), encoding="utf-8")

    mis_csv = output_dir / "misclassified_images.csv"
    with mis_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "filename",
            "path",
            "true_class",
            "predicted_class",
            "predicted_confidence",
            "true_class_probability",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(misclassified)

    metrics_csv_path = save_metrics_csv(metrics, output_dir / "test_metrics.csv")

    if final_model_copy is not None and checkpoint_path.resolve() != final_model_copy.resolve():
        final_model_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint_path, final_model_copy)

    full_payload = {
        "checkpoint_evaluated": str(checkpoint_path),
        "final_model_copy": str(final_model_copy) if final_model_copy else None,
        "arch": meta["arch"],
        "best_epoch": meta["epoch"],
        "class_names": ckpt_classes,
        "preprocessing": {"image_size": image_size, "normalization": norm},
        "validation_metrics_from_checkpoint": meta.get("best_val_metrics", {}),
        "test_metrics": metrics,
        "confusion_matrix": cm_info["matrix"],
        "misclassified_count": len(misclassified),
        "evaluation_duration_sec": eval_duration,
        "hardware": {
            "device": str(device),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
        "artifacts": {
            "test_metrics_csv": str(metrics_csv_path),
            "classification_report_txt": str(report_path),
            "confusion_matrix_png": cm_info["png_path"],
            "confusion_matrix_csv": cm_info["csv_path"],
            "misclassified_json": str(mis_json),
            "misclassified_csv": str(mis_csv),
            **curves,
        },
    }

    metrics_json_path = output_dir / "test_metrics.json"
    metrics_json_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")

    print("=== EcoVision AI — Untouched Test Set Evaluation ===")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test Samples: {metrics['total_samples']} | Misclassified: {len(misclassified)}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)")
    print(f"Macro Precision: {metrics['macro_precision']:.4f} | Macro Recall: {metrics['macro_recall']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted Precision: {metrics['weighted_precision']:.4f} | Weighted Recall: {metrics['weighted_recall']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Evaluation Duration: {eval_duration}s")
    print("\nClassification Report:\n" + report_text)

    return full_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate final EcoVision AI model on test.csv.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--final-model-copy", type=Path, default=DEFAULT_FINAL_MODEL_COPY)
    parser.add_argument("--history-json", type=Path, default=DEFAULT_HISTORY_JSON)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_on_test_set(
        checkpoint_path=args.checkpoint,
        test_manifest=args.test_manifest,
        output_dir=args.output_dir,
        final_model_copy=args.final_model_copy,
        history_json_path=args.history_json,
        batch_size=args.batch_size,
    )
