"""Classification report and training curve visualization for EcoVision AI."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report


def save_classification_report(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_dir: str | Path,
) -> tuple[str, Path]:
    """Generate and save sklearn text classification report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_path = out_dir / "classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    return report_text, report_path


def plot_training_curves(
    history_json_path: str | Path,
    output_dir: str | Path,
) -> dict[str, str]:
    """Plot training/validation loss and validation accuracy/macro-F1 curves."""
    h_path = Path(history_json_path)
    if not h_path.exists():
        return {}

    history = json.loads(h_path.read_text(encoding="utf-8"))
    if not history:
        return {}

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    val_acc = [row["val_accuracy"] * 100.0 for row in history]
    val_f1 = [row["val_macro_f1"] * 100.0 for row in history]

    # Loss plot
    fig1, ax1 = plt.subplots(figsize=(8, 5), dpi=150)
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    loss_png = out_dir / "loss_curve.png"
    fig1.savefig(loss_png)
    plt.close(fig1)

    # Validation Accuracy & Macro F1 plot
    fig2, ax2 = plt.subplots(figsize=(8, 5), dpi=150)
    ax2.plot(epochs, val_acc, marker="o", label="Validation Accuracy (%)")
    ax2.plot(epochs, val_f1, marker="s", label="Validation Macro F1 (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Validation Accuracy and Macro F1")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    acc_png = out_dir / "accuracy_curve.png"
    fig2.savefig(acc_png)
    plt.close(fig2)

    return {"loss_curve": str(loss_png), "accuracy_curve": str(acc_png)}
