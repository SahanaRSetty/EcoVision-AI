"""Confusion matrix computation and visualization for EcoVision AI."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def generate_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_dir: str | Path,
) -> dict[str, object]:
    """Compute confusion matrix and save heatmap PNG + CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    csv_path = out_dir / "confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for idx, name in enumerate(class_names):
            writer.writerow([name, *cm[idx].tolist()])

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("EcoVision AI — Test Set Confusion Matrix", fontsize=13)
    plt.tight_layout()

    png_path = out_dir / "confusion_matrix.png"
    fig.savefig(png_path)
    plt.close(fig)

    return {
        "matrix": cm.tolist(),
        "csv_path": str(csv_path),
        "png_path": str(png_path),
    }
