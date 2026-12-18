"""Loss functions and training-split class weighting for EcoVision AI."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from src.data.dataset import CLASS_NAMES, CLASS_TO_IDX


def compute_class_weights_from_manifest(
    train_manifest_path: str | Path,
    num_classes: int = 6,
) -> torch.Tensor:
    """Compute balanced class weights strictly from the training split manifest.

    Uses inverse class frequency: total_samples / (num_classes * count_c).
    """
    path = Path(train_manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Training manifest not found: {path}")

    counts: Counter[int] = Counter()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls_name = row["class_name"]
            if cls_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class '{cls_name}' in {path}")
            counts[CLASS_TO_IDX[cls_name]] += 1

    total = sum(counts.values())
    if total == 0:
        raise ValueError(f"Training manifest is empty: {path}")

    weights = []
    for idx in range(num_classes):
        cnt = counts.get(idx, 0)
        if cnt == 0:
            raise ValueError(f"Class '{CLASS_NAMES[idx]}' has 0 samples in {path}")
        weights.append(total / (num_classes * cnt))

    return torch.tensor(weights, dtype=torch.float32)


def create_loss_function(
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Create CrossEntropyLoss with optional training-derived class weights."""
    weight_tensor = class_weights.to(device) if class_weights is not None else None
    return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
