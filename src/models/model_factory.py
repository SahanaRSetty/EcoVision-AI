"""Model factory and checkpoint persistence utilities for EcoVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.data.dataset import CLASS_NAMES, CLASS_TO_IDX
from src.data.preprocessing import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.models.model import WasteClassifier

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "resnet18",
    "mobilenet_v3_large",
    "efficientnet_b0",
)


def create_model(
    arch: str = "resnet18",
    num_classes: int = 6,
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_backbone: bool = False,
    unfreeze_last_n_blocks: int | None = None,
) -> WasteClassifier:
    """Instantiate a WasteClassifier from configuration."""
    return WasteClassifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        unfreeze_last_n_blocks=unfreeze_last_n_blocks,
    )


def save_checkpoint(
    checkpoint_path: str | Path,
    model: WasteClassifier,
    epoch: int,
    best_val_metrics: dict[str, Any],
    training_config: dict[str, Any],
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> Path:
    """Save model weights along with full architecture, preprocessing, and training metadata."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "arch": model.arch,
        "num_classes": model.num_classes,
        "dropout": model.dropout_p,
        "class_names": list(CLASS_NAMES),
        "class_to_idx": dict(CLASS_TO_IDX),
        "image_size": image_size,
        "normalization": {"mean": list(mean), "std": list(std)},
        "epoch": epoch,
        "best_val_metrics": best_val_metrics,
        "training_config": training_config,
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[WasteClassifier, dict[str, Any]]:
    """Load a saved WasteClassifier checkpoint and return (model, metadata)."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = create_model(
        arch=checkpoint["arch"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.2),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
