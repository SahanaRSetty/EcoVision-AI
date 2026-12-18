"""Optimizer and learning-rate scheduler factories for EcoVision AI."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


def create_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    optimizer_name: str = "adamw",
) -> Optimizer:
    """Create optimizer over trainable parameters only."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters.")

    name = optimizer_name.lower()
    if name == "adamw":
        return AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Supported: adamw")


def create_scheduler(
    optimizer: Optimizer,
    scheduler_name: str = "reduce_on_plateau",
    epochs: int = 15,
    factor: float = 0.5,
    patience: int = 2,
    min_lr: float = 1e-6,
) -> ReduceLROnPlateau | CosineAnnealingLR | None:
    """Create learning-rate scheduler."""
    name = scheduler_name.lower()
    if name == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=factor,
            patience=patience,
            min_lr=min_lr,
        )
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    if name == "none":
        return None
    raise ValueError(
        f"Unsupported scheduler '{scheduler_name}'. Supported: reduce_on_plateau, cosine, none"
    )
