"""Core training and validation loop for EcoVision AI.

Strictly uses only training and validation splits; never touches the test split.
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data.dataset import CLASS_NAMES
from src.models.model import WasteClassifier
from src.models.model_factory import save_checkpoint
from src.training.callbacks import EarlyStopping


def set_seed(seed: int = 42) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted metrics, and per-class precision/recall/F1."""
    labels = list(range(len(CLASS_NAMES)))
    per_prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class_precision": {
            CLASS_NAMES[i]: round(float(per_prec[i]), 6)
            for i in range(len(CLASS_NAMES))
        },
        "per_class_recall": {
            CLASS_NAMES[i]: round(float(per_rec[i]), 6)
            for i in range(len(CLASS_NAMES))
        },
        "per_class_f1": {
            CLASS_NAMES[i]: round(float(per_f1[i]), 6)
            for i in range(len(CLASS_NAMES))
        },
    }


class Trainer:
    """Manages training, validation, checkpointing, and experiment logging."""

    def __init__(
        self,
        model: WasteClassifier,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: Any | None,
        experiment_dir: str | Path,
        config: dict[str, Any],
        device: str | torch.device = "cpu",
        early_stopping_patience: int = 5,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.experiment_dir = Path(experiment_dir)
        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=1e-4,
            mode="max",
        )
        self.history: list[dict[str, Any]] = []

    def _train_one_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        running_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        return running_loss / max(1, total_samples)

    @torch.no_grad()
    def _validate_one_epoch(self, val_loader: DataLoader) -> tuple[float, dict[str, float]]:
        self.model.eval()
        running_loss = 0.0
        total_samples = 0
        all_preds: list[int] = []
        all_labels: list[int] = []

        for images, labels in val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        val_loss = running_loss / max(1, total_samples)
        metrics = compute_classification_metrics(all_labels, all_preds)
        return val_loss, metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 15,
    ) -> dict[str, Any]:
        """Run training & validation for up to `epochs`, selecting best by val_macro_f1."""
        (self.experiment_dir / "config.json").write_text(
            json.dumps(self.config, indent=2), encoding="utf-8"
        )

        best_epoch = 0
        best_metrics: dict[str, Any] = {}
        best_ckpt_path = self.checkpoints_dir / "best_model.pth"
        last_ckpt_path = self.checkpoints_dir / "last_model.pth"

        start_time = time.time()
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            train_loss = self._train_one_epoch(train_loader)
            val_loss, val_metrics = self._validate_one_epoch(val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]

            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["macro_f1"])
                else:
                    self.scheduler.step()

            is_best = self.early_stopping.step(val_metrics["macro_f1"])
            epoch_duration = round(time.time() - epoch_start, 2)

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
                "val_macro_precision": round(val_metrics["macro_precision"], 6),
                "val_macro_recall": round(val_metrics["macro_recall"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "lr": current_lr,
                "duration_sec": epoch_duration,
                "is_best": is_best,
            }
            self.history.append(record)

            if is_best:
                best_epoch = epoch
                best_metrics = {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    **val_metrics,
                }
                save_checkpoint(
                    best_ckpt_path,
                    self.model,
                    epoch=epoch,
                    best_val_metrics=best_metrics,
                    training_config=self.config,
                )

            save_checkpoint(
                last_ckpt_path,
                self.model,
                epoch=epoch,
                best_val_metrics=best_metrics,
                training_config=self.config,
            )

            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
                f"lr={current_lr:.2e} | {epoch_duration:.1f}s"
                + (" [BEST]" if is_best else "")
            )

            if self.early_stopping.should_stop:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

        total_duration = round(time.time() - start_time, 2)
        self._save_history()

        summary = {
            "experiment_id": self.config.get("experiment_id", self.experiment_dir.name),
            "arch": self.model.arch,
            "epochs_completed": len(self.history),
            "best_epoch": best_epoch,
            "best_val_metrics": best_metrics,
            "best_checkpoint_path": str(best_ckpt_path),
            "total_duration_sec": total_duration,
        }
        (self.experiment_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    def _save_history(self) -> None:
        (self.experiment_dir / "history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )
        if self.history:
            csv_path = self.experiment_dir / "history.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
                writer.writeheader()
                writer.writerows(self.history)
