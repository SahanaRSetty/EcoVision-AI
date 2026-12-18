"""Automated tests for EcoVision AI training pipeline components."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.model_factory import create_model
from src.training.callbacks import EarlyStopping
from src.training.loss import compute_class_weights_from_manifest, create_loss_function
from src.training.optimizer import create_optimizer, create_scheduler
from src.training.trainer import Trainer, set_seed

TRAIN_MANIFEST = Path(r"D:\EcoVision\data\splits\train.csv")


def test_class_weights_from_training_manifest() -> None:
    weights = compute_class_weights_from_manifest(TRAIN_MANIFEST, num_classes=6)
    assert weights.shape == (6,)
    assert torch.all(weights > 0)
    # 'trash' (index 5) is the smallest class, so it must have the largest weight;
    # 'paper' (index 3) is the largest class, so it must have the smallest weight.
    assert int(torch.argmax(weights)) == 5
    assert int(torch.argmin(weights)) == 3

    criterion = create_loss_function(class_weights=weights)
    logits = torch.randn(4, 6)
    targets = torch.tensor([0, 1, 2, 5])
    loss = criterion(logits, targets)
    assert loss.ndim == 0 and float(loss) > 0


def test_reproducibility_with_fixed_seed() -> None:
    set_seed(42)
    m1 = create_model(arch="resnet18", num_classes=6, pretrained=False)
    x1 = torch.randn(2, 3, 224, 224)
    out1 = m1(x1)

    set_seed(42)
    m2 = create_model(arch="resnet18", num_classes=6, pretrained=False)
    x2 = torch.randn(2, 3, 224, 224)
    out2 = m2(x2)

    assert torch.allclose(out1, out2, atol=1e-6)


def test_early_stopping_behavior() -> None:
    es = EarlyStopping(patience=2, min_delta=1e-3, mode="max")
    assert es.step(0.50) is True
    assert es.should_stop is False
    assert es.step(0.49) is False
    assert es.should_stop is False
    assert es.step(0.48) is False
    assert es.should_stop is True


def test_trainer_dry_run_saves_experiment_artifacts(tmp_path: Path) -> None:
    set_seed(42)
    x_train = torch.randn(8, 3, 224, 224)
    y_train = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
    x_val = torch.randn(6, 3, 224, 224)
    y_val = torch.tensor([0, 1, 2, 3, 4, 5])

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=False)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=6, shuffle=False)

    model = create_model(arch="resnet18", num_classes=6, pretrained=False, freeze_backbone=True)
    criterion = create_loss_function()
    optimizer = create_optimizer(model, lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, scheduler_name="reduce_on_plateau", patience=1)

    exp_dir = tmp_path / "exp_dry_run"
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        experiment_dir=exp_dir,
        config={"experiment_id": "exp_dry_run", "arch": "resnet18", "batch_size": 4},
        device="cpu",
        early_stopping_patience=3,
    )
    summary = trainer.fit(train_loader, val_loader, epochs=2)

    assert summary["epochs_completed"] == 2
    assert (exp_dir / "config.json").exists()
    assert (exp_dir / "history.json").exists()
    assert (exp_dir / "history.csv").exists()
    assert (exp_dir / "summary.json").exists()
    assert (exp_dir / "checkpoints" / "best_model.pth").exists()
    assert (exp_dir / "checkpoints" / "last_model.pth").exists()

    history = json.loads((exp_dir / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert "val_macro_f1" in history[0]
