"""Automated tests for EcoVision AI model architecture and checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset import CLASS_NAMES
from src.models.model_factory import create_model, load_checkpoint, save_checkpoint


def test_resnet18_output_shape_six_classes() -> None:
    model = create_model(arch="resnet18", num_classes=6, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 6)


def test_configurable_layer_freezing() -> None:
    # Full fine-tuning
    m_full = create_model(arch="resnet18", num_classes=6, pretrained=False, freeze_backbone=False)
    total_full, train_full = m_full.count_parameters()
    assert total_full == train_full

    # Frozen backbone (only fc head trainable)
    m_frozen = create_model(arch="resnet18", num_classes=6, pretrained=False, freeze_backbone=True)
    total_frozen, train_frozen = m_frozen.count_parameters()
    assert train_frozen < total_frozen
    assert train_frozen == (512 * 6 + 6)

    # Partial unfreeze (last 1 block = layer4 + fc)
    m_partial = create_model(
        arch="resnet18",
        num_classes=6,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_last_n_blocks=1,
    )
    _, train_partial = m_partial.count_parameters()
    assert train_partial > train_frozen
    assert train_partial < total_full


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    model = create_model(arch="resnet18", num_classes=6, pretrained=False, dropout=0.2)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        orig_logits = model(x)

    ckpt_path = tmp_path / "test_best.pth"
    save_checkpoint(
        ckpt_path,
        model=model,
        epoch=3,
        best_val_metrics={"epoch": 3, "macro_f1": 0.81},
        training_config={"experiment_id": "unit_test", "lr": 1e-4},
    )
    assert ckpt_path.exists()

    loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["arch"] == "resnet18"
    assert meta["num_classes"] == 6
    assert meta["class_names"] == list(CLASS_NAMES)
    assert meta["image_size"] == 224
    assert meta["best_val_metrics"]["macro_f1"] == 0.81

    with torch.no_grad():
        loaded_logits = loaded_model(x)
    assert torch.allclose(orig_logits, loaded_logits, atol=1e-6)
