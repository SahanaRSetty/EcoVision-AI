"""CLI entry point for training EcoVision AI models."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.dataset import create_dataloaders
from src.models.model_factory import SUPPORTED_ARCHITECTURES, create_model
from src.training.loss import compute_class_weights_from_manifest, create_loss_function
from src.training.optimizer import create_optimizer, create_scheduler
from src.training.trainer import Trainer, set_seed


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EcoVision AI waste classifier.")
    parser.add_argument("--experiment-id", type=str, required=True)
    parser.add_argument("--arch", type=str, default="resnet18", choices=SUPPORTED_ARCHITECTURES)
    parser.add_argument("--splits-dir", type=str, default=str(PROJECT_ROOT / "data" / "splits"))
    parser.add_argument("--experiments-dir", type=str, default=str(PROJECT_ROOT / "experiments"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--unfreeze-last-n-blocks", type=int, default=None)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--scheduler", type=str, default="reduce_on_plateau")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_dir = Path(args.splits_dir)
    experiment_dir = Path(args.experiments_dir) / args.experiment_id
    if experiment_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists: {experiment_dir}. "
            "Use a unique --experiment-id to avoid overwriting previous experiments."
        )

    loaders = create_dataloaders(
        splits_dir=splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = create_model(
        arch=args.arch,
        num_classes=6,
        pretrained=True,
        dropout=args.dropout,
        freeze_backbone=args.freeze_backbone,
        unfreeze_last_n_blocks=args.unfreeze_last_n_blocks,
    )
    total_params, trainable_params = model.count_parameters()

    class_weights = (
        compute_class_weights_from_manifest(splits_dir / "train.csv", num_classes=6)
        if args.use_class_weights
        else None
    )
    criterion = create_loss_function(
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        device=device,
    )
    optimizer = create_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = create_scheduler(optimizer, scheduler_name=args.scheduler, epochs=args.epochs)

    config = {
        **vars(args),
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
    }

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        experiment_dir=experiment_dir,
        config=config,
        device=device,
        early_stopping_patience=args.patience,
    )
    trainer.fit(loaders["train"], loaders["val"], epochs=args.epochs)


if __name__ == "__main__":
    main()
