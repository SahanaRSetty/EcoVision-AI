"""PyTorch Dataset and DataLoader utilities for EcoVision AI."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import get_train_transform
from src.data.data_validation import EXPECTED_CLASSES
from src.data.preprocessing import DEFAULT_IMAGE_SIZE, get_eval_transform

CLASS_NAMES: tuple[str, ...] = tuple(sorted(EXPECTED_CLASSES))
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class WasteDataset(Dataset):
    """Dataset backed by a split manifest CSV (train.csv, val.csv, or test.csv)."""

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.labels: list[int] = []

        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = Path(row["path"])
                class_name = row["class_name"]
                if class_name not in CLASS_TO_IDX:
                    raise ValueError(f"Unknown class name in manifest: {class_name}")
                label = CLASS_TO_IDX[class_name]
                self.samples.append((img_path, label))
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        if not img_path.exists():
            raise FileNotFoundError(f"Image file missing: {img_path}")
        try:
            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to load image {img_path}: {exc}") from exc

        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            tensor = get_eval_transform()(rgb_img)

        return tensor, label


def create_dataloaders(
    splits_dir: str | Path,
    batch_size: int = 16,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 0,
    sampler: torch.utils.data.Sampler | None = None,
) -> dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from split manifest CSVs."""
    splits_path = Path(splits_dir)
    train_ds = WasteDataset(splits_path / "train.csv", transform=get_train_transform(image_size))
    val_ds = WasteDataset(splits_path / "val.csv", transform=get_eval_transform(image_size))
    test_ds = WasteDataset(splits_path / "test.csv", transform=get_eval_transform(image_size))

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        ),
    }
