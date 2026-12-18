"""Automated tests for EcoVision AI Phase 3 data pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.data_validation import (
    EXPECTED_CLASSES,
    load_manifest_rows,
    validate_image_file,
    verify_splits_integrity,
)
from src.data.dataset import CLASS_NAMES, CLASS_TO_IDX, WasteDataset, create_dataloaders
from src.data.preprocessing import get_eval_transform

SPLITS_DIR = Path(r"D:\EcoVision\data\splits")


def test_class_mapping_deterministic() -> None:
    assert CLASS_NAMES == tuple(sorted(EXPECTED_CLASSES))
    assert len(CLASS_NAMES) == 6
    assert CLASS_TO_IDX == {
        "cardboard": 0,
        "glass": 1,
        "metal": 2,
        "paper": 3,
        "plastic": 4,
        "trash": 5,
    }


def test_manifest_files_and_paths_exist() -> None:
    for split_name in ("train", "val", "test"):
        manifest_path = SPLITS_DIR / f"{split_name}.csv"
        assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
        rows = load_manifest_rows(manifest_path)
        assert len(rows) > 0
        for row in rows:
            img_path = Path(row["path"])
            assert img_path.exists() and img_path.is_file(), f"Missing image: {img_path}"


def test_split_integrity_no_leakage_and_trash_represented() -> None:
    manifest_paths = {
        "train": SPLITS_DIR / "train.csv",
        "val": SPLITS_DIR / "val.csv",
        "test": SPLITS_DIR / "test.csv",
    }
    integrity = verify_splits_integrity(manifest_paths)
    assert integrity["missing_files_count"] == 0
    assert integrity["is_clean"] is True
    for pair_info in integrity["overlaps"].values():
        assert pair_info["byte_hash_overlap"] == 0
        assert pair_info["pixel_hash_overlap"] == 0

    for split_name, m_path in manifest_paths.items():
        rows = load_manifest_rows(m_path)
        classes_present = {r["class_name"] for r in rows}
        assert classes_present == set(EXPECTED_CLASSES), f"Missing classes in {split_name}"
        trash_count = sum(1 for r in rows if r["class_name"] == "trash")
        assert trash_count >= 20, f"Expected >=20 trash samples in {split_name}, got {trash_count}"


def test_waste_dataset_loading_and_transforms() -> None:
    val_ds = WasteDataset(SPLITS_DIR / "val.csv", transform=get_eval_transform(224))
    assert len(val_ds) > 0
    tensor, label = val_ds[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
    assert isinstance(label, int)
    assert 0 <= label < 6


def test_dataloaders_creation() -> None:
    loaders = create_dataloaders(SPLITS_DIR, batch_size=8, image_size=224, num_workers=0)
    assert set(loaders.keys()) == {"train", "val", "test"}
    images, labels = next(iter(loaders["val"]))
    assert images.shape == (8, 3, 224, 224)
    assert labels.shape == (8,)


def test_invalid_and_corrupted_image_handling(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.jpg"
    ok, err = validate_image_file(missing_path)
    assert ok is False
    assert err is not None

    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"not a real jpeg file")
    ok2, err2 = validate_image_file(bad_img)
    assert ok2 is False
    assert err2 is not None

    bad_manifest = tmp_path / "bad_manifest.csv"
    bad_manifest.write_text(
        f"path,class_name,label,filename,sha256\n{bad_img},glass,1,corrupt.jpg,deadbeef\n",
        encoding="utf-8",
    )
    ds = WasteDataset(bad_manifest)
    with pytest.raises(RuntimeError):
        _ = ds[0]
