"""Data validation utilities for EcoVision AI.

Provides functions to validate individual images, compute content hashes,
and verify split manifest integrity (file existence and zero cross-split leakage).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError

EXPECTED_CLASSES: tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of raw file bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pixel_sha256(img: Image.Image) -> str:
    """Compute SHA-256 hash of decoded RGB pixel array and shape."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def validate_image_file(path: Path) -> tuple[bool, str | None]:
    """Verify that a file is a readable, non-corrupted image.

    Returns:
        (is_valid, error_message)
    """
    if not path.exists() or not path.is_file():
        return False, f"File does not exist: {path}"
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc)


def load_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    """Read a split manifest CSV into a list of row dicts."""
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def verify_splits_integrity(
    manifest_paths: dict[str, Path],
    root_dir: Path | None = None,
) -> dict[str, object]:
    """Verify all manifest paths exist and no duplicate hashes leak across splits.

    Args:
        manifest_paths: Mapping of split name (e.g. 'train', 'val', 'test') to CSV path.
        root_dir: Optional base directory if manifest 'relative_path' is used.

    Returns:
        Summary dict with existence checks and cross-split overlap counts.
    """
    split_byte_hashes: dict[str, set[str]] = {}
    split_pixel_hashes: dict[str, set[str]] = {}
    missing_files: list[str] = []
    split_counts: dict[str, int] = {}

    for split_name, m_path in manifest_paths.items():
        rows = load_manifest_rows(m_path)
        split_counts[split_name] = len(rows)
        b_hashes: set[str] = set()
        p_hashes: set[str] = set()

        for row in rows:
            img_path = Path(row["path"])
            if not img_path.is_absolute() and root_dir is not None:
                img_path = root_dir / img_path
            if not img_path.exists() or not img_path.is_file():
                missing_files.append(f"{split_name}: {img_path}")
                continue
            b_hashes.add(compute_file_sha256(img_path))
            with Image.open(img_path) as img:
                p_hashes.add(compute_pixel_sha256(img))

        split_byte_hashes[split_name] = b_hashes
        split_pixel_hashes[split_name] = p_hashes

    overlaps: dict[str, dict[str, int]] = {}
    names: list[str] = list(manifest_paths.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}_vs_{b}"] = {
                "byte_hash_overlap": len(split_byte_hashes[a] & split_byte_hashes[b]),
                "pixel_hash_overlap": len(split_pixel_hashes[a] & split_pixel_hashes[b]),
            }

    return {
        "split_counts": split_counts,
        "missing_files_count": len(missing_files),
        "missing_files": missing_files,
        "overlaps": overlaps,
        "is_clean": len(missing_files) == 0
        and all(
            v["byte_hash_overlap"] == 0 and v["pixel_hash_overlap"] == 0
            for v in overlaps.values()
        ),
    }
