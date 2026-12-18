"""Reproducible stratified dataset splitting for EcoVision AI.

Creates cleaned train/val/test split manifests (70% / 15% / 15%) from
data/raw/dataset-resized without modifying raw images.
Documents any excluded cross-class duplicate samples explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from src.data.data_validation import (
    EXPECTED_CLASSES,
    compute_file_sha256,
    validate_image_file,
    verify_splits_integrity,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dataset-resized"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "split_distribution.json"

# Cross-class exact duplicates identified during Phase 2 inspection and
# individually verified visually in Phase 3. Preserved in data/raw/, excluded
# from manifests to prevent mislabeling and cross-split leakage.
EXCLUDED_DUPLICATES: dict[tuple[str, str], str] = {
    ("metal", "metal91.jpg"): (
        "Exact duplicate of glass/glass115.jpg; visual inspection confirms a glass bottle."
    ),
    ("glass", "glass176.jpg"): (
        "Exact duplicate of plastic/plastic152.jpg; visual inspection confirms a plastic bottle."
    ),
    ("plastic", "plastic332.jpg"): (
        "Exact duplicate of glass/glass389.jpg; visual inspection confirms a glass bottle."
    ),
}


def collect_clean_samples(
    raw_dir: Path,
    excluded_map: dict[tuple[str, str], str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Collect valid samples from raw_dir, separating explicitly excluded duplicates."""
    if excluded_map is None:
        excluded_map = EXCLUDED_DUPLICATES

    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(EXPECTED_CLASSES))}
    samples: list[dict[str, Any]] = []
    excluded_records: list[dict[str, str]] = []

    for cls in sorted(EXPECTED_CLASSES):
        cls_dir = raw_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Expected class folder missing: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file():
                continue
            key = (cls, img_path.name)
            if key in excluded_map:
                excluded_records.append(
                    {
                        "class": cls,
                        "filename": img_path.name,
                        "path": str(img_path),
                        "reason": excluded_map[key],
                    }
                )
                continue

            is_valid, err = validate_image_file(img_path)
            if not is_valid:
                excluded_records.append(
                    {
                        "class": cls,
                        "filename": img_path.name,
                        "path": str(img_path),
                        "reason": f"Corrupted or unreadable image: {err}",
                    }
                )
                continue

            samples.append(
                {
                    "path": str(img_path),
                    "class_name": cls,
                    "label": class_to_idx[cls],
                    "filename": img_path.name,
                    "sha256": compute_file_sha256(img_path),
                }
            )

    return samples, excluded_records


def write_manifest_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write split manifest rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "class_name", "label", "filename", "sha256"]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute count and percentage breakdown per class for a split."""
    counts = Counter(r["class_name"] for r in rows)
    total = len(rows)
    ordered_counts = {cls: counts.get(cls, 0) for cls in sorted(EXPECTED_CLASSES)}
    percentages = {
        cls: round((cnt / total) * 100, 2) if total else 0.0
        for cls, cnt in ordered_counts.items()
    }
    return {
        "total": total,
        "class_counts": ordered_counts,
        "class_percentages": percentages,
    }


def create_stratified_splits(
    raw_dir: Path = DEFAULT_RAW_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, Any]:
    """Create reproducible stratified 70/15/15 split manifests and distribution report."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    samples, excluded_records = collect_clean_samples(raw_dir)
    labels = [s["label"] for s in samples]

    train_rows, temp_rows = train_test_split(
        samples,
        test_size=(1.0 - train_ratio),
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [r["label"] for r in temp_rows]
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_rows, test_rows = train_test_split(
        temp_rows,
        test_size=relative_test_size,
        stratify=temp_labels,
        random_state=seed,
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest_paths = {
        "train": splits_dir / "train.csv",
        "val": splits_dir / "val.csv",
        "test": splits_dir / "test.csv",
    }
    write_manifest_csv(train_rows, manifest_paths["train"])
    write_manifest_csv(val_rows, manifest_paths["val"])
    write_manifest_csv(test_rows, manifest_paths["test"])

    excluded_path = splits_dir / "excluded_samples.json"
    excluded_path.write_text(json.dumps(excluded_records, indent=2), encoding="utf-8")

    integrity = verify_splits_integrity(manifest_paths)
    if not integrity["is_clean"]:
        raise RuntimeError(f"Split integrity check failed: {integrity}")

    summary = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "raw_dir": str(raw_dir),
        "total_clean_images": len(samples),
        "excluded_count": len(excluded_records),
        "excluded_samples": excluded_records,
        "splits": {
            "train": summarize_split(train_rows),
            "val": summarize_split(val_rows),
            "test": summarize_split(test_rows),
        },
        "integrity_verification": integrity,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified 70/15/15 split manifests.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = create_stratified_splits(
        raw_dir=args.raw_dir,
        splits_dir=args.splits_dir,
        report_path=args.report_path,
        seed=args.seed,
    )
    print("=== Stratified Split Summary ===")
    print(f"Total clean images: {result['total_clean_images']} (excluded: {result['excluded_count']})")
    for split_name, info in result["splits"].items():
        print(f"{split_name}: total={info['total']} | {info['class_counts']}")
    print(f"Integrity clean: {result['integrity_verification']['is_clean']}")
