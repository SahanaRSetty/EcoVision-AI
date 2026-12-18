"""Read-only inspection script for the TrashNet dataset.

Inspects:
- Folder structure and expected 6 classes
- Image counts per class and class imbalance
- Image dimensions, modes, and formats
- Corrupted or unreadable images
- Exact byte duplicates and exact pixel-content duplicates (within & across classes)
- Existing split files and potential duplicate leakage across splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATASET_DIR = DEFAULT_DATA_DIR / "dataset-resized"
EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "reports" / "dataset_inspection.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_pixels(img: Image.Image) -> str:
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def inspect_split_files(
    data_dir: Path,
    filename_to_byte_hash: dict[str, str],
    filename_to_pixel_hash: dict[str, str],
) -> dict[str, Any]:
    split_files = [
        "one-indexed-files-notrash_train.txt",
        "one-indexed-files-notrash_val.txt",
        "one-indexed-files-notrash_test.txt",
        "one-indexed-files.txt",
        "zero-indexed-files.txt",
    ]
    results: dict[str, Any] = {}
    split_entries: dict[str, list[tuple[str, str]]] = {}

    for sf in split_files:
        p = data_dir / sf
        if not p.exists():
            results[sf] = {"exists": False}
            continue
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        entries: list[tuple[str, str]] = []
        label_counts: Counter[str] = Counter()
        prefix_counts: Counter[str] = Counter()
        missing_in_dataset: list[str] = []

        for ln in lines:
            parts = ln.split()
            fname = parts[0]
            label = parts[1] if len(parts) > 1 else "unknown"
            entries.append((fname, label))
            label_counts[label] += 1
            # Infer class prefix from filename (e.g., glass1.jpg -> glass)
            prefix = "".join(ch for ch in Path(fname).stem if not ch.isdigit())
            prefix_counts[prefix] += 1
            if fname not in filename_to_byte_hash:
                missing_in_dataset.append(fname)

        split_entries[sf] = entries
        results[sf] = {
            "exists": True,
            "num_entries": len(entries),
            "label_counts": dict(sorted(label_counts.items())),
            "filename_prefix_counts": dict(sorted(prefix_counts.items())),
            "missing_in_dataset_count": len(missing_in_dataset),
            "missing_in_dataset_sample": missing_in_dataset[:10],
        }

    # Check overlap/leakage across train/val/test notrash splits
    tvt_keys = [
        "one-indexed-files-notrash_train.txt",
        "one-indexed-files-notrash_val.txt",
        "one-indexed-files-notrash_test.txt",
    ]
    if all(k in split_entries for k in tvt_keys):
        sets_by_name = {k: {fn for fn, _ in split_entries[k]} for k in tvt_keys}
        sets_by_byte = {
            k: {filename_to_byte_hash[fn] for fn, _ in split_entries[k] if fn in filename_to_byte_hash}
            for k in tvt_keys
        }
        sets_by_pixel = {
            k: {filename_to_pixel_hash[fn] for fn, _ in split_entries[k] if fn in filename_to_pixel_hash}
            for k in tvt_keys
        }
        pairs = [
            ("train", "val", tvt_keys[0], tvt_keys[1]),
            ("train", "test", tvt_keys[0], tvt_keys[2]),
            ("val", "test", tvt_keys[1], tvt_keys[2]),
        ]
        leakage: dict[str, Any] = {}
        for a_name, b_name, a_key, b_key in pairs:
            leakage[f"{a_name}_vs_{b_name}"] = {
                "filename_overlap": len(sets_by_name[a_key] & sets_by_name[b_key]),
                "byte_hash_overlap": len(sets_by_byte[a_key] & sets_by_byte[b_key]),
                "pixel_hash_overlap": len(sets_by_pixel[a_key] & sets_by_pixel[b_key]),
            }
        results["notrash_split_leakage"] = leakage

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only inspection of TrashNet dataset.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root
    data_dir = source_root / "data" if (source_root / "data").exists() else source_root
    dataset_dir = args.dataset_dir or (data_dir / "dataset-resized")
    output_json = args.output_json

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    subdirs = sorted([d.name for d in DATASET_DIR.iterdir() if d.is_dir()])
    non_dir_items = sorted([f.name for f in DATASET_DIR.iterdir() if not f.is_dir()])

    class_counts: dict[str, int] = {}
    dimensions_counter: Counter[str] = Counter()
    modes_counter: Counter[str] = Counter()
    formats_counter: Counter[str] = Counter()
    extensions_counter: Counter[str] = Counter()

    corrupted_files: list[dict[str, str]] = []
    byte_hash_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    pixel_hash_map: dict[str, list[dict[str, str]]] = defaultdict(list)
    filename_to_byte_hash: dict[str, str] = {}
    filename_to_pixel_hash: dict[str, str] = {}

    total_files = 0
    for cls in subdirs:
        cls_dir = dataset_dir / cls
        files = sorted([f for f in cls_dir.iterdir() if f.is_file()])
        class_counts[cls] = len(files)
        total_files += len(files)

        for fp in files:
            extensions_counter[fp.suffix.lower()] += 1
            b_hash = sha256_file(fp)
            byte_hash_map[b_hash].append({"class": cls, "filename": fp.name, "path": str(fp)})
            filename_to_byte_hash[fp.name] = b_hash

            try:
                with Image.open(fp) as img:
                    img.verify()
                with Image.open(fp) as img:
                    img.load()
                    dimensions_counter[f"{img.width}x{img.height}"] += 1
                    modes_counter[img.mode] += 1
                    formats_counter[str(img.format)] += 1
                    p_hash = sha256_pixels(img)
                    pixel_hash_map[p_hash].append({"class": cls, "filename": fp.name, "path": str(fp)})
                    filename_to_pixel_hash[fp.name] = p_hash
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted_files.append({"class": cls, "filename": fp.name, "error": str(exc)})

    exact_byte_dups = [
        {"sha256": h, "count": len(items), "items": items}
        for h, items in byte_hash_map.items()
        if len(items) > 1
    ]
    exact_pixel_dups = [
        {"pixel_sha256": h, "count": len(items), "items": items}
        for h, items in pixel_hash_map.items()
        if len(items) > 1
    ]
    cross_class_byte_dups = [
        d for d in exact_byte_dups if len({it["class"] for it in d["items"]}) > 1
    ]
    cross_class_pixel_dups = [
        d for d in exact_pixel_dups if len({it["class"] for it in d["items"]}) > 1
    ]

    counts_vals = list(class_counts.values())
    imbalance_ratio = round(max(counts_vals) / min(counts_vals), 3) if counts_vals and min(counts_vals) > 0 else None

    split_analysis = inspect_split_files(data_dir, filename_to_byte_hash, filename_to_pixel_hash)

    report = {
        "source_root": str(source_root),
        "dataset_dir": str(dataset_dir),
        "expected_classes": EXPECTED_CLASSES,
        "found_classes": subdirs,
        "matches_expected_classes": sorted(subdirs) == sorted(EXPECTED_CLASSES),
        "non_dir_items_in_dataset_dir": non_dir_items,
        "total_images": total_files,
        "class_counts": class_counts,
        "class_percentages": {
            k: round((v / total_files) * 100, 2) if total_files else 0.0
            for k, v in class_counts.items()
        },
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "dimensions": dict(dimensions_counter.most_common()),
        "image_modes": dict(modes_counter.most_common()),
        "image_formats": dict(formats_counter.most_common()),
        "file_extensions": dict(extensions_counter.most_common()),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "exact_byte_duplicate_groups": len(exact_byte_dups),
        "exact_byte_duplicate_extra_files": sum(d["count"] - 1 for d in exact_byte_dups),
        "exact_byte_duplicates": exact_byte_dups,
        "exact_pixel_duplicate_groups": len(exact_pixel_dups),
        "exact_pixel_duplicate_extra_files": sum(d["count"] - 1 for d in exact_pixel_dups),
        "exact_pixel_duplicates": exact_pixel_dups,
        "cross_class_byte_duplicates": cross_class_byte_dups,
        "cross_class_pixel_duplicates": cross_class_pixel_dups,
        "existing_splits_analysis": split_analysis,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== TrashNet Dataset Inspection Summary ===")
    print(f"Total images: {total_files}")
    print(f"Classes ({len(subdirs)}): {class_counts}")
    print(f"Imbalance ratio (max/min): {imbalance_ratio}")
    print(f"Dimensions: {dict(dimensions_counter)}")
    print(f"Modes: {dict(modes_counter)} | Formats: {dict(formats_counter)}")
    print(f"Corrupted images: {len(corrupted_files)}")
    print(f"Exact byte duplicate groups: {len(exact_byte_dups)} (extra files: {report['exact_byte_duplicate_extra_files']})")
    print(f"Exact pixel duplicate groups: {len(exact_pixel_dups)} (extra files: {report['exact_pixel_duplicate_extra_files']})")
    print(f"Cross-class byte duplicates: {len(cross_class_byte_dups)} | Cross-class pixel duplicates: {len(cross_class_pixel_dups)}")
    print(f"Report saved to: {output_json}")


if __name__ == "__main__":
    main()
