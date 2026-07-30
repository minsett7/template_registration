"""Build a self-contained PP-DocLayoutV3 dataset folder for Colab.

The package combines validated real training pages with procedural training
pages, while copying the frozen real validation and test splits unchanged.
COCO image and annotation IDs are remapped deterministically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL = REPO_ROOT / "data" / "pp_doclayout_v3" / "05_paddlex_exports" / "v1"
DEFAULT_PROCEDURAL = (
    REPO_ROOT / "data" / "pp_doclayout_v3" / "03_synthetic" / "procedural_v1"
)
DEFAULT_AUGMENTED = (
    REPO_ROOT / "data" / "pp_doclayout_v3" / "03_synthetic" / "augmented_real_v1"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data"
    / "pp_doclayout_v3"
    / "08_colab_packages"
    / "pp_doclayout_v3_baseline_507_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dataset", type=Path, default=DEFAULT_REAL)
    parser.add_argument("--procedural-dataset", type=Path, default=DEFAULT_PROCEDURAL)
    parser.add_argument(
        "--augmented-dataset",
        type=Path,
        default=None,
        help="Optional geometry-aware real-page augmentation dataset.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def category_signature(payload: dict[str, Any]) -> list[tuple[int, str]]:
    return [
        (int(category["id"]), str(category["name"]))
        for category in payload["categories"]
    ]


def class_counts(payload: dict[str, Any]) -> dict[str, int]:
    names = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
    counts = Counter(names.values())
    counts.subtract(names.values())
    for annotation in payload["annotations"]:
        counts[names[int(annotation["category_id"])]] += 1
    return dict(sorted(counts.items()))


def merge_training(
    sources: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    if not sources:
        raise ValueError("At least one training source is required.")
    reference_signature = category_signature(sources[0][1])
    for source_name, source in sources[1:]:
        if category_signature(source) != reference_signature:
            raise ValueError(f"Training category map differs in {source_name}.")
    page_counts = {
        f"{source_name}_pages": len(source["images"])
        for source_name, source in sources
    }
    merged: dict[str, Any] = {
        "info": {
            "description": (
                "PP-DocLayoutV3 training split assembled from validated, "
                "procedural, and optional augmented sources"
            ),
            "version": "1.0.0",
            **page_counts,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": sources[0][1]["categories"],
    }
    next_image_id = 1
    next_annotation_id = 1
    for source_name, source in sources:
        image_id_map: dict[int, int] = {}
        for record in source["images"]:
            old_image_id = int(record["id"])
            image_id_map[old_image_id] = next_image_id
            copied = dict(record)
            copied["id"] = next_image_id
            copied["split"] = "train"
            copied["package_source"] = source_name
            merged["images"].append(copied)
            next_image_id += 1
        for annotation in source["annotations"]:
            copied = dict(annotation)
            copied["id"] = next_annotation_id
            copied["image_id"] = image_id_map[int(annotation["image_id"])]
            merged["annotations"].append(copied)
            next_annotation_id += 1
    return merged


def ensure_new_output(output: Path) -> tuple[Path, Path, Path]:
    if output.exists():
        entries = list(output.iterdir()) if output.is_dir() else [output]
        if entries:
            raise FileExistsError(
                "Refusing to overwrite an existing Colab package: "
                f"{output}. Choose a new versioned --output folder."
            )
    images = output / "images"
    masks = output / "images_mask"
    annotations = output / "annotations"
    for directory in (images, masks, annotations):
        directory.mkdir(parents=True, exist_ok=True)
    return images, masks, annotations


def copy_split_images(
    payload: dict[str, Any],
    source_root: Path,
    package_images: Path,
    package_masks: Path,
) -> None:
    for record in payload["images"]:
        filename = str(record["file_name"])
        source_image = source_root / "images" / filename
        source_mask = source_root / "images_mask" / filename
        if not source_image.is_file() or not source_mask.is_file():
            raise FileNotFoundError(f"Missing image or mask for {filename}")
        target_image = package_images / filename
        target_mask = package_masks / filename
        if target_image.exists() or target_mask.exists():
            raise ValueError(f"Duplicate package filename: {filename}")
        shutil.copy2(source_image, target_image)
        shutil.copy2(source_mask, target_mask)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_payload(payload: dict[str, Any], split_name: str) -> None:
    categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
    images = {int(item["id"]): item for item in payload["images"]}
    if len(images) != len(payload["images"]):
        raise ValueError(f"{split_name}: duplicate image IDs.")
    annotation_ids: set[int] = set()
    grouped: dict[int, list[int]] = defaultdict(list)
    for annotation in payload["annotations"]:
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise ValueError(f"{split_name}: duplicate annotation ID {annotation_id}.")
        annotation_ids.add(annotation_id)
        image_id = int(annotation["image_id"])
        if image_id not in images:
            raise ValueError(f"{split_name}: unknown image ID {image_id}.")
        if int(annotation["category_id"]) not in categories:
            raise ValueError(f"{split_name}: unknown category ID.")
        x, y, width, height = annotation["bbox"]
        image = images[image_id]
        if width <= 0 or height <= 0:
            raise ValueError(f"{split_name}: non-positive bbox.")
        if (
            x < 0
            or y < 0
            or x + width > image["width"] + 0.01
            or y + height > image["height"] + 0.01
        ):
            raise ValueError(f"{split_name}: bbox outside image.")
        polygon = annotation.get("segmentation")
        if (
            not isinstance(polygon, list)
            or len(polygon) != 1
            or len(polygon[0]) != 8
        ):
            raise ValueError(f"{split_name}: invalid rectangular polygon.")
        grouped[image_id].append(int(annotation["read_order"]))
    for image_id, values in grouped.items():
        if sorted(values) != list(range(len(values))):
            raise ValueError(
                f"{split_name}: non-consecutive read_order for image {image_id}."
            )


def validate_package(
    output: Path,
    splits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    filenames_by_split: dict[str, set[str]] = {}
    groups_by_split: dict[str, set[str]] = {}
    checksums: dict[str, str] = {}
    for split_name, payload in splits.items():
        validate_payload(payload, split_name)
        filenames_by_split[split_name] = {
            str(record["file_name"]) for record in payload["images"]
        }
        groups_by_split[split_name] = {
            str(record["group_id"])
            for record in payload["images"]
            if record.get("group_id") is not None
        }
        for filename in filenames_by_split[split_name]:
            image = output / "images" / filename
            mask = output / "images_mask" / filename
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f"Package is missing {filename}.")
            image_hash = sha256(image)
            if image_hash != sha256(mask):
                raise ValueError(f"Image/mask mismatch: {filename}")
            checksums[filename] = image_hash
    split_names = list(splits)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            shared_files = filenames_by_split[left] & filenames_by_split[right]
            if shared_files:
                raise ValueError(
                    f"Filename leakage between {left} and {right}: {shared_files}"
                )
            shared_groups = groups_by_split[left] & groups_by_split[right]
            if shared_groups:
                raise ValueError(
                    f"Group leakage between {left} and {right}: {shared_groups}"
                )
    expected_files = set().union(*filenames_by_split.values())
    actual_images = {path.name for path in (output / "images").glob("*.png")}
    actual_masks = {path.name for path in (output / "images_mask").glob("*.png")}
    if actual_images != expected_files or actual_masks != expected_files:
        raise ValueError("Packaged image inventory differs from split JSON records.")
    return {
        "images": len(expected_files),
        "image_mask_pairs_verified": len(checksums),
        "split_leakage_checks": "passed",
        "checksums_sha256": dict(sorted(checksums.items())),
    }


def package_readme(
    package_name: str,
    real_pages: int,
    procedural_pages: int,
    augmented_pages: int,
) -> str:
    total_training = real_pages + procedural_pages + augmented_pages
    prefix = "pp_doclayout_v3_"
    suffix = (
        package_name[len(prefix) :]
        if package_name.startswith(prefix)
        else package_name
    )
    package_title = f"PP-DocLayoutV3 {suffix.replace('_', ' ').title()}"
    augmentation_note = (
        "This package includes geometry-aware variants of the real training pages."
        if augmented_pages
        else (
            "This is the baseline package before geometry-aware augmentation of "
            "the real training pages."
        )
    )
    return f"""# {package_title}

This folder is self-contained and may be zipped and uploaded to Google Colab.

## Contents

```text
images/                         # all train, validation, and test page images
images_mask/                    # byte-identical image copies required by the dataset format
annotations/instance_train.json # {total_training} assembled training pages
annotations/instance_val.json   # 2 untouched Fire Insurance pages
annotations/instance_test.json  # 4 untouched Health Insurance pages
package_manifest.json           # counts, provenance, and SHA-256 verification
```

The validation and test pages are real pages only. Procedural pages are used
only in training. Form families do not cross splits.

Training composition:

- {real_pages} validated real pages;
- {procedural_pages} procedural pages;
- {augmented_pages} geometry-aware real-page variants.

{augmentation_note}

## Create the upload ZIP

From the repository root in PowerShell:

```powershell
Compress-Archive `
  -Path "data\\pp_doclayout_v3\\08_colab_packages\\{package_name}\\*" `
  -DestinationPath "{package_name}.zip"
```

Upload that ZIP to Colab and extract it as one dataset directory. Do not zip
only `images` or only `annotations`; all three data subfolders are required.
"""


def main() -> int:
    args = parse_args()
    real_root = args.real_dataset.resolve()
    procedural_root = args.procedural_dataset.resolve()
    augmented_root = (
        args.augmented_dataset.resolve()
        if args.augmented_dataset is not None
        else None
    )
    output = args.output.resolve()
    package_images, package_masks, annotations_dir = ensure_new_output(output)

    real_train = read_json(real_root / "annotations" / "instance_train.json")
    real_val = read_json(real_root / "annotations" / "instance_val.json")
    real_test = read_json(real_root / "annotations" / "instance_test.json")
    procedural = read_json(
        procedural_root / "annotations" / "instance_procedural.json"
    )
    augmented = (
        read_json(augmented_root / "annotations" / "instance_augmented_real.json")
        if augmented_root is not None
        else None
    )
    reference_signature = category_signature(real_train)
    for name, payload in (
        ("validation", real_val),
        ("test", real_test),
        ("procedural", procedural),
    ):
        if category_signature(payload) != reference_signature:
            raise ValueError(f"Category signature differs in {name}.")
    if augmented is not None and category_signature(augmented) != reference_signature:
        raise ValueError("Category signature differs in augmented real dataset.")

    training_sources = [
        ("real", real_train),
        ("procedural", procedural),
    ]
    if augmented is not None:
        training_sources.append(("augmented_real", augmented))
    train = merge_training(training_sources)
    splits = {"train": train, "validation": real_val, "test": real_test}

    copy_split_images(
        real_train, real_root, package_images, package_masks
    )
    copy_split_images(
        procedural, procedural_root, package_images, package_masks
    )
    if augmented is not None and augmented_root is not None:
        copy_split_images(
            augmented, augmented_root, package_images, package_masks
        )
    copy_split_images(real_val, real_root, package_images, package_masks)
    copy_split_images(real_test, real_root, package_images, package_masks)

    write_json(annotations_dir / "instance_train.json", train)
    write_json(annotations_dir / "instance_val.json", real_val)
    write_json(annotations_dir / "instance_test.json", real_test)

    audit = validate_package(output, splits)
    manifest = {
        "package_name": output.name,
        "package_version": "1.0.0",
        "model": "PP-DocLayoutV3",
        "dataset_type": "COCOInstSegDataset",
        "training_composition": {
            "validated_real_pages": len(real_train["images"]),
            "procedural_pages": len(procedural["images"]),
            "augmented_real_pages": len(augmented["images"]) if augmented else 0,
            "total_pages": len(train["images"]),
        },
        "splits": {
            name: {
                "images": len(payload["images"]),
                "annotations": len(payload["annotations"]),
                "class_counts": class_counts(payload),
            }
            for name, payload in splits.items()
        },
        "sources": {
            "real_dataset": str(real_root),
            "procedural_dataset": str(procedural_root),
            "augmented_real_dataset": (
                str(augmented_root) if augmented_root is not None else None
            ),
        },
        "audit": audit,
    }
    write_json(output / "package_manifest.json", manifest)
    (output / "README.md").write_text(
        package_readme(
            output.name,
            len(real_train["images"]),
            len(procedural["images"]),
            len(augmented["images"]) if augmented else 0,
        ),
        encoding="utf-8",
    )
    print(
        f"Built Colab package at {output}\n"
        f"Train: {len(train['images'])} pages, {len(train['annotations'])} annotations\n"
        f"Validation: {len(real_val['images'])} pages, "
        f"{len(real_val['annotations'])} annotations\n"
        f"Test: {len(real_test['images'])} pages, "
        f"{len(real_test['annotations'])} annotations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
