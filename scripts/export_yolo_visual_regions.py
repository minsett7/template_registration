#!/usr/bin/env python3
"""Export reviewed Label Studio visual-region annotations to YOLO detection data.

The evaluation manifest supplies the page-image order and family-level split
metadata. Only the first-model visual classes are exported; semantic labels and
relationships remain in the source annotation/template records.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]

CLASSES = [
    "INPUT_LINE",
    "TEXT_INPUT_BOX",
    "MULTILINE_BOX",
    "CHECKBOX",
    "RADIO_BUTTON",
    "TABLE",
    "SIGNATURE_AREA",
]
CLASS_IDS = {name: index for index, name in enumerate(CLASSES)}
MANIFEST_SPLITS = {"development": "train", "held_out": "test"}
VALID_SPLITS = {"train", "val", "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "yolo_visual_regions")
    parser.add_argument("--overwrite", action="store_true", help="Replace a previously generated output directory.")
    parser.add_argument("--train-form-id", action="append", default=[], help="Form ID for the training split; repeatable.")
    parser.add_argument("--val-form-id", action="append", default=[], help="Form ID for the validation split; repeatable.")
    parser.add_argument("--test-form-id", action="append", default=[], help="Form ID for the test split; repeatable.")
    return parser.parse_args()


def selected_splits(args: argparse.Namespace, forms: list[dict[str, Any]]) -> dict[str, str]:
    explicit: dict[str, str] = {}
    for split, ids in (("train", args.train_form_id), ("val", args.val_form_id), ("test", args.test_form_id)):
        for form_id in ids:
            if form_id in explicit:
                raise ValueError(f"Form ID {form_id!r} was assigned to both {explicit[form_id]!r} and {split!r}.")
            explicit[form_id] = split
    known_ids = {str(item["form_id"]) for item in forms}
    unknown = sorted(set(explicit) - known_ids)
    if unknown:
        raise ValueError(f"Unknown form IDs: {', '.join(unknown)}")
    if explicit:
        return explicit
    return {
        str(item["form_id"]): MANIFEST_SPLITS.get(str(item.get("split")), "train")
        for item in forms
    }


def annotation_results(task: dict[str, Any]) -> list[dict[str, Any]]:
    annotations = task.get("annotations") or task.get("completions") or []
    usable = [item for item in annotations if not item.get("was_cancelled", False)]
    if not usable:
        return []
    # Label Studio commonly stores one reviewed annotation per task. Prefer the
    # latest item if a task has been corrected and exported multiple times.
    chosen = sorted(usable, key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""))[-1]
    return list(chosen.get("result") or [])


def yolo_rows(results: Iterable[dict[str, Any]], counters: Counter[str]) -> list[str]:
    rows: list[str] = []
    for result in results:
        if result.get("type") != "rectanglelabels":
            continue
        value = result.get("value") or {}
        labels = value.get("rectanglelabels") or []
        if len(labels) != 1:
            counters["skipped_missing_or_multiple_label"] += 1
            continue
        label = str(labels[0])
        if label not in CLASS_IDS:
            counters[f"skipped_{label}"] += 1
            continue
        try:
            x, y = float(value["x"]), float(value["y"])
            width, height = float(value["width"]), float(value["height"])
        except (KeyError, TypeError, ValueError):
            counters["skipped_invalid_geometry"] += 1
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(100.0, x + width), min(100.0, y + height)
        if x2 <= x1 or y2 <= y1:
            counters["skipped_non_positive_geometry"] += 1
            continue
        x_center = ((x1 + x2) / 2.0) / 100.0
        y_center = ((y1 + y2) / 2.0) / 100.0
        normalized_width = (x2 - x1) / 100.0
        normalized_height = (y2 - y1) / 100.0
        rows.append(f"{CLASS_IDS[label]} {x_center:.6f} {y_center:.6f} {normalized_width:.6f} {normalized_height:.6f}")
        counters[label] += 1
    return rows


def prepare_output(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise ValueError(f"Output directory is not empty: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)
    for split in sorted(VALID_SPLITS):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(output_dir: Path) -> None:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    content = (
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        f"{names}\n"
    )
    (output_dir / "dataset.yaml").write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    forms = list(manifest.get("forms") or [])
    if not forms:
        raise ValueError(f"No forms found in {manifest_path}")
    split_by_id = selected_splits(args, forms)
    exported_forms = [item for item in forms if str(item["form_id"]) in split_by_id]
    if not exported_forms:
        raise ValueError("No forms were selected for export.")

    family_splits: dict[str, set[str]] = defaultdict(set)
    for form in exported_forms:
        form_id = str(form["form_id"])
        family_splits[str(form["form_family"])].add(split_by_id[form_id])
    mixed_families = {family: values for family, values in family_splits.items() if len(values) > 1}
    if mixed_families:
        detail = "; ".join(f"{family}: {sorted(values)}" for family, values in mixed_families.items())
        raise ValueError(f"A form family cannot span dataset splits: {detail}")

    output_dir = args.output_dir.resolve()
    prepare_output(output_dir, args.overwrite)
    counters: Counter[str] = Counter()
    pages_by_split: Counter[str] = Counter()
    form_records: list[dict[str, Any]] = []

    for form in exported_forms:
        form_id = str(form["form_id"])
        split = split_by_id[form_id]
        annotation_path = ROOT / str(form["annotation_source"])
        images = [ROOT / str(value) for value in form.get("page_images") or []]
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Annotation file is missing for {form_id}: {annotation_path}")
        missing_images = [str(path) for path in images if not path.is_file()]
        if missing_images:
            raise FileNotFoundError(f"Image file(s) missing for {form_id}: {', '.join(missing_images)}")
        tasks = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        if not isinstance(tasks, list) or len(tasks) != len(images):
            raise ValueError(
                f"{form_id}: annotation task count ({len(tasks) if isinstance(tasks, list) else 'not a list'}) "
                f"does not match page image count ({len(images)})."
            )

        exported_pages = []
        for page_number, (task, image_path) in enumerate(zip(tasks, images), start=1):
            rows = yolo_rows(annotation_results(task), counters)
            image_name = f"{form_id}_page_{page_number}{image_path.suffix.lower()}"
            label_name = f"{form_id}_page_{page_number}.txt"
            shutil.copy2(image_path, output_dir / "images" / split / image_name)
            (output_dir / "labels" / split / label_name).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            pages_by_split[split] += 1
            exported_pages.append({"page": page_number, "image": image_name, "objects": len(rows)})
        form_records.append({"form_id": form_id, "form_family": form["form_family"], "split": split, "pages": exported_pages})

    write_dataset_yaml(output_dir)
    report = {
        "source_manifest": str(manifest_path),
        "classes": {str(index): name for index, name in enumerate(CLASSES)},
        "pages_by_split": dict(sorted(pages_by_split.items())),
        "object_counts": dict(sorted(counters.items())),
        "forms": form_records,
        "notes": [
            "Only first-model visual classes were exported.",
            "Skipped_* counts describe semantic labels or invalid visual annotations excluded from YOLO labels.",
            "Review family-level split choices before training.",
        ],
    }
    (output_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {sum(pages_by_split.values())} pages to {output_dir}")
    print("Pages by split: " + ", ".join(f"{name}={pages_by_split[name]}" for name in sorted(pages_by_split)))
    print("Objects: " + ", ".join(f"{name}={counters[name]}" for name in CLASSES))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
