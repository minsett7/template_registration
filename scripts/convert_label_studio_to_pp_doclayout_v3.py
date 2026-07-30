#!/usr/bin/env python3
"""Convert validated Label Studio form annotations to PP-DocLayoutV3 COCO.

The converter is driven by the frozen dataset scope, family-level split
manifest, dataset registry, and class map. It exports standardized full-page
PNG images, identical ``images_mask`` copies, and COCO instance-segmentation
JSON files with consecutive ``read_order`` values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import fitz
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "pp_doclayout_v3" / "05_paddlex_exports" / "v1"


@dataclass(frozen=True)
class Region:
    region_id: str
    source_label: str
    x_percent: float
    y_percent: float
    width_percent: float
    height_percent: float
    original_width: int
    original_height: int

    @property
    def area_percent(self) -> float:
        return self.width_percent * self.height_percent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "configs" / "pp_doclayout_v3" / "dataset_registry.v1.json",
    )
    parser.add_argument(
        "--scope",
        type=Path,
        default=ROOT / "configs" / "pp_doclayout_v3" / "dataset_scope.v1.json",
    )
    parser.add_argument(
        "--class-map",
        type=Path,
        default=ROOT / "configs" / "pp_doclayout_v3" / "class_map.v1.json",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=ROOT
        / "data"
        / "pp_doclayout_v3"
        / "04_split_manifests"
        / "real_family_split_v1.json",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--target-width",
        type=int,
        default=1190,
        help="Standardized output width in pixels; aspect ratio is preserved.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting converter-owned files with the same names.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_page_number(task: dict[str, Any], task_index: int) -> int:
    value = task.get("data", {}).get("page_number")
    if isinstance(value, int):
        return value
    name = unquote(
        str(
            task.get("data", {}).get("source_filename")
            or task.get("data", {}).get("image")
            or ""
        )
    )
    patterns = [
        r"page[_\s(.-]*(\d+)",
        r"form-(\d+)\.png",
        r"-(\d+)\s*-\s*copy",
    ]
    for pattern in patterns:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return task_index


def submitted_annotation(task: dict[str, Any]) -> dict[str, Any]:
    annotations = [
        item for item in task.get("annotations", []) if not item.get("was_cancelled")
    ]
    if len(annotations) != 1:
        raise ValueError(
            f"Task {task.get('id')} must contain exactly one submitted annotation; "
            f"found {len(annotations)}."
        )
    return annotations[0]


def parse_regions(task: dict[str, Any]) -> list[Region]:
    annotation = submitted_annotation(task)
    regions: list[Region] = []
    for result in annotation.get("result", []):
        if result.get("type") != "rectanglelabels":
            continue
        value = result.get("value", {})
        labels = value.get("rectanglelabels") or []
        if len(labels) != 1:
            raise ValueError(
                f"Region {result.get('id')} in task {task.get('id')} must have one label."
            )
        region = Region(
            region_id=str(result.get("id") or ""),
            source_label=str(labels[0]),
            x_percent=float(value.get("x", 0)),
            y_percent=float(value.get("y", 0)),
            width_percent=float(value.get("width", 0)),
            height_percent=float(value.get("height", 0)),
            original_width=int(result.get("original_width") or 0),
            original_height=int(result.get("original_height") or 0),
        )
        if (
            not region.region_id
            or region.width_percent <= 0
            or region.height_percent <= 0
            or region.original_width <= 0
            or region.original_height <= 0
        ):
            raise ValueError(
                f"Region {region.region_id!r} in task {task.get('id')} has invalid geometry."
            )
        regions.append(region)
    if not regions:
        raise ValueError(f"Task {task.get('id')} contains no rectangle annotations.")
    dimensions = {
        (region.original_width, region.original_height) for region in regions
    }
    if len(dimensions) != 1:
        raise ValueError(
            f"Task {task.get('id')} contains inconsistent original dimensions: "
            f"{sorted(dimensions)}"
        )
    return regions


def local_task_image(task: dict[str, Any]) -> Path | None:
    value = str(task.get("data", {}).get("image") or "")
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.path == "/data/local-files/":
        query = parse_qs(parsed.query)
        candidates = query.get("d") or []
        if candidates:
            path = resolve_from_root(unquote(candidates[0]))
            if path.is_file():
                return path
    direct = resolve_from_root(unquote(value))
    return direct if direct.is_file() else None


def load_registry_page(
    form: dict[str, Any], page_number: int, target_width: int
) -> tuple[Image.Image, str]:
    source_files = form.get("source_files") or []
    if form.get("source_format") == "page_images":
        if not 1 <= page_number <= len(source_files):
            raise ValueError(
                f"{form['form_id']} page {page_number} has no registered source image."
            )
        path = resolve_from_root(source_files[page_number - 1]["path"])
        with Image.open(path) as opened:
            return opened.convert("RGB").copy(), str(path.relative_to(ROOT))

    if len(source_files) != 1:
        raise ValueError(
            f"{form['form_id']} must have exactly one registered PDF source."
        )
    path = resolve_from_root(source_files[0]["path"])
    with fitz.open(path) as document:
        if not 1 <= page_number <= document.page_count:
            raise ValueError(
                f"{form['form_id']} PDF has no page {page_number}."
            )
        page = document[page_number - 1]
        scale = target_width / page.rect.width
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        mode = "RGB" if pixmap.n == 3 else "RGBA"
        rendered = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
        return rendered.convert("RGB"), str(path.relative_to(ROOT))


def load_page_image(
    task: dict[str, Any],
    form: dict[str, Any],
    page_number: int,
    target_width: int,
    regions: list[Region],
) -> tuple[Image.Image, str]:
    task_path = local_task_image(task)
    if task_path:
        with Image.open(task_path) as opened:
            image = opened.convert("RGB").copy()
        source = str(task_path.relative_to(ROOT))
    else:
        image, source = load_registry_page(form, page_number, target_width)

    annotation_ratio = regions[0].original_width / regions[0].original_height
    image_ratio = image.width / image.height
    relative_difference = abs(image_ratio / annotation_ratio - 1.0)
    if relative_difference > 0.01:
        raise ValueError(
            f"{form['form_id']} page {page_number} image aspect ratio "
            f"{image.width}x{image.height} does not match annotation dimensions "
            f"{regions[0].original_width}x{regions[0].original_height}."
        )

    target_height = max(1, round(image.height * target_width / image.width))
    if image.width != target_width:
        image = image.resize(
            (target_width, target_height), resample=Image.Resampling.LANCZOS
        )
    return image, source


def contains(outer: Region, inner: Region, margin: float = 0.15) -> bool:
    outer_x2 = outer.x_percent + outer.width_percent
    outer_y2 = outer.y_percent + outer.height_percent
    inner_center_x = inner.x_percent + inner.width_percent / 2
    inner_center_y = inner.y_percent + inner.height_percent / 2
    return (
        outer.x_percent - margin <= inner_center_x <= outer_x2 + margin
        and outer.y_percent - margin <= inner_center_y <= outer_y2 + margin
    )


def reading_order(regions: list[Region]) -> list[Region]:
    """Return deterministic reading bands with left-to-right ordering."""
    if not regions:
        return []
    tolerance = max(
        0.5,
        min(2.0, median(region.height_percent for region in regions) * 0.5),
    )
    by_top = sorted(
        regions,
        key=lambda item: (
            item.y_percent,
            item.x_percent,
            -item.area_percent,
            item.region_id,
        ),
    )
    bands: list[list[Region]] = []
    for region in by_top:
        if not bands:
            bands.append([region])
            continue
        anchor = min(item.y_percent for item in bands[-1])
        if region.y_percent <= anchor + tolerance:
            bands[-1].append(region)
        else:
            bands.append([region])

    ordered: list[Region] = []
    for band in bands:
        band.sort(
            key=lambda item: (
                item.x_percent,
                -sum(
                    1
                    for candidate in band
                    if candidate is not item and contains(item, candidate)
                ),
                -item.area_percent,
                item.y_percent,
                item.region_id,
            )
        )
        ordered.extend(band)
    return ordered


def clipped_bbox(region: Region, width: int, height: int) -> list[float]:
    x1 = max(0.0, min(float(width), region.x_percent / 100 * width))
    y1 = max(0.0, min(float(height), region.y_percent / 100 * height))
    x2 = max(
        0.0,
        min(float(width), (region.x_percent + region.width_percent) / 100 * width),
    )
    y2 = max(
        0.0,
        min(
            float(height),
            (region.y_percent + region.height_percent) / 100 * height,
        ),
    )
    if x2 - x1 < 0.5 or y2 - y1 < 0.5:
        raise ValueError(
            f"Region {region.region_id} becomes degenerate after pixel conversion."
        )
    return [
        round(x1, 3),
        round(y1, 3),
        round(x2 - x1, 3),
        round(y2 - y1, 3),
    ]


def polygon_from_bbox(bbox: list[float]) -> list[list[float]]:
    x, y, width, height = bbox
    x2, y2 = x + width, y + height
    return [
        [
            round(x, 3),
            round(y, 3),
            round(x2, 3),
            round(y, 3),
            round(x2, 3),
            round(y2, 3),
            round(x, 3),
            round(y2, 3),
        ]
    ]


def output_name(split: str, form_id: str, page_number: int) -> str:
    return f"{split}_{form_id}_page_{page_number:03d}.png"


def ensure_output(output: Path, overwrite: bool) -> tuple[Path, Path, Path]:
    images = output / "images"
    images_mask = output / "images_mask"
    annotations = output / "annotations"
    owned_json = [
        annotations / "instance_train.json",
        annotations / "instance_val.json",
        annotations / "instance_test.json",
        output / "conversion_report.json",
    ]
    existing = [path for path in owned_json if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Converter output already exists; rerun with --overwrite only after "
            f"reviewing these files: {existing}"
        )
    for directory in (images, images_mask, annotations):
        directory.mkdir(parents=True, exist_ok=True)
    return images, images_mask, annotations


def categories_payload(class_map: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": int(item["id"]),
            "name": str(item["name"]),
            "supercategory": "form_region",
        }
        for item in class_map["categories"]
    ]


def validate_payload(payload: dict[str, Any], expected_counts: dict[str, int]) -> None:
    categories = {int(item["id"]): item["name"] for item in payload["categories"]}
    images = {int(item["id"]): item for item in payload["images"]}
    if len(images) != len(payload["images"]):
        raise ValueError("Duplicate COCO image IDs.")
    counts: Counter[str] = Counter({name: 0 for name in categories.values()})
    grouped: dict[int, list[int]] = {}
    annotation_ids: set[int] = set()
    for annotation in payload["annotations"]:
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise ValueError(f"Duplicate COCO annotation ID: {annotation_id}")
        annotation_ids.add(annotation_id)
        image_id = int(annotation["image_id"])
        if image_id not in images:
            raise ValueError(f"Annotation {annotation_id} has unknown image_id.")
        category_id = int(annotation["category_id"])
        if category_id not in categories:
            raise ValueError(f"Annotation {annotation_id} has unknown category_id.")
        bbox = annotation["bbox"]
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError(f"Annotation {annotation_id} has invalid bbox.")
        image = images[image_id]
        if (
            bbox[0] < 0
            or bbox[1] < 0
            or bbox[0] + bbox[2] > image["width"] + 0.01
            or bbox[1] + bbox[3] > image["height"] + 0.01
        ):
            raise ValueError(f"Annotation {annotation_id} exceeds image bounds.")
        segmentation = annotation.get("segmentation")
        if (
            not isinstance(segmentation, list)
            or len(segmentation) != 1
            or len(segmentation[0]) != 8
        ):
            raise ValueError(f"Annotation {annotation_id} has invalid segmentation.")
        if not isinstance(annotation.get("read_order"), int):
            raise ValueError(f"Annotation {annotation_id} has invalid read_order.")
        grouped.setdefault(image_id, []).append(annotation["read_order"])
        counts[categories[category_id]] += 1

    for image_id, values in grouped.items():
        if sorted(values) != list(range(len(values))):
            raise ValueError(
                f"Image {image_id} read_order is not consecutive from zero."
            )
    normalized_expected = {
        str(name): int(value) for name, value in expected_counts.items()
    }
    if dict(sorted(counts.items())) != dict(sorted(normalized_expected.items())):
        raise ValueError(
            "Converted class counts differ from the split manifest. "
            f"Expected {normalized_expected}, found {dict(counts)}."
        )


def main() -> int:
    args = parse_args()
    if args.target_width < 256:
        raise ValueError("--target-width must be at least 256 pixels.")

    registry = read_json(args.registry)
    scope = read_json(args.scope)
    class_map = read_json(args.class_map)
    split_manifest = read_json(args.split_manifest)
    images_dir, masks_dir, annotations_dir = ensure_output(
        args.output, args.overwrite
    )

    registry_forms = {item["form_id"]: item for item in registry["forms"]}
    scoped_ids = {item["form_id"] for item in scope["included_forms"]}
    source_to_category: dict[str, tuple[int, str]] = {}
    for category in class_map["categories"]:
        for source_label in category["source_labels"]:
            if source_label in source_to_category:
                raise ValueError(f"Source label mapped twice: {source_label}")
            source_to_category[source_label] = (
                int(category["id"]),
                str(category["name"]),
            )
    excluded_labels = {
        item["source_label"] for item in class_map.get("excluded_labels", [])
    }
    categories = categories_payload(class_map)
    split_file_names = {
        "train": "instance_train.json",
        "validation": "instance_val.json",
        "test": "instance_test.json",
    }
    report: dict[str, Any] = {
        "dataset_version": scope["dataset_version"],
        "target_width": args.target_width,
        "class_map": display_path(args.class_map),
        "split_manifest": display_path(args.split_manifest),
        "splits": {},
    }
    all_assigned_ids: set[str] = set()
    total_selected = 0
    total_ignored = 0

    for split, file_name in split_file_names.items():
        split_spec = split_manifest["splits"][split]
        payload: dict[str, Any] = {
            "info": {
                "description": f"PP-DocLayoutV3 real-form Dataset v1 ({split})",
                "version": "1.0",
                "source": "Validated Label Studio annotations",
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": categories,
        }
        annotation_id = 1
        split_counts: Counter[str] = Counter(
            {item["name"]: 0 for item in categories}
        )
        ignored_counts: Counter[str] = Counter()
        split_pages: list[dict[str, Any]] = []

        for form_spec in split_spec["forms"]:
            form_id = form_spec["form_id"]
            if form_id in all_assigned_ids:
                raise ValueError(f"Form is assigned to multiple splits: {form_id}")
            all_assigned_ids.add(form_id)
            if form_id not in scoped_ids:
                raise ValueError(f"Split contains out-of-scope form: {form_id}")
            form = registry_forms.get(form_id)
            if form is None:
                raise ValueError(f"Unknown registry form: {form_id}")
            annotation_path = resolve_from_root(form["annotation_source"])
            tasks = read_json(annotation_path)
            page_tasks: dict[int, dict[str, Any]] = {}
            for task_index, task in enumerate(tasks, start=1):
                page_number = infer_page_number(task, task_index)
                if page_number in page_tasks:
                    raise ValueError(
                        f"{form_id} has duplicate annotation tasks for page {page_number}."
                    )
                page_tasks[page_number] = task

            for page_number in form_spec["selected_pages"]:
                if page_number not in page_tasks:
                    raise ValueError(
                        f"{form_id} has no annotation task for selected page {page_number}."
                    )
                task = page_tasks[page_number]
                regions = parse_regions(task)
                selected = [
                    region
                    for region in regions
                    if region.source_label in source_to_category
                ]
                unknown = sorted(
                    {
                        region.source_label
                        for region in regions
                        if region.source_label not in source_to_category
                        and region.source_label not in excluded_labels
                    }
                )
                if unknown:
                    raise ValueError(
                        f"{form_id} page {page_number} has unmapped labels: {unknown}"
                    )
                for region in regions:
                    if region.source_label in excluded_labels:
                        ignored_counts[region.source_label] += 1

                image, source_image = load_page_image(
                    task, form, page_number, args.target_width, regions
                )
                image_id = len(payload["images"]) + 1
                name = output_name(split, form_id, page_number)
                image_path = images_dir / name
                mask_path = masks_dir / name
                if (image_path.exists() or mask_path.exists()) and not args.overwrite:
                    raise FileExistsError(
                        f"Output page already exists: {image_path} or {mask_path}"
                    )
                image.save(image_path, format="PNG", optimize=True)
                shutil.copy2(image_path, mask_path)
                image_record = {
                    "id": image_id,
                    "file_name": name,
                    "width": image.width,
                    "height": image.height,
                    "form_id": form_id,
                    "form_family": form["form_family"],
                    "page_number": page_number,
                    "split": split,
                    "group_id": form["form_family"],
                }
                payload["images"].append(image_record)

                for order, region in enumerate(reading_order(selected)):
                    category_id, category_name = source_to_category[
                        region.source_label
                    ]
                    bbox = clipped_bbox(region, image.width, image.height)
                    payload["annotations"].append(
                        {
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": bbox,
                            "segmentation": polygon_from_bbox(bbox),
                            "area": round(bbox[2] * bbox[3], 3),
                            "iscrowd": 0,
                            "read_order": order,
                            "source_region_id": region.region_id,
                            "source_label": region.source_label,
                        }
                    )
                    annotation_id += 1
                    split_counts[category_name] += 1

                split_pages.append(
                    {
                        "file_name": name,
                        "form_id": form_id,
                        "form_family": form["form_family"],
                        "page_number": page_number,
                        "source_image": source_image,
                        "source_annotation": str(annotation_path.relative_to(ROOT)),
                        "selected_regions": len(selected),
                        "ignored_regions": len(regions) - len(selected),
                        "width": image.width,
                        "height": image.height,
                        "sha256": sha256(image_path),
                    }
                )

        expected_counts = split_spec["class_instance_counts"]
        validate_payload(payload, expected_counts)
        annotation_output = annotations_dir / file_name
        annotation_output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        total_selected += len(payload["annotations"])
        total_ignored += sum(ignored_counts.values())
        report["splits"][split] = {
            "annotation_file": display_path(annotation_output),
            "image_count": len(payload["images"]),
            "annotation_count": len(payload["annotations"]),
            "class_instance_counts": dict(sorted(split_counts.items())),
            "ignored_source_label_counts": dict(sorted(ignored_counts.items())),
            "pages": split_pages,
            "sha256": sha256(annotation_output),
        }

    if all_assigned_ids != scoped_ids:
        raise ValueError(
            "Not every scoped form was assigned exactly once. "
            f"Missing: {sorted(scoped_ids - all_assigned_ids)}"
        )
    expected_selected = int(class_map["export_policy"]["selected_region_count"])
    expected_ignored = int(class_map["export_policy"]["ignored_region_count"])
    if total_selected != expected_selected or total_ignored != expected_ignored:
        raise ValueError(
            "Overall exported/ignored counts differ from the class map. "
            f"Selected {total_selected}/{expected_selected}, "
            f"ignored {total_ignored}/{expected_ignored}."
        )
    report["totals"] = {
        "image_count": sum(item["image_count"] for item in report["splits"].values()),
        "annotation_count": total_selected,
        "ignored_region_count": total_ignored,
        "category_count": len(categories),
    }
    report_path = args.output / "conversion_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Converted {report['totals']['image_count']} full pages, "
        f"{total_selected} annotations, and {len(categories)} classes."
    )
    for split, item in report["splits"].items():
        print(
            f"{split}: {item['image_count']} pages, "
            f"{item['annotation_count']} annotations -> {item['annotation_file']}"
        )
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
