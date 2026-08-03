#!/usr/bin/env python3
"""Run the selected PP-DocLayoutV3 model on a PDF or full-page image.

The pipeline is deliberately CPU-only and writes:

1. ``model_predictions.json`` with all 13 trained classes.
2. ``layout_output.json`` with fillable regions matching the existing
   template-registration layout contract.
3. One rendered page and one review overlay per page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import fitz
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_MODEL_DIR = (
    ROOT / "models" / "pp_doclayout_v3_epoch29_deployment_v1"
)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"
RAW_SCHEMA_PATH = ROOT / "contracts" / "model-predictions.schema.json"
LAYOUT_SCHEMA_PATH = (
    PROJECT_ROOT
    / "configs"
    / "template_registration_contracts"
    / "layout-output.schema.json"
)
COMMON_SCHEMA_PATH = (
    PROJECT_ROOT
    / "configs"
    / "template_registration_contracts"
    / "common.schema.json"
)

MODEL_NAME = "PP-DocLayoutV3"
MODEL_VERSION = "epoch29-selected-v1"
MODEL_CHECKPOINT = "28/28.pdparams"
EXPECTED_LABELS = [
    "form_title",
    "section_header",
    "field_label",
    "instruction",
    "input_line",
    "text_input_box",
    "checkbox",
    "radio_button",
    "table",
    "table_header",
    "table_cell",
    "signature_area",
    "stamp_area",
]
LAYOUT_CLASS_MAP = {
    "input_line": "INPUT_LINE",
    "text_input_box": "TEXT_INPUT_BOX",
    "checkbox": "CHECKBOX",
    "radio_button": "RADIO_BUTTON",
    "table": "TABLE",
    "table_cell": "TABLE_CELL",
    "signature_area": "SIGNATURE_AREA",
    "stamp_area": "STAMP_AREA",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
COLORS = {
    "form_title": "#e63946",
    "section_header": "#d90429",
    "field_label": "#9acd32",
    "instruction": "#ffb703",
    "input_line": "#219ebc",
    "text_input_box": "#fb8500",
    "checkbox": "#8338ec",
    "radio_button": "#7209b7",
    "table": "#3a86ff",
    "table_header": "#4361ee",
    "table_cell": "#4cc9f0",
    "signature_area": "#2a9d8f",
    "stamp_area": "#6c757d",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the selected PP-DocLayoutV3 model on a PDF or page image "
            "using CPU inference."
        )
    )
    parser.add_argument("input", type=Path, help="Input PDF or page image.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Exported inference directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Parent output directory (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional stable document ID. Defaults to a sanitized input stem.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Global confidence threshold from 0 through 1 (default: 0.5).",
    )
    parser.add_argument(
        "--dpi",
        type=float,
        default=144.0,
        help="PDF rendering resolution (default: 144 DPI).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Paddle CPU inference threads (default: up to 8).",
    )
    parser.add_argument(
        "--run-mode",
        choices=("auto", "paddle", "mkldnn"),
        default="auto",
        help="CPU backend. 'auto' lets Paddle choose (default: auto).",
    )
    return parser.parse_args()


def sanitize_document_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return cleaned or "document"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return json_ready(value.tolist())
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def validate_model_dir(model_dir: Path) -> tuple[list[str], dict[int, int]]:
    required = (
        "inference.json",
        "inference.pdiparams",
        "inference.yml",
        "categories.json",
        "metadata.json",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files under {model_dir}: {', '.join(missing)}"
        )

    inference_config = yaml.safe_load(
        (model_dir / "inference.yml").read_text(encoding="utf-8")
    )
    labels = list(inference_config.get("label_list", []))
    if labels != EXPECTED_LABELS:
        raise RuntimeError(
            "Unexpected model labels. Expected "
            f"{EXPECTED_LABELS}, found {labels}."
        )

    categories = json.loads(
        (model_dir / "categories.json").read_text(encoding="utf-8")
    )
    ordered_categories = sorted(categories, key=lambda item: item["id"])
    if [item["name"] for item in ordered_categories] != labels:
        raise RuntimeError(
            "categories.json does not match inference.yml label_list."
        )
    category_id_by_class_id = {
        index: int(item["id"]) for index, item in enumerate(ordered_categories)
    }
    return labels, category_id_by_class_id


def unique_document_dir(output_root: Path, document_id: str) -> Path:
    candidate = output_root / document_id
    if not candidate.exists():
        return candidate
    counter = 2
    while True:
        candidate = output_root / f"{document_id}_run_{counter:02d}"
        if not candidate.exists():
            return candidate
        counter += 1


def prepare_pages(
    input_path: Path,
    pages_dir: Path,
    dpi: float,
) -> tuple[str, list[Path]]:
    suffix = input_path.suffix.lower()
    pages_dir.mkdir(parents=True, exist_ok=True)

    if suffix == ".pdf":
        if dpi <= 0:
            raise ValueError("--dpi must be greater than zero.")
        scale = dpi / 72.0
        rendered: list[Path] = []
        with fitz.open(input_path) as document:
            if document.page_count < 1:
                raise ValueError(f"PDF contains no pages: {input_path}")
            for page_number, page in enumerate(document, start=1):
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(scale, scale),
                    alpha=False,
                )
                page_path = pages_dir / f"page_{page_number:03d}.png"
                pixmap.save(page_path)
                rendered.append(page_path)
        return "pdf", rendered

    if suffix in IMAGE_EXTENSIONS:
        page_path = pages_dir / "page_001.png"
        with Image.open(input_path) as source:
            normalized = ImageOps.exif_transpose(source).convert("RGB")
            normalized.save(page_path, format="PNG")
        return "image", [page_path]

    raise ValueError(
        f"Unsupported input type {suffix!r}. Use PDF, PNG, JPEG, BMP, or TIFF."
    )


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


def rectangle_polygon(bbox: Sequence[float]) -> list[list[float]]:
    x_min, y_min, x_max, y_max = bbox
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]


def normalize_polygon(
    polygon: Iterable[Sequence[float]] | None,
    bbox: Sequence[float],
    width: int,
    height: int,
) -> list[list[float]]:
    if polygon is None:
        return rectangle_polygon(bbox)
    cleaned = [
        [
            round(clamp(point[0], 0, width), 3),
            round(clamp(point[1], 0, height), 3),
        ]
        for point in polygon
        if len(point) >= 2
    ]
    return cleaned if len(cleaned) >= 4 else rectangle_polygon(bbox)


def convert_boxes(
    boxes: Iterable[dict[str, Any]],
    page_id: str,
    width: int,
    height: int,
    category_id_by_class_id: dict[int, int],
) -> list[dict[str, Any]]:
    detections = []
    for fallback_order, raw_box in enumerate(boxes):
        box = json_ready(raw_box)
        class_id = int(box["cls_id"])
        label = str(box["label"])
        if class_id not in category_id_by_class_id:
            raise RuntimeError(f"Unknown model class ID: {class_id}")
        if label != EXPECTED_LABELS[class_id]:
            raise RuntimeError(
                f"Class ID {class_id} should be {EXPECTED_LABELS[class_id]!r}, "
                f"but model returned {label!r}."
            )

        coordinates = [float(value) for value in box["coordinate"]]
        if len(coordinates) != 4:
            raise ValueError(
                f"Expected [xmin, ymin, xmax, ymax], found {coordinates}"
            )
        x_min = round(clamp(coordinates[0], 0, width), 3)
        y_min = round(clamp(coordinates[1], 0, height), 3)
        x_max = round(clamp(coordinates[2], 0, width), 3)
        y_max = round(clamp(coordinates[3], 0, height), 3)
        if x_max <= x_min or y_max <= y_min:
            continue
        bbox = [x_min, y_min, x_max, y_max]
        raw_order = box.get("order")
        read_order = (
            fallback_order if raw_order is None else int(raw_order)
        )
        polygon = normalize_polygon(
            box.get("polygon_points"),
            bbox,
            width,
            height,
        )

        detection_index = len(detections) + 1
        detections.append(
            {
                "detection_id": (
                    f"detection_{page_id}_{detection_index:04d}"
                ),
                "model_class_id": class_id,
                "category_id": category_id_by_class_id[class_id],
                "class_name": label,
                "confidence": round(float(box["score"]), 6),
                "bbox_px": bbox,
                "bbox_normalized": [
                    round(x_min / width, 6),
                    round(y_min / height, 6),
                    round(x_max / width, 6),
                    round(y_max / height, 6),
                ],
                "polygon_px": polygon,
                "read_order": max(0, read_order),
            }
        )
    return detections


def contains_center(outer: Sequence[float], inner: Sequence[float]) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return (
        outer[0] <= center_x <= outer[2]
        and outer[1] <= center_y <= outer[3]
    )


def build_layout_regions(
    detections: Sequence[dict[str, Any]],
    page_id: str,
) -> list[dict[str, Any]]:
    regions = []

    for detection in detections:
        region_type = LAYOUT_CLASS_MAP.get(detection["class_name"])
        if region_type is None:
            continue
        region_id = f"region_{page_id}_{len(regions) + 1:04d}"
        region = {
            "region_id": region_id,
            "region_type": region_type,
            "bbox_px": detection["bbox_px"],
            "polygon_px": detection["polygon_px"],
            "confidence": detection["confidence"],
            "read_order": detection["read_order"],
            "parent_region_id": None,
        }
        regions.append(region)

    tables = [
        region for region in regions if region["region_type"] == "TABLE"
    ]
    for region in regions:
        if region["region_type"] != "TABLE_CELL":
            continue
        containing_tables = [
            table
            for table in tables
            if contains_center(table["bbox_px"], region["bbox_px"])
        ]
        if containing_tables:
            containing_tables.sort(
                key=lambda table: (
                    table["bbox_px"][2] - table["bbox_px"][0]
                )
                * (table["bbox_px"][3] - table["bbox_px"][1])
            )
            region["parent_region_id"] = containing_tables[0]["region_id"]

    return regions


def draw_overlay(
    image_path: Path,
    detections: Sequence[dict[str, Any]],
    output_path: Path,
) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGBA")

    mask_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask_draw = ImageDraw.Draw(mask_layer)
    for detection in detections:
        color = COLORS[detection["class_name"]]
        rgb = tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
        polygon = [
            (float(point[0]), float(point[1]))
            for point in detection["polygon_px"]
        ]
        mask_draw.polygon(polygon, fill=(*rgb, 55), outline=(*rgb, 210))
    image = Image.alpha_composite(image, mask_layer)

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    line_width = max(2, round(max(image.size) * 0.0015))
    for detection in detections:
        bbox = detection["bbox_px"]
        color = COLORS[detection["class_name"]]
        draw.rectangle(bbox, outline=color, width=line_width)
        label = (
            f'{detection["read_order"]} '
            f'{detection["class_name"]} '
            f'{detection["confidence"]:.2f}'
        )
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0] + 6
        text_height = text_bbox[3] - text_bbox[1] + 4
        label_x = bbox[0]
        label_y = max(0, bbox[1] - text_height)
        draw.rectangle(
            [
                label_x,
                label_y,
                min(image.width, label_x + text_width),
                label_y + text_height,
            ],
            fill=color,
        )
        draw.text(
            (label_x + 3, label_y + 1),
            label,
            fill="black",
            font=font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, format="PNG")


def validate_json_documents(
    raw_predictions: dict[str, Any],
    layout_output: dict[str, Any],
) -> None:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    raw_schema = json.loads(RAW_SCHEMA_PATH.read_text(encoding="utf-8"))
    layout_schema = json.loads(LAYOUT_SCHEMA_PATH.read_text(encoding="utf-8"))
    common_schema = json.loads(COMMON_SCHEMA_PATH.read_text(encoding="utf-8"))

    Draft202012Validator(raw_schema).validate(raw_predictions)
    registry = Registry().with_resource(
        "common.schema.json",
        Resource.from_contents(common_schema),
    )
    Draft202012Validator(layout_schema, registry=registry).validate(
        layout_output
    )


def create_cpu_model(
    model_dir: Path,
    cpu_threads: int,
    run_mode: str,
):
    from paddlex import create_model

    engine_config: dict[str, Any] = {
        "device_type": "cpu",
        "cpu_threads": cpu_threads,
        "mkldnn_cache_capacity": 10,
    }
    if run_mode != "auto":
        engine_config["run_mode"] = run_mode

    return create_model(
        model_name=MODEL_NAME,
        model_dir=str(model_dir),
        engine="paddle_static",
        engine_config=engine_config,
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> Path:
    input_path = args.input.resolve()
    model_dir = args.model_dir.resolve()
    output_root = args.output_root.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1.")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be at least 1.")

    _, category_id_by_class_id = validate_model_dir(model_dir)
    document_id = sanitize_document_id(
        args.document_id or input_path.stem
    )
    document_dir = unique_document_dir(output_root, document_id)
    pages_dir = document_dir / "pages"
    overlays_dir = document_dir / "overlays"
    document_dir.mkdir(parents=True, exist_ok=False)

    input_type, page_paths = prepare_pages(input_path, pages_dir, args.dpi)
    print(f"Prepared {len(page_paths)} page(s) in {pages_dir}")

    print(
        f"Loading {MODEL_NAME} on CPU "
        f"({args.cpu_threads} threads, run mode {args.run_mode})..."
    )
    load_started = time.perf_counter()
    model = create_cpu_model(model_dir, args.cpu_threads, args.run_mode)
    model_load_seconds = time.perf_counter() - load_started
    print(f"Model loaded in {model_load_seconds:.2f} seconds")

    raw_pages = []
    layout_pages = []
    detection_counts: Counter[str] = Counter()
    total_inference_seconds = 0.0
    fillable_region_count = 0

    for page_number, page_path in enumerate(page_paths, start=1):
        page_id = f"page_{page_number:03d}"
        with Image.open(page_path) as page_image:
            width, height = page_image.size

        started = time.perf_counter()
        results = list(
            model.predict(
                str(page_path),
                batch_size=1,
                threshold=args.threshold,
            )
        )
        elapsed = time.perf_counter() - started
        total_inference_seconds += elapsed
        if len(results) != 1:
            raise RuntimeError(
                f"Expected one result for {page_path}, found {len(results)}."
            )

        boxes = results[0].get("boxes", [])
        detections = convert_boxes(
            boxes,
            page_id,
            width,
            height,
            category_id_by_class_id,
        )
        regions = build_layout_regions(detections, page_id)
        fillable_region_count += len(regions)
        detection_counts.update(
            detection["class_name"] for detection in detections
        )

        overlay_path = overlays_dir / f"{page_id}_overlay.png"
        draw_overlay(page_path, detections, overlay_path)
        image_hash = sha256_file(page_path)

        raw_pages.append(
            {
                "page_id": page_id,
                "page_number": page_number,
                "image_path": page_path.relative_to(document_dir).as_posix(),
                "overlay_path": overlay_path.relative_to(
                    document_dir
                ).as_posix(),
                "image_sha256": image_hash,
                "width": width,
                "height": height,
                "inference_seconds": round(elapsed, 6),
                "detections": detections,
            }
        )
        layout_pages.append(
            {
                "page_id": page_id,
                "page_number": page_number,
                "image_sha256": image_hash,
                "width": width,
                "height": height,
                "regions": regions,
            }
        )
        print(
            f"Page {page_number}: {len(detections)} detections, "
            f"{len(regions)} fillable regions, {elapsed:.2f} seconds"
        )

    raw_predictions = {
        "schema_version": "1.0.0",
        "document_id": document_id,
        "source": {
            "input_path": str(input_path),
            "input_type": input_type,
        },
        "model": {
            "name": MODEL_NAME,
            "version": MODEL_VERSION,
            "checkpoint": MODEL_CHECKPOINT,
        },
        "inference": {
            "device": "cpu",
            "threshold": args.threshold,
            "cpu_threads": args.cpu_threads,
            "engine": "paddle_static",
            "run_mode": args.run_mode,
            "model_load_seconds": round(model_load_seconds, 6),
        },
        "pages": raw_pages,
        "summary": {
            "page_count": len(raw_pages),
            "detection_count": sum(detection_counts.values()),
            "fillable_region_count": fillable_region_count,
            "detections_by_class": dict(sorted(detection_counts.items())),
            "total_inference_seconds": round(total_inference_seconds, 6),
        },
    }
    layout_output = {
        "schema_version": "1.0.0",
        "document_id": document_id,
        "model": {
            "name": MODEL_NAME,
            "version": MODEL_VERSION,
            "checkpoint": MODEL_CHECKPOINT,
        },
        "pages": layout_pages,
    }

    validate_json_documents(raw_predictions, layout_output)
    raw_path = document_dir / "model_predictions.json"
    layout_path = document_dir / "layout_output.json"
    write_json(raw_path, raw_predictions)
    write_json(layout_path, layout_output)

    print("Schema validation: passed")
    print("Complete predictions:", raw_path)
    print("Fillable layout output:", layout_path)
    print("Review overlays:", overlays_dir)
    print(
        "Total inference time:",
        f"{total_inference_seconds:.2f} seconds",
    )
    return document_dir


def main() -> int:
    args = parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
