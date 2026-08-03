#!/usr/bin/env python3
"""Enrich PP-DocLayoutV3 output with table cells and Burmese/English OCR.

The command can run the existing layout model from a PDF/image or reuse an
existing layout run. It writes a VLM-ready JSON document and review overlays
without modifying the original model predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_LAYOUT_MODEL = ROOT / "models" / "pp_doclayout_v3_epoch29_deployment_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"
PIPELINE_SCHEMA = ROOT / "contracts" / "document-pipeline.schema.json"
PADDLEX_CACHE = ROOT / "models" / "paddlex_cache"

os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "bos")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PADDLEX_CACHE))

TABLE_MODELS = {
    "wired": "RT-DETR-L_wired_table_cell_det",
    "wireless": "RT-DETR-L_wireless_table_cell_det",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run layout, table-cell detection, and eng+mya OCR on a document."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="Input PDF or image. Omit only when --layout-run is supplied.",
    )
    parser.add_argument(
        "--layout-run",
        type=Path,
        help="Reuse a directory containing model_predictions.json and pages/.",
    )
    parser.add_argument("--layout-model-dir", type=Path, default=DEFAULT_LAYOUT_MODEL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--document-id", default=None)
    parser.add_argument("--layout-threshold", type=float, default=0.5)
    parser.add_argument("--dpi", type=float, default=144.0)
    parser.add_argument("--cpu-threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--run-mode", choices=("auto", "paddle", "mkldnn"), default="auto"
    )
    parser.add_argument(
        "--table-model",
        choices=("wired", "wireless", "none"),
        default="wired",
        help="Specialized table-cell model (default: wired).",
    )
    parser.add_argument("--table-threshold", type=float, default=0.3)
    parser.add_argument("--table-padding", type=int, default=8)
    parser.add_argument("--ocr-languages", default="eng+mya")
    parser.add_argument("--ocr-psm", type=int, default=3)
    parser.add_argument("--ocr-min-confidence", type=float, default=0.0)
    parser.add_argument("--tesseract-cmd", type=Path)
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--show-ocr-lines", action="store_true")
    return parser.parse_args()


def require_exactly_one_input(args: argparse.Namespace) -> None:
    if (args.input is None) == (args.layout_run is None):
        raise ValueError("Provide either an input PDF/image or --layout-run, not both.")
    if not 0 <= args.layout_threshold <= 1:
        raise ValueError("--layout-threshold must be between 0 and 1.")
    if not 0 <= args.table_threshold <= 1:
        raise ValueError("--table-threshold must be between 0 and 1.")
    if args.table_padding < 0:
        raise ValueError("--table-padding cannot be negative.")


def unique_stage_dir(layout_run: Path) -> Path:
    base = layout_run / "pipeline"
    if not base.exists():
        return base
    index = 2
    while (layout_run / f"pipeline_run_{index:02d}").exists():
        index += 1
    return layout_run / f"pipeline_run_{index:02d}"


def run_or_reuse_layout(args: argparse.Namespace) -> Path:
    if args.layout_run is not None:
        layout_run = args.layout_run.resolve()
        if not (layout_run / "model_predictions.json").is_file():
            raise FileNotFoundError(layout_run / "model_predictions.json")
        return layout_run

    from predict_layout import run as run_layout

    layout_args = SimpleNamespace(
        input=args.input,
        model_dir=args.layout_model_dir,
        output_root=args.output_root,
        document_id=args.document_id,
        threshold=args.layout_threshold,
        dpi=args.dpi,
        cpu_threads=args.cpu_threads,
        run_mode=args.run_mode,
    )
    return run_layout(layout_args)


def configure_tesseract(explicit: Path | None, languages: str) -> str:
    import pytesseract

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    discovered = shutil.which("tesseract")
    if discovered:
        candidates.append(Path(discovered))
    candidates.extend(
        [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ]
    )
    command = next((path.resolve() for path in candidates if path.is_file()), None)
    if command is None:
        raise FileNotFoundError(
            "Tesseract was not found. Install it or pass --tesseract-cmd."
        )
    pytesseract.pytesseract.tesseract_cmd = str(command)
    installed = set(pytesseract.get_languages(config=""))
    requested = set(languages.split("+"))
    missing = sorted(requested - installed)
    if missing:
        raise RuntimeError(
            f"Missing Tesseract languages: {', '.join(missing)}. "
            f"Installed: {', '.join(sorted(installed))}"
        )
    return str(command)


def run_page_ocr(
    image_path: Path,
    page_id: str,
    languages: str,
    psm: int,
    min_confidence: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import pytesseract
    from pytesseract import Output

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    data = pytesseract.image_to_data(
        image,
        lang=languages,
        config=f"--psm {psm}",
        output_type=Output.DICT,
    )
    words: list[dict[str, Any]] = []
    line_members: dict[tuple[int, int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for index, raw_text in enumerate(data["text"]):
        text = str(raw_text).strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1.0
        if not text or confidence < min_confidence:
            continue
        x = int(data["left"][index])
        y = int(data["top"][index])
        width = int(data["width"][index])
        height = int(data["height"][index])
        if width <= 0 or height <= 0:
            continue
        line_key = (
            int(data["page_num"][index]),
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        word = {
            "word_id": f"word_{page_id}_{len(words) + 1:05d}",
            "text": text,
            "confidence": round(confidence / 100.0, 6),
            "bbox_px": [x, y, x + width, y + height],
            "line_key": "-".join(str(value) for value in line_key),
        }
        words.append(word)
        line_members[line_key].append(word)

    lines: list[dict[str, Any]] = []
    for line_key, members in sorted(line_members.items()):
        members.sort(key=lambda item: (item["bbox_px"][0], item["bbox_px"][1]))
        bbox = [
            min(item["bbox_px"][0] for item in members),
            min(item["bbox_px"][1] for item in members),
            max(item["bbox_px"][2] for item in members),
            max(item["bbox_px"][3] for item in members),
        ]
        lines.append(
            {
                "line_id": f"line_{page_id}_{len(lines) + 1:04d}",
                "text": " ".join(item["text"] for item in members),
                "confidence": round(
                    statistics.fmean(item["confidence"] for item in members), 6
                ),
                "bbox_px": bbox,
                "word_ids": [item["word_id"] for item in members],
            }
        )
    return words, lines


def intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def bbox_area(bbox: Sequence[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def center_inside(outer: Sequence[float], inner: Sequence[float]) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return outer[0] <= center_x <= outer[2] and outer[1] <= center_y <= outer[3]


def text_in_bbox(
    bbox: Sequence[float],
    words: Sequence[dict[str, Any]],
    lines: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    selected_words = [word for word in words if center_inside(bbox, word["bbox_px"])]
    selected_words.sort(key=lambda item: (item["bbox_px"][1], item["bbox_px"][0]))
    words_by_line: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for word in selected_words:
        words_by_line[word["line_key"]].append(word)
    ordered_word_lines = sorted(
        words_by_line.values(),
        key=lambda members: (
            min(item["bbox_px"][1] for item in members),
            min(item["bbox_px"][0] for item in members),
        ),
    )
    selected_word_ids = {word["word_id"] for word in selected_words}
    selected_line_ids = [
        line["line_id"]
        for line in lines
        if selected_word_ids.intersection(line["word_ids"])
    ]
    confidence = (
        statistics.fmean(word["confidence"] for word in selected_words)
        if selected_words
        else None
    )
    return {
        "text": "\n".join(
            " ".join(word["text"] for word in members)
            for members in ordered_word_lines
        ).strip(),
        "confidence": None if confidence is None else round(confidence, 6),
        "word_ids": [word["word_id"] for word in selected_words],
        "line_ids": selected_line_ids,
    }


def create_table_model(table_kind: str, threshold: float, cpu_threads: int):
    from paddlex import create_model

    # PaddleOCR 3.3.2's wrapper pins PaddleX below 3.4 and cannot forward the
    # explicit non-oneDNN engine configuration required by PaddlePaddle 3.3.0
    # on Windows CPU. PaddleX exposes the identical official model and lets us
    # keep the verified 3.6.1 runtime used by the fine-tuned layout model.
    return create_model(
        model_name=TABLE_MODELS[table_kind],
        engine="paddle_static",
        engine_config={
            "device_type": "cpu",
            "run_mode": "paddle",
            "cpu_threads": cpu_threads,
        },
    )


def crop_bbox(
    bbox: Sequence[float], width: int, height: int, padding: int
) -> list[int]:
    return [
        max(0, int(bbox[0]) - padding),
        max(0, int(bbox[1]) - padding),
        min(width, int(bbox[2]) + padding),
        min(height, int(bbox[3]) + padding),
    ]


def assign_grid_indices(cells: list[dict[str, Any]]) -> None:
    if not cells:
        return
    heights = [cell["bbox_px"][3] - cell["bbox_px"][1] for cell in cells]
    tolerance = max(6.0, statistics.median(heights) * 0.45)
    rows: list[list[dict[str, Any]]] = []
    for cell in sorted(cells, key=lambda item: (item["center_y"], item["center_x"])):
        matching_row = None
        for row in rows:
            mean_y = statistics.fmean(item["center_y"] for item in row)
            if abs(cell["center_y"] - mean_y) <= tolerance:
                matching_row = row
                break
        if matching_row is None:
            rows.append([cell])
        else:
            matching_row.append(cell)
    rows.sort(key=lambda row: statistics.fmean(item["center_y"] for item in row))
    for row_index, row in enumerate(rows):
        row.sort(key=lambda item: item["center_x"])
        for column_index, cell in enumerate(row):
            cell["row_index"] = row_index
            cell["column_index"] = column_index
            cell.pop("center_x", None)
            cell.pop("center_y", None)


def detect_table_cells(
    model,
    table_kind: str,
    table_detection: dict[str, Any],
    page_image: Image.Image,
    page_id: str,
    table_index: int,
    table_dir: Path,
    padding: int,
    threshold: float,
    words: Sequence[dict[str, Any]],
    lines: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    table_id = f"table_{page_id}_{table_index:03d}"
    crop_box = crop_bbox(table_detection["bbox_px"], *page_image.size, padding)
    crop = page_image.crop(tuple(crop_box))
    table_dir.mkdir(parents=True, exist_ok=True)
    crop_path = table_dir / f"{table_id}_crop.png"
    crop.save(crop_path)

    started = time.perf_counter()
    results = list(
        model.predict(str(crop_path), threshold=threshold, batch_size=1)
    )
    elapsed = time.perf_counter() - started
    if len(results) != 1:
        raise RuntimeError(f"Expected one table result for {crop_path}, got {len(results)}")
    raw_boxes = results[0].get("boxes", [])
    cells: list[dict[str, Any]] = []
    for raw in raw_boxes:
        values = raw.tolist() if hasattr(raw, "tolist") else raw
        coordinate = [float(value) for value in values["coordinate"]]
        if len(coordinate) != 4:
            continue
        page_bbox = [
            round(crop_box[0] + coordinate[0], 3),
            round(crop_box[1] + coordinate[1], 3),
            round(crop_box[0] + coordinate[2], 3),
            round(crop_box[1] + coordinate[3], 3),
        ]
        if page_bbox[2] <= page_bbox[0] or page_bbox[3] <= page_bbox[1]:
            continue
        cells.append(
            {
                "cell_id": f"cell_{table_id}_{len(cells) + 1:04d}",
                "label": str(values.get("label", "table_cell")),
                "confidence": round(float(values["score"]), 6),
                "bbox_crop_px": [round(value, 3) for value in coordinate],
                "bbox_px": page_bbox,
                "center_x": (page_bbox[0] + page_bbox[2]) / 2,
                "center_y": (page_bbox[1] + page_bbox[3]) / 2,
                "ocr": text_in_bbox(page_bbox, words, lines),
            }
        )
    assign_grid_indices(cells)
    return {
        "table_id": table_id,
        "layout_detection_id": table_detection["detection_id"],
        "layout_confidence": table_detection["confidence"],
        "bbox_px": table_detection["bbox_px"],
        "crop_bbox_px": crop_box,
        "crop_path": crop_path,
        "table_type": table_kind,
        "inference_seconds": round(elapsed, 6),
        "grid_indices": "zero_based_geometric_heuristic",
        "cells": cells,
    }


def build_regions(
    detections: Sequence[dict[str, Any]],
    words: Sequence[dict[str, Any]],
    lines: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "region_id": detection["detection_id"],
            "class_name": detection["class_name"],
            "confidence": detection["confidence"],
            "bbox_px": detection["bbox_px"],
            "polygon_px": detection["polygon_px"],
            "read_order": detection["read_order"],
            "ocr": text_in_bbox(detection["bbox_px"], words, lines),
        }
        for detection in detections
    ]


def draw_enriched_overlay(
    source_overlay: Path,
    output_path: Path,
    tables: Sequence[dict[str, Any]],
    ocr_lines: Sequence[dict[str, Any]],
    show_ocr_lines: bool,
) -> None:
    with Image.open(source_overlay) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width = max(2, round(max(image.size) * 0.0015))
    for table in tables:
        for cell in table["cells"]:
            bbox = cell["bbox_px"]
            draw.rectangle(bbox, outline="#00B8D9", width=width)
            label = f'r{cell["row_index"]}c{cell["column_index"]} {cell["confidence"]:.2f}'
            draw.text((bbox[0] + 2, bbox[1] + 2), label, fill="#005A70", font=font)
    if show_ocr_lines:
        for line in ocr_lines:
            draw.rectangle(line["bbox_px"], outline="#2E7D32", width=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def relative_path(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def validate_payload(payload: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator

    schema = json.loads(PIPELINE_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(payload)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run(args: argparse.Namespace) -> Path:
    require_exactly_one_input(args)
    layout_run = run_or_reuse_layout(args)

    raw_predictions = json.loads(
        (layout_run / "model_predictions.json").read_text(encoding="utf-8")
    )
    ocr_command = None
    if not args.skip_ocr:
        ocr_command = configure_tesseract(args.tesseract_cmd, args.ocr_languages)

    table_model = None
    table_model_name = None
    if args.table_model != "none":
        table_model_name = TABLE_MODELS[args.table_model]
        print(f"Loading table-cell model on CPU: {table_model_name}")
        table_model = create_table_model(
            args.table_model, args.table_threshold, args.cpu_threads
        )

    stage_dir = unique_stage_dir(layout_run)
    stage_dir.mkdir(parents=True, exist_ok=False)

    output_pages = []
    total_cells = 0
    total_words = 0
    total_tables = 0
    total_table_seconds = 0.0

    for page in raw_predictions["pages"]:
        page_id = page["page_id"]
        page_path = layout_run / page["image_path"]
        source_overlay = layout_run / page["overlay_path"]
        if not page_path.is_file() or not source_overlay.is_file():
            raise FileNotFoundError(f"Missing page assets for {page_id}")

        if args.skip_ocr:
            words, lines = [], []
        else:
            words, lines = run_page_ocr(
                page_path,
                page_id,
                args.ocr_languages,
                args.ocr_psm,
                args.ocr_min_confidence,
            )
        total_words += len(words)
        regions = build_regions(page["detections"], words, lines)

        tables = []
        with Image.open(page_path) as source:
            page_image = source.convert("RGB")
        if table_model is not None:
            table_detections = [
                detection
                for detection in page["detections"]
                if detection["class_name"] == "table"
            ]
            for table_index, detection in enumerate(table_detections, start=1):
                table = detect_table_cells(
                    table_model,
                    args.table_model,
                    detection,
                    page_image,
                    page_id,
                    table_index,
                    stage_dir / "table_crops" / page_id,
                    args.table_padding,
                    args.table_threshold,
                    words,
                    lines,
                )
                table["crop_path"] = relative_path(table["crop_path"], layout_run)
                tables.append(table)
                total_cells += len(table["cells"])
                total_table_seconds += table["inference_seconds"]
        total_tables += len(tables)

        overlay_path = stage_dir / "overlays" / f"{page_id}_enriched.png"
        draw_enriched_overlay(
            source_overlay, overlay_path, tables, lines, args.show_ocr_lines
        )
        output_pages.append(
            {
                "page_id": page_id,
                "page_number": page["page_number"],
                "image_path": page["image_path"],
                "overlay_path": relative_path(overlay_path, layout_run),
                "width": page["width"],
                "height": page["height"],
                "regions": regions,
                "ocr_words": words,
                "ocr_lines": lines,
                "tables": tables,
            }
        )
        print(
            f"{page_id}: {len(regions)} regions, {len(words)} OCR words, "
            f"{len(tables)} tables, {sum(len(t['cells']) for t in tables)} cells"
        )

    payload = {
        "schema_version": "1.0.0",
        "document_id": raw_predictions["document_id"],
        "layout_run": str(layout_run),
        "models": {
            "layout": raw_predictions["model"],
            "table_cells": {
                "name": table_model_name,
                "table_type": args.table_model,
                "threshold": args.table_threshold,
                "device": "cpu",
            },
            "ocr": {
                "name": "Tesseract",
                "command": ocr_command,
                "languages": None if args.skip_ocr else args.ocr_languages,
                "psm": None if args.skip_ocr else args.ocr_psm,
            },
        },
        "pages": output_pages,
        "summary": {
            "page_count": len(output_pages),
            "region_count": sum(len(page["regions"]) for page in output_pages),
            "ocr_word_count": total_words,
            "table_count": total_tables,
            "table_cell_count": total_cells,
            "table_cell_inference_seconds": round(total_table_seconds, 6),
        },
    }
    validate_payload(payload)
    output_path = stage_dir / "document_pipeline_output.json"
    write_json(output_path, payload)
    print("Pipeline schema validation: passed")
    print("VLM-ready output:", output_path)
    print("Review overlays:", stage_dir / "overlays")
    return stage_dir


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
