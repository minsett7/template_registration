#!/usr/bin/env python3
"""Test a registered form template against completed sample pages.

The tool aligns each completed page to its blank reference, renders overlays,
crops every registered field, estimates checkbox/radio/signature states, runs
preliminary Tesseract OCR, and writes machine-readable geometry reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "examples" / "vehicle_damage_claim_template.json"
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT = ROOT / "artifacts" / "template_test"

COLORS: dict[str, tuple[int, int, int]] = {
    "text": (55, 180, 55),
    "checkbox": (0, 140, 255),
    "radio_group": (200, 70, 200),
    "signature": (255, 110, 30),
}


@dataclass
class AlignmentResult:
    image: np.ndarray
    method: str
    correlation: float | None
    warp_matrix: list[list[float]]
    original_size: list[int]
    target_size: list[int]
    warning: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align completed claim pages and test all template regions."
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--completed-pattern",
        default="claim_0001_page_{page}.png",
        help="Filename pattern below --data-dir; use {page} for page number.",
    )
    parser.add_argument(
        "--skip-ocr", action="store_true", help="Skip preliminary Tesseract OCR."
    )
    parser.add_argument(
        "--mark-threshold",
        type=float,
        default=0.025,
        help="Changed-pixel ratio used for checkbox mark detection.",
    )
    parser.add_argument(
        "--radio-fill-threshold",
        type=float,
        default=0.15,
        help="Dark/colored center ratio used for radio-button detection.",
    )
    return parser.parse_args()


def load_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def align_completed(blank: np.ndarray, completed: np.ndarray) -> AlignmentResult:
    """Resize then refine alignment with an ECC affine transformation."""
    target_h, target_w = blank.shape[:2]
    original_h, original_w = completed.shape[:2]
    resized = cv2.resize(completed, (target_w, target_h), interpolation=cv2.INTER_AREA)

    blank_gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    moving_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        150,
        1e-7,
    )

    try:
        correlation, warp = cv2.findTransformECC(
            blank_gray,
            moving_gray,
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            3,
        )
        sx = math.hypot(float(warp[0, 0]), float(warp[1, 0]))
        sy = math.hypot(float(warp[0, 1]), float(warp[1, 1]))
        translation = max(abs(float(warp[0, 2])), abs(float(warp[1, 2])))
        if not (0.95 <= sx <= 1.05 and 0.95 <= sy <= 1.05 and translation <= 60):
            raise ValueError(f"ECC produced an unreasonable transform: {warp.tolist()}")
        aligned = cv2.warpAffine(
            resized,
            warp,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return AlignmentResult(
            image=aligned,
            method="resize_then_ecc_affine",
            correlation=float(correlation),
            warp_matrix=warp.astype(float).tolist(),
            original_size=[original_w, original_h],
            target_size=[target_w, target_h],
        )
    except (cv2.error, ValueError) as exc:
        return AlignmentResult(
            image=resized,
            method="resize_only_fallback",
            correlation=None,
            warp_matrix=np.eye(2, 3, dtype=float).tolist(),
            original_size=[original_w, original_h],
            target_size=[target_w, target_h],
            warning=str(exc),
        )


def bbox_to_pixels(bbox: Iterable[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1n, y1n, x2n, y2n = [float(value) for value in bbox]
    x1 = max(0, min(width, int(math.floor(x1n * width))))
    y1 = max(0, min(height, int(math.floor(y1n * height))))
    x2 = max(0, min(width, int(math.ceil(x2n * width))))
    y2 = max(0, min(height, int(math.ceil(y2n * height))))
    return x1, y1, x2, y2


def bbox_issues(bbox: Iterable[float], pixels: tuple[int, int, int, int]) -> list[str]:
    values = [float(value) for value in bbox]
    issues: list[str] = []
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return ["invalid_bbox_values"]
    x1n, y1n, x2n, y2n = values
    if not all(0.0 <= value <= 1.0 for value in values):
        issues.append("outside_normalized_page")
    if x2n <= x1n or y2n <= y1n:
        issues.append("non_positive_area")
    x1, y1, x2, y2 = pixels
    if x2 - x1 < 8 or y2 - y1 < 8:
        issues.append("very_small_pixel_region")
    return issues


def crop(image: np.ndarray, pixels: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = pixels
    return image[y1:y2, x1:x2].copy()


def safe_key(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def changed_pixel_metrics(blank_crop: np.ndarray, completed_crop: np.ndarray) -> dict[str, float]:
    if blank_crop.size == 0 or completed_crop.size == 0:
        return {"changed_pixel_ratio": 0.0, "mean_absolute_difference": 0.0}
    if blank_crop.shape != completed_crop.shape:
        completed_crop = cv2.resize(
            completed_crop, (blank_crop.shape[1], blank_crop.shape[0])
        )
    difference = cv2.absdiff(blank_crop, completed_crop)
    maximum = difference.max(axis=2)
    return {
        "changed_pixel_ratio": round(float(np.mean(maximum > 28)), 6),
        "mean_absolute_difference": round(float(np.mean(difference)), 4),
    }


def mark_metrics(blank_crop: np.ndarray, completed_crop: np.ndarray) -> dict[str, float]:
    """Score changes near the center, avoiding the static control outline."""
    if blank_crop.size == 0 or completed_crop.size == 0:
        return {"mark_score": 0.0, "mark_mean_difference": 0.0}
    if blank_crop.shape != completed_crop.shape:
        completed_crop = cv2.resize(
            completed_crop, (blank_crop.shape[1], blank_crop.shape[0])
        )
    height, width = blank_crop.shape[:2]
    margin_x = max(1, int(round(width * 0.18)))
    margin_y = max(1, int(round(height * 0.18)))
    blank_inner = blank_crop[margin_y : height - margin_y, margin_x : width - margin_x]
    completed_inner = completed_crop[margin_y : height - margin_y, margin_x : width - margin_x]
    if blank_inner.size == 0:
        blank_inner, completed_inner = blank_crop, completed_crop
    difference = cv2.absdiff(blank_inner, completed_inner)
    maximum = difference.max(axis=2)
    return {
        "mark_score": round(float(np.mean(maximum > 28)), 6),
        "mark_mean_difference": round(float(np.mean(difference)), 4),
    }


def radio_fill_metrics(completed_crop: np.ndarray) -> dict[str, float]:
    """Measure ink in the center of a radio circle, excluding its outline."""
    if completed_crop.size == 0:
        return {"mark_score": 0.0, "center_dark_ratio": 0.0, "center_color_ratio": 0.0}
    height, width = completed_crop.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    radius = max(1.0, min(width, height) * 0.23)
    center_mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
    gray = cv2.cvtColor(completed_crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(completed_crop, cv2.COLOR_BGR2HSV)
    dark_ratio = float(np.mean((gray < 200)[center_mask]))
    color_ratio = float(np.mean(((hsv[:, :, 1] > 55) & (hsv[:, :, 2] < 248))[center_mask]))
    return {
        "mark_score": round(max(dark_ratio, color_ratio), 6),
        "center_dark_ratio": round(dark_ratio, 6),
        "center_color_ratio": round(color_ratio, 6),
    }


def configure_tesseract() -> tuple[Any | None, str | None]:
    try:
        import pytesseract
    except ImportError:
        return None, "pytesseract is not installed"

    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    executable = next((Path(item) for item in candidates if item and Path(item).is_file()), None)
    if executable is None:
        return None, "Tesseract executable was not found"
    pytesseract.pytesseract.tesseract_cmd = str(executable)
    return pytesseract, None


def preliminary_ocr(pytesseract: Any, image: np.ndarray, multiline: bool) -> dict[str, Any]:
    if image.size == 0:
        return {"text": "", "mean_confidence": 0.0, "status": "empty_crop"}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = max(2.0, min(4.0, 80.0 / max(1, gray.shape[0])))
    enlarged = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    enlarged = cv2.copyMakeBorder(enlarged, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
    config = "--oem 1 --psm 6" if multiline else "--oem 1 --psm 7"
    try:
        data = pytesseract.image_to_data(
            enlarged,
            lang="eng+mya",
            config=config,
            output_type=pytesseract.Output.DICT,
        )
        words: list[str] = []
        confidences: list[float] = []
        for text, confidence in zip(data["text"], data["conf"]):
            text = text.strip()
            try:
                numeric_confidence = float(confidence)
            except (TypeError, ValueError):
                numeric_confidence = -1.0
            if text:
                words.append(text)
            if text and numeric_confidence >= 0:
                confidences.append(numeric_confidence / 100.0)
        return {
            "text": " ".join(words).strip(),
            "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
            "status": "preliminary_only",
            "warning": "Tesseract is not a reliable handwriting OCR engine.",
        }
    except Exception as exc:  # Keep geometry testing useful when OCR fails.
        return {"text": "", "mean_confidence": 0.0, "status": "error", "error": str(exc)}


def draw_region(
    image: np.ndarray,
    pixels: tuple[int, int, int, int],
    text: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = pixels
    cv2.rectangle(image, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), color, thickness)
    label = text[:42]
    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    top = max(0, y1 - label_h - 7)
    cv2.rectangle(image, (x1, top), (min(image.shape[1] - 1, x1 + label_w + 5), y1), color, -1)
    cv2.putText(
        image,
        label,
        (x1 + 2, max(label_h + 1, y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    if image.size == 0:
        return canvas
    scale = min(width / image.shape[1], height / image.shape[0])
    new_w = max(1, int(round(image.shape[1] * scale)))
    new_h = max(1, int(round(image.shape[0] * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def make_contact_sheet(items: list[tuple[str, np.ndarray, np.ndarray]], destination: Path) -> None:
    columns = 3
    tile_w, tile_h = 390, 170
    rows = math.ceil(len(items) / columns)
    sheet = np.full((rows * tile_h, columns * tile_w, 3), 245, dtype=np.uint8)
    for index, (key, blank_crop, completed_crop) in enumerate(items):
        row, column = divmod(index, columns)
        x, y = column * tile_w, row * tile_h
        cv2.rectangle(sheet, (x, y), (x + tile_w - 1, y + tile_h - 1), (205, 205, 205), 1)
        cv2.putText(
            sheet,
            f"{index + 1:02d} {key}"[:48],
            (x + 8, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        left = fit_image(blank_crop, 181, 127)
        right = fit_image(completed_crop, 181, 127)
        sheet[y + 31 : y + 158, x + 8 : x + 189] = left
        sheet[y + 31 : y + 158, x + 200 : x + 381] = right
        cv2.putText(sheet, "blank", (x + 8, y + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 80, 80), 1)
        cv2.putText(sheet, "completed", (x + 200, y + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 80, 80), 1)
    cv2.imwrite(str(destination), sheet)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "page_number",
        "key",
        "field_type",
        "region_type",
        "x1",
        "y1",
        "x2",
        "y2",
        "width_px",
        "height_px",
        "geometry_status",
        "issues",
        "changed_pixel_ratio",
        "mean_absolute_difference",
        "crop_path",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in columns} for row in rows)


def main() -> int:
    args = parse_args()
    template_path = args.template.resolve()
    data_dir = args.data_dir.resolve()
    output_dir = args.output.resolve()
    template = json.loads(template_path.read_text(encoding="utf-8"))

    for subdirectory in ("aligned", "overlays", "crops", "contact_sheets"):
        (output_dir / subdirectory).mkdir(parents=True, exist_ok=True)

    pytesseract = None
    ocr_warning = None
    if not args.skip_ocr:
        pytesseract, ocr_warning = configure_tesseract()

    report: dict[str, Any] = {
        "template_id": template.get("template_id"),
        "template_version": template.get("version"),
        "template_path": str(template_path),
        "output_directory": str(output_dir),
        "ocr": {
            "requested": not args.skip_ocr,
            "available": pytesseract is not None,
            "warning": ocr_warning,
            "scope": "preliminary only; handwriting results require manual review",
        },
        "pages": [],
        "summary": {},
    }
    extraction: dict[str, Any] = {
        "template_id": template.get("template_id"),
        "template_version": template.get("version"),
        "source_document_pattern": args.completed_pattern,
        "status": "review_required",
        "pages": [],
    }
    csv_rows: list[dict[str, Any]] = []
    total_fields = 0
    total_invalid = 0
    total_options = 0

    for page in template["pages"]:
        page_number = int(page["page_number"])
        blank_path = data_dir / page["source_file"]
        completed_path = data_dir / args.completed_pattern.format(page=page_number)
        blank = load_color(blank_path)
        completed = load_color(completed_path)
        alignment = align_completed(blank, completed)
        aligned = alignment.image
        height, width = blank.shape[:2]

        aligned_path = output_dir / "aligned" / f"page_{page_number}.png"
        cv2.imwrite(str(aligned_path), aligned)
        blank_overlay = blank.copy()
        completed_overlay = aligned.copy()
        page_crop_dir = output_dir / "crops" / f"page_{page_number}"
        page_crop_dir.mkdir(parents=True, exist_ok=True)
        contact_items: list[tuple[str, np.ndarray, np.ndarray]] = []
        page_fields: list[dict[str, Any]] = []
        page_extractions: list[dict[str, Any]] = []

        for field_index, field in enumerate(page["fields"], start=1):
            total_fields += 1
            key = str(field["key"])
            field_type = str(field["field_type"])
            region = field["input_region"]
            normalized_bbox = region["bbox"]
            pixels = bbox_to_pixels(normalized_bbox, width, height)
            issues = bbox_issues(normalized_bbox, pixels)
            if issues:
                total_invalid += 1
            blank_crop = crop(blank, pixels)
            completed_crop = crop(aligned, pixels)
            stem = f"{field_index:02d}_{safe_key(key)}"
            blank_crop_path = page_crop_dir / f"{stem}_blank.png"
            completed_crop_path = page_crop_dir / f"{stem}_completed.png"
            cv2.imwrite(str(blank_crop_path), blank_crop)
            cv2.imwrite(str(completed_crop_path), completed_crop)
            contact_items.append((key, blank_crop, completed_crop))
            color = COLORS.get(field_type, COLORS["text"])
            draw_region(blank_overlay, pixels, key, color)
            draw_region(completed_overlay, pixels, key, color)
            changes = changed_pixel_metrics(blank_crop, completed_crop)
            x1, y1, x2, y2 = pixels

            field_report: dict[str, Any] = {
                "field_id": field["field_id"],
                "key": key,
                "field_type": field_type,
                "region_type": region["region_type"],
                "normalized_bbox": normalized_bbox,
                "pixel_bbox": [x1, y1, x2, y2],
                "pixel_size": [x2 - x1, y2 - y1],
                "geometry_status": "review_required" if issues else "valid",
                "issues": issues,
                **changes,
                "blank_crop": str(blank_crop_path.relative_to(output_dir)),
                "completed_crop": str(completed_crop_path.relative_to(output_dir)),
            }
            field_result: dict[str, Any] = {
                "field_id": field["field_id"],
                "key": key,
                "field_type": field_type,
                "value": None,
                "confidence": 0.0,
                "review_required": True,
                "crop": str(completed_crop_path.relative_to(output_dir)),
            }

            if field_type == "checkbox":
                metrics = mark_metrics(blank_crop, completed_crop)
                selected = metrics["mark_score"] >= args.mark_threshold
                field_report["mark_detection"] = {**metrics, "threshold": args.mark_threshold}
                if selected:
                    detection_confidence = min(
                        1.0, metrics["mark_score"] / max(args.mark_threshold * 2.0, 0.001)
                    )
                else:
                    detection_confidence = min(
                        1.0, (args.mark_threshold - metrics["mark_score"]) / args.mark_threshold
                    )
                field_result.update(
                    value=selected,
                    confidence=round(detection_confidence, 4),
                    review_required=abs(metrics["mark_score"] - args.mark_threshold) < args.mark_threshold * 0.5,
                    detector="blank_completed_pixel_difference",
                    mark_score=metrics["mark_score"],
                )
            elif field_type == "radio_group":
                option_results: list[dict[str, Any]] = []
                for option_index, option in enumerate(field.get("options", []), start=1):
                    total_options += 1
                    option_key = str(option["value"])
                    option_bbox = option["input_region"]["bbox"]
                    option_pixels = bbox_to_pixels(option_bbox, width, height)
                    option_blank = crop(blank, option_pixels)
                    option_completed = crop(aligned, option_pixels)
                    option_stem = f"{stem}_option_{option_index}_{safe_key(option_key)}"
                    option_blank_path = page_crop_dir / f"{option_stem}_blank.png"
                    option_completed_path = page_crop_dir / f"{option_stem}_completed.png"
                    cv2.imwrite(str(option_blank_path), option_blank)
                    cv2.imwrite(str(option_completed_path), option_completed)
                    metrics = radio_fill_metrics(option_completed)
                    selected = metrics["mark_score"] >= args.radio_fill_threshold
                    option_result = {
                        "option_id": option["option_id"],
                        "value": option_key,
                        "normalized_bbox": option_bbox,
                        "pixel_bbox": list(option_pixels),
                        "selected": selected,
                        **metrics,
                        "threshold": args.radio_fill_threshold,
                        "blank_crop": str(option_blank_path.relative_to(output_dir)),
                        "completed_crop": str(option_completed_path.relative_to(output_dir)),
                    }
                    option_results.append(option_result)
                    draw_region(blank_overlay, option_pixels, f"{key}:{option_key}", color, 1)
                    draw_region(completed_overlay, option_pixels, f"{key}:{option_key}", color, 1)
                selected_options = [item for item in option_results if item["selected"]]
                best = max(option_results, key=lambda item: item["mark_score"], default=None)
                unambiguous = len(selected_options) == 1
                field_report["options"] = option_results
                field_result.update(
                    value=selected_options[0]["value"] if unambiguous else None,
                    confidence=(
                        round(min(1.0, selected_options[0]["mark_score"]), 4)
                        if unambiguous
                        else 0.0
                    ),
                    review_required=not unambiguous,
                    detector="blank_completed_pixel_difference",
                    options=option_results,
                    best_candidate=best["value"] if best else None,
                )
            elif field_type == "signature":
                metrics = changed_pixel_metrics(blank_crop, completed_crop)
                threshold = 0.01
                present = metrics["changed_pixel_ratio"] >= threshold
                field_report["signature_detection"] = {**metrics, "threshold": threshold}
                field_result.update(
                    value={"present": present},
                    confidence=round(min(1.0, metrics["changed_pixel_ratio"] / (threshold * 3.0)), 4),
                    review_required=abs(metrics["changed_pixel_ratio"] - threshold) < threshold,
                    detector="blank_completed_pixel_difference",
                )
            elif pytesseract is not None:
                is_multiline = region["region_type"] == "MULTILINE_BOX" or field_type == "long_text"
                ocr = preliminary_ocr(pytesseract, completed_crop, is_multiline)
                field_report["preliminary_ocr"] = ocr
                field_result.update(
                    value=ocr.get("text", ""),
                    confidence=ocr.get("mean_confidence", 0.0),
                    review_required=True,
                    detector="tesseract_eng_mya_preliminary",
                    warning=ocr.get("warning"),
                )
            else:
                field_result["detector"] = "not_run"
                if ocr_warning:
                    field_result["warning"] = ocr_warning

            page_fields.append(field_report)
            page_extractions.append(field_result)
            csv_rows.append(
                {
                    "page_number": page_number,
                    "key": key,
                    "field_type": field_type,
                    "region_type": region["region_type"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "width_px": x2 - x1,
                    "height_px": y2 - y1,
                    "geometry_status": field_report["geometry_status"],
                    "issues": ";".join(issues),
                    "changed_pixel_ratio": changes["changed_pixel_ratio"],
                    "mean_absolute_difference": changes["mean_absolute_difference"],
                    "crop_path": field_report["completed_crop"],
                }
            )

        blank_overlay_path = output_dir / "overlays" / f"blank_page_{page_number}_overlay.png"
        completed_overlay_path = output_dir / "overlays" / f"completed_page_{page_number}_overlay.png"
        contact_sheet_path = output_dir / "contact_sheets" / f"page_{page_number}_fields.png"
        cv2.imwrite(str(blank_overlay_path), blank_overlay)
        cv2.imwrite(str(completed_overlay_path), completed_overlay)
        make_contact_sheet(contact_items, contact_sheet_path)

        page_report = {
            "page_number": page_number,
            "blank_source": str(blank_path),
            "completed_source": str(completed_path),
            "alignment": {
                "method": alignment.method,
                "correlation": alignment.correlation,
                "warp_matrix": alignment.warp_matrix,
                "original_size": alignment.original_size,
                "target_size": alignment.target_size,
                "warning": alignment.warning,
                "status": "valid" if alignment.correlation is not None and alignment.correlation >= 0.9 else "review_required",
            },
            "field_count": len(page_fields),
            "invalid_geometry_count": sum(item["geometry_status"] != "valid" for item in page_fields),
            "artifacts": {
                "aligned_page": str(aligned_path.relative_to(output_dir)),
                "blank_overlay": str(blank_overlay_path.relative_to(output_dir)),
                "completed_overlay": str(completed_overlay_path.relative_to(output_dir)),
                "contact_sheet": str(contact_sheet_path.relative_to(output_dir)),
            },
            "fields": page_fields,
        }
        report["pages"].append(page_report)
        extraction["pages"].append(
            {
                "page_number": page_number,
                "source": str(completed_path),
                "alignment_status": page_report["alignment"]["status"],
                "fields": page_extractions,
            }
        )

    report["summary"] = {
        "page_count": len(report["pages"]),
        "field_count": total_fields,
        "radio_option_count": total_options,
        "invalid_geometry_count": total_invalid,
        "alignment_pass_count": sum(
            page["alignment"]["status"] == "valid" for page in report["pages"]
        ),
        "geometry_status": "valid" if total_invalid == 0 else "review_required",
    }

    report_path = output_dir / "geometry_report.json"
    extraction_path = output_dir / "extraction_results.json"
    csv_path = output_dir / "geometry_report.csv"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    extraction_path.write_text(
        json.dumps(extraction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(csv_rows, csv_path)

    print(f"Template: {template.get('template_id')} v{template.get('version')}")
    for page in report["pages"]:
        alignment = page["alignment"]
        correlation = alignment["correlation"]
        correlation_text = f"{correlation:.4f}" if correlation is not None else "n/a"
        print(
            f"Page {page['page_number']}: {page['field_count']} fields, "
            f"alignment={alignment['method']} ({correlation_text}), "
            f"invalid geometry={page['invalid_geometry_count']}"
        )
    print(f"Fields tested: {total_fields}; radio options tested: {total_options}")
    print(f"Report: {report_path}")
    print(f"Extraction results: {extraction_path}")
    print(f"Visual artifacts: {output_dir}")
    return 0 if total_invalid == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
