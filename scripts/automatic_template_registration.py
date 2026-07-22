#!/usr/bin/env python3
"""Generate a review-required form template draft from blank page images.

This is the measurable, rule-based baseline described in the project plan:

Tesseract OCR + OpenCV visual-region detection + spatial relationship rules.

It intentionally does not pretend to be LayoutLM. Its output and evaluation
artifacts establish the baseline that a future semantic model must improve.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from candidate_detection import (
    DETECTOR_V2_PARAMETERS,
    analyze_contours,
    analyze_horizontal_lines,
    draw_candidate_overlay,
    filter_emitted_input_lines,
    rejection_counts,
)
from checkbox_detection import (
    CHECKBOX_PARAMETERS,
    detect_checkboxes,
    draw_checkbox_overlay,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = [
    ROOT / "data" / "Vehicle Damage Claim Form - Page(1).png",
    ROOT / "data" / "Vehicle Damage Claim Form - Page(2).png",
]
DEFAULT_OUTPUT = ROOT / "examples" / "vehicle_damage_claim_auto_draft.json"
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "automatic_registration"


@dataclass
class Word:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]
    source: str = "page"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


@dataclass
class VisualRegion:
    region_type: str
    bbox: tuple[int, int, int, int]
    confidence: float
    source: str


@dataclass
class TextLine:
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float
    words: list[Word]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a rule-based template draft from blank form images."
    )
    parser.add_argument("images", nargs="*", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--schema", type=Path, default=ROOT / "schemas" / "template.schema.json")
    parser.add_argument("--template-name", default="Vehicle Damage Claim Form")
    parser.add_argument("--template-code", default="vehicle_damage_claim")
    parser.add_argument("--document-class", default="vehicle_damage_claim")
    parser.add_argument("--version", default="0.1")
    parser.add_argument("--languages", default="eng+mya")
    parser.add_argument("--min-ocr-confidence", type=float, default=45.0)
    parser.add_argument("--tesseract-cmd", type=Path)
    parser.add_argument(
        "--candidate-diagnostics",
        action="store_true",
        help="Save deterministic per-page candidate-stage JSON and overlays.",
    )
    return parser.parse_args()


def configure_tesseract(explicit: Path | None) -> str:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit)
    command = shutil.which("tesseract")
    if command:
        candidates.append(Path(command))
    if sys.platform == "win32":
        candidates.extend(
            [
                Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate.resolve())
            return str(candidate.resolve())
    raise FileNotFoundError("Tesseract was not found; install it or use --tesseract-cmd.")


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).replace("|", " ").split()).strip()


def has_latin(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def has_myanmar(text: str) -> bool:
    return any("\u1000" <= char <= "\u109f" for char in text)


def slugify(text: str, fallback: str = "field") -> str:
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"\bno\.?\b", "number", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text or not text[0].isalpha():
        text = fallback
    return text[:128]


def union_bbox(boxes: Iterable[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    items = list(boxes)
    return (
        min(item[0] for item in items),
        min(item[1] for item in items),
        max(item[2] for item in items),
        max(item[3] for item in items),
    )


def normalized_bbox(bbox: tuple[int, int, int, int], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    return [
        round(max(0, min(width, x1)) / width, 6),
        round(max(0, min(height, y1)) / height, 6),
        round(max(0, min(width, x2)) / width, 6),
        round(max(0, min(height, y2)) / height, 6),
    ]


def bbox_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1)
    )
    if intersection == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return intersection / max(1, area_a + area_b - intersection)


def ocr_words(
    image: np.ndarray,
    languages: str,
    min_confidence: float,
    psm: int,
    offset: tuple[int, int] = (0, 0),
    source: str = "page",
) -> list[Word]:
    data = pytesseract.image_to_data(
        image,
        lang=languages,
        config=f"--oem 1 --psm {psm}",
        output_type=Output.DICT,
    )
    result: list[Word] = []
    ox, oy = offset
    for index, raw in enumerate(data["text"]):
        text = normalize_text(raw)
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue
        if not text or confidence < min_confidence:
            continue
        x = int(data["left"][index]) + ox
        y = int(data["top"][index]) + oy
        width = int(data["width"][index])
        height = int(data["height"][index])
        result.append(Word(text, confidence / 100.0, (x, y, x + width, y + height), source))
    return result


def detect_dark_regions(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.where(gray < 145, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 31), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[tuple[int, int, int, int]] = []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width < 180 or height < 28 or width * height < 8000:
            continue
        if width * height > image_area * 0.35:
            continue
        regions.append((x, y, x + width, y + height))
    return sorted(regions, key=lambda item: (item[1], item[0]))


def deduplicate_words(words: list[Word]) -> list[Word]:
    result: list[Word] = []
    for word in sorted(words, key=lambda item: (-item.confidence, item.bbox[1], item.bbox[0])):
        duplicate = False
        for existing in result:
            center_distance = math.dist(word.center, existing.center)
            if bbox_iou(word.bbox, existing.bbox) >= 0.45 or (
                center_distance < 7 and word.text.casefold() == existing.text.casefold()
            ):
                duplicate = True
                break
        if not duplicate:
            result.append(word)
    return sorted(result, key=lambda item: (item.bbox[1], item.bbox[0]))


def extract_all_words(
    image: np.ndarray, languages: str, min_confidence: float
) -> tuple[list[Word], list[tuple[int, int, int, int]]]:
    words = ocr_words(image, languages, min_confidence, psm=3)
    dark_regions = detect_dark_regions(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for index, (x1, y1, x2, y2) in enumerate(dark_regions, start=1):
        crop = 255 - gray[y1:y2, x1:x2]
        crop = cv2.copyMakeBorder(crop, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        region_words = ocr_words(
            crop,
            languages,
            max(35.0, min_confidence - 10),
            psm=11,
            offset=(x1 - 8, y1 - 8),
            source=f"dark_region_{index}",
        )
        words.extend(region_words)
    return deduplicate_words(words), dark_regions


def group_text_lines(words: list[Word], y_tolerance: int = 11, max_gap: int = 55) -> list[TextLine]:
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda item: (item.center[1], item.bbox[0])):
        target = next(
            (
                row
                for row in rows
                if abs(np.mean([item.center[1] for item in row]) - word.center[1]) <= y_tolerance
            ),
            None,
        )
        if target is None:
            rows.append([word])
        else:
            target.append(word)

    lines: list[TextLine] = []
    for row in rows:
        row.sort(key=lambda item: item.bbox[0])
        groups: list[list[Word]] = []
        for word in row:
            if not groups or word.bbox[0] - groups[-1][-1].bbox[2] <= max_gap:
                if not groups:
                    groups.append([])
                groups[-1].append(word)
            else:
                groups.append([word])
        for group in groups:
            text = normalize_text(" ".join(item.text for item in group))
            lines.append(
                TextLine(
                    text=text,
                    bbox=union_bbox(item.bbox for item in group),
                    confidence=float(np.mean([item.confidence for item in group])),
                    words=group,
                )
            )
    return sorted(lines, key=lambda item: (item.bbox[1], item.bbox[0]))


def detect_input_boxes(image: np.ndarray) -> list[VisualRegion]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[VisualRegion] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width < 145 or not (35 <= height <= 86):
            continue
        if width > image.shape[1] * 0.94:
            continue
        interior = gray[y + 4 : y + height - 4, x + 4 : x + width - 4]
        if interior.size == 0 or float(np.mean(interior)) < 195:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) < 4 or len(polygon) > 12:
            continue
        region_type = "MULTILINE_BOX" if height >= 58 else "TEXT_INPUT_BOX"
        candidates.append(
            VisualRegion(region_type, (x, y, x + width, y + height), 0.9, "opencv_contour")
        )

    clusters: list[list[VisualRegion]] = []
    for candidate in sorted(candidates, key=lambda item: -(item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])):
        cluster = next(
            (items for items in clusters if bbox_iou(candidate.bbox, items[0].bbox) >= 0.72),
            None,
        )
        if cluster is None:
            clusters.append([candidate])
        else:
            cluster.append(candidate)
    result = [max(items, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])) for items in clusters]
    return sorted(result, key=lambda item: (item.bbox[1], item.bbox[0]))


def detect_horizontal_lines(image: np.ndarray, boxes: list[VisualRegion]) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 120)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180, 28, minLineLength=60, maxLineGap=14)
    if raw is None:
        return []
    candidates: list[tuple[int, int, int, int]] = []
    for line in raw[:, 0]:
        x1, y1, x2, y2 = map(int, line)
        if abs(y2 - y1) > 2:
            continue
        if x2 < x1:
            x1, x2 = x2, x1
        y = round((y1 + y2) / 2)
        is_box_edge = any(
            (abs(y - box.bbox[1]) <= 4 or abs(y - box.bbox[3]) <= 4)
            and max(0, min(x2, box.bbox[2]) - max(x1, box.bbox[0])) >= (x2 - x1) * 0.7
            for box in boxes
        )
        if not is_box_edge:
            candidates.append((x1, y, x2, y))

    merged: list[tuple[int, int, int, int]] = []
    for line in sorted(candidates, key=lambda item: (item[1], item[0])):
        match_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if abs(line[1] - existing[1]) <= 3
                and max(0, min(line[2], existing[2]) - max(line[0], existing[0])) > 20
            ),
            None,
        )
        if match_index is None:
            merged.append(line)
        else:
            existing = merged[match_index]
            merged[match_index] = (
                min(existing[0], line[0]),
                round((existing[1] + line[1]) / 2),
                max(existing[2], line[2]),
                round((existing[3] + line[3]) / 2),
            )
    return merged


def detect_radio_circles(image: np.ndarray) -> list[tuple[int, int, int]]:
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=18,
        param1=80,
        param2=18,
        minRadius=7,
        maxRadius=12,
    )
    if circles is None:
        return []
    return sorted(
        [tuple(map(int, item)) for item in np.round(circles[0])], key=lambda item: (item[1], item[0])
    )


def label_above(region: VisualRegion, words: list[Word]) -> TextLine | None:
    x1, y1, x2, _ = region.bbox
    candidates = [
        word
        for word in words
        if has_latin(word.text)
        and y1 - 105 <= word.bbox[3] <= y1 - 3
        and x1 - 8 <= word.center[0] <= x2 + 8
    ]
    if not candidates:
        return None
    lines = group_text_lines(candidates, y_tolerance=9, max_gap=38)
    lines = [line for line in lines if has_latin(line.text)]
    return max(lines, key=lambda line: (line.bbox[3], line.confidence), default=None)


def translation_below(label: TextLine, region_top: int, words: list[Word]) -> TextLine | None:
    x1, _, x2, y2 = label.bbox
    candidates = [
        word
        for word in words
        if has_myanmar(word.text)
        and y2 - 3 <= word.bbox[1] <= region_top - 1
        and x1 - 15 <= word.center[0] <= x2 + 80
    ]
    lines = group_text_lines(candidates, y_tolerance=9, max_gap=35)
    return min(lines, key=lambda line: line.bbox[1], default=None)


def semantic_and_type(label: str, region_type: str) -> tuple[str, str, str]:
    lowered = label.casefold()
    if region_type == "CHECKBOX":
        return "CHECKBOX_LABEL", "checkbox", "checkbox_mark"
    if region_type == "RADIO_GROUP":
        return "RADIO_LABEL", "radio_group", "checkbox_mark"
    if "signature" in lowered:
        return "SIGNATURE_LABEL", "signature", "signature"
    if "email" in lowered:
        return "FIELD_LABEL", "email", "handwritten"
    if "nrc" in lowered or " id" in f" {lowered}":
        return "NRC_LABEL", "nrc_number", "handwritten"
    if "phone" in lowered or "contact" in lowered:
        return "FIELD_LABEL", "phone_number", "handwritten"
    if "date" in lowered or "valid until" in lowered:
        return "DATE_LABEL", "date", "handwritten"
    if "time" in lowered:
        return "FIELD_LABEL", "time", "handwritten"
    if "cost" in lowered or "amount" in lowered or "price" in lowered:
        return "AMOUNT_LABEL", "currency", "numeric_handwriting"
    if "address" in lowered or "location" in lowered:
        return "ADDRESS_LABEL", "address", "handwritten"
    if "policy" in lowered and ("number" in lowered or "no" in lowered):
        return "FIELD_LABEL", "policy_number", "handwritten"
    if re.search(r"\b(age|year|odometer)\b", lowered):
        return "FIELD_LABEL", "integer", "numeric_handwriting"
    if "name" in lowered and not any(term in lowered for term in ("company", "workshop")):
        return "FIELD_LABEL", "person_name", "handwritten"
    if region_type == "MULTILINE_BOX" or "description" in lowered:
        return "FIELD_LABEL", "long_text", "handwritten"
    return "FIELD_LABEL", "text", "handwritten"


def validation_for(field_type: str, key: str) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    if field_type in {"email", "phone_number", "nrc_number"}:
        rules.append(
            {
                "rule_id": f"rule_{key}_{field_type}",
                "type": field_type,
                "parameters": {},
                "severity": "warning",
            }
        )
    return {"on_failure": "require_review", "rules": rules}


def make_field(
    page_number: int,
    index: int,
    key: str,
    label: TextLine,
    translation: TextLine | None,
    region: VisualRegion,
    relationship_type: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    semantic_class, field_type, input_style = semantic_and_type(label.text, region.region_type)
    label_confidence = max(0.0, min(1.0, label.confidence))
    relationship_confidence = 0.88 if relationship_type == "BELOW" else 0.82
    type_confidence = 0.9 if field_type != "text" else 0.65
    generation_confidence = float(
        np.mean([label_confidence, region.confidence, relationship_confidence, type_confidence, 0.7])
    )
    translations = {"en": label.text}
    label_boxes = [label.bbox]
    if translation:
        translations["my"] = translation.text
        label_boxes.append(translation.bbox)
    ocr_mode = {
        "checkbox": "checkbox",
        "radio_group": "radio",
        "signature": "signature_presence",
        "integer": "digits",
    }.get(field_type, "handwritten_text")
    engine = {
        "checkbox": "opencv_mark_detector",
        "radio_group": "opencv_mark_detector",
        "signature": "opencv_signature_presence",
    }.get(field_type, "pending_handwriting_model")
    return {
        "field_id": f"auto_p{page_number}_{index:03d}",
        "key": key,
        "label": {
            "label_id": f"auto_label_p{page_number}_{index:03d}",
            "primary_text": label.text,
            "primary_language": "en",
            "translations": translations,
            "semantic_class": semantic_class,
            "bbox": normalized_bbox(union_bbox(label_boxes), width, height),
            "ocr_confidence": round(label_confidence, 6),
        },
        "input_region": {
            "region_id": f"auto_region_p{page_number}_{index:03d}",
            "region_type": region.region_type,
            "bbox": normalized_bbox(region.bbox, width, height),
            "detection_confidence": round(region.confidence, 6),
        },
        "relationship": {
            "relationship_id": f"auto_rel_p{page_number}_{index:03d}",
            "type": relationship_type,
            "confidence": relationship_confidence,
            "method": "rule_based",
        },
        "field_type": field_type,
        "input_style": input_style,
        "required": False,
        "repeatable": False,
        "ocr": {
            "enabled": True,
            "engine": engine,
            "mode": ocr_mode,
            "languages": ["my", "en"] if ocr_mode in {"handwritten_text", "digits"} else [],
            "confidence_threshold": 0.8,
            "preprocessing": ["deskew", "denoise", "contrast"],
        },
        "validation": validation_for(field_type, key),
        "generation_confidence": round(generation_confidence, 6),
        "confidence_breakdown": {
            "label": round(label_confidence, 6),
            "region": round(region.confidence, 6),
            "relationship": relationship_confidence,
            "field_type": type_confidence,
            "key_generation": 0.7,
            "ocr_selection": 0.55,
        },
        "review": {"status": "pending", "notes": "Automatically generated; human review required."},
        "metadata": {
            "generator": "rule_based_baseline",
            "visual_detection_source": region.source,
        },
    }


def detect_sections(image: np.ndarray, lines: list[TextLine], width: int, height: int) -> list[dict[str, Any]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in lines:
        letters = "".join(char for char in line.text if char.isalpha())
        if not has_latin(line.text) or len(letters) < 5:
            continue
        upper_ratio = sum(char.isupper() for char in letters) / max(1, len(letters))
        if upper_ratio < 0.78 or "FORM" in line.text.upper():
            continue
        x1, y1, x2, y2 = line.bbox
        patch = gray[max(0, y1 - 8) : min(height, y2 + 8), max(0, x1 - 8) : min(width, x2 + 8)]
        if patch.size == 0 or float(np.mean(patch)) > 195:
            continue
        title = re.sub(r"^[^A-Za-z]+", "", line.text).strip(" -/")
        key = slugify(title, "section")
        if key in seen:
            continue
        seen.add(key)
        sections.append(
            {
                "section_id": f"auto_sec_{key}",
                "title": title,
                "bbox": normalized_bbox(line.bbox, width, height),
                "confidence": round(line.confidence, 6),
            }
        )
    return sorted(sections, key=lambda item: (item["bbox"][1], item["bbox"][0]))


def section_for(field: dict[str, Any], sections: list[dict[str, Any]]) -> str | None:
    label_bbox = field["label"]["bbox"]
    field_x = (label_bbox[0] + label_bbox[2]) / 2
    field_y = label_bbox[1]
    candidates: list[tuple[float, dict[str, Any]]] = []
    for section in sections:
        sx = (section["bbox"][0] + section["bbox"][2]) / 2
        sy = section["bbox"][1]
        if sy > field_y + 0.01:
            continue
        title = section["title"].upper()
        same_half = (field_x < 0.5) == (sx < 0.5)
        if not same_half and "DECLARATION" not in title and "OFFICE" not in title:
            continue
        candidates.append((field_y - sy, section))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]["section_id"]


def detect_quality(image: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    warnings: list[str] = []
    if blur_variance < 50:
        warnings.append("possible_blur")
    if min(image.shape[:2]) < 800:
        warnings.append("low_resolution")
    if brightness < 70 or brightness > 245:
        warnings.append("extreme_brightness")
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "blur_variance": round(blur_variance, 3),
        "mean_brightness": round(brightness, 3),
        "orientation": "portrait" if image.shape[0] >= image.shape[1] else "landscape",
        "warnings": warnings,
        "status": "review_required" if warnings else "acceptable",
    }


def draw_overlay(
    image: np.ndarray,
    fields: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    width: int,
    height: int,
) -> np.ndarray:
    overlay = image.copy()
    colors = {"checkbox": (0, 140, 255), "radio_group": (200, 60, 200), "signature": (255, 100, 20)}
    for section in sections:
        box = section["bbox"]
        pixels = tuple(round(value * (width if index % 2 == 0 else height)) for index, value in enumerate(box))
        cv2.rectangle(overlay, (pixels[0], pixels[1]), (pixels[2], pixels[3]), (255, 190, 0), 2)
    for field in fields:
        box = field["input_region"]["bbox"]
        x1, y1, x2, y2 = (
            round(box[0] * width),
            round(box[1] * height),
            round(box[2] * width),
            round(box[3] * height),
        )
        color = colors.get(field["field_type"], (40, 185, 40))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(overlay, field["key"][:35], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return overlay


def build_page(page_number: int, image_path: Path, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load blank page: {image_path}")
    height, width = image.shape[:2]
    words, dark_regions = extract_all_words(image, args.languages, args.min_ocr_confidence)
    lines = group_text_lines(words)
    contour_analysis = analyze_contours(image, [word.bbox for word in words])
    boxes = [
        VisualRegion(item.predicted_region_type, item.bbox, 0.9, item.source_detector)
        for item in contour_analysis["filtered"]
    ]
    line_analysis = analyze_horizontal_lines(
        image,
        [item.bbox for item in contour_analysis["merged"]],
        [word.bbox for word in words],
        contour_analysis["merged"],
    )
    # Keep the established downstream field/relationship behavior stable. The
    # detector_v2 line stream is recorded independently and closed-cell line
    # recovery below consumes its classified box candidates.
    horizontal_lines = detect_horizontal_lines(image, boxes)
    circles = detect_radio_circles(image)
    possible_table_bboxes = [
        item.bbox
        for item in contour_analysis["merged"]
        if item.predicted_region_type == "POSSIBLE_TABLE"
    ]
    section_container_bboxes = [
        item.bbox
        for item in contour_analysis["merged"]
        if item.predicted_region_type == "SECTION_CONTAINER"
    ]
    checkbox_analysis = detect_checkboxes(
        image,
        [(word.text, word.bbox) for word in words],
        possible_table_bboxes,
        section_container_bboxes,
        circles,
    )
    fields: list[dict[str, Any]] = []
    used_labels: list[tuple[int, int, int, int]] = []
    used_box_regions: list[tuple[int, int, int, int]] = []

    # Rectangular input regions.
    for region in boxes:
        label = label_above(region, words)
        if label is None:
            continue
        translation = translation_below(label, region.bbox[1], words)
        key = slugify(label.text)
        field = make_field(page_number, len(fields) + 1, key, label, translation, region, "BELOW", width, height)
        fields.append(field)
        used_labels.append(label.bbox)
        used_box_regions.append(region.bbox)

    # Closed cells in row/column layouts often represent input lines even when
    # their label is beside (not above) the cell.  Reuse the existing RIGHT_OF
    # geometry rule; this does not alter relationship scoring.
    english_lines = [line for line in lines if has_latin(line.text)]
    for region in boxes:
        if any(bbox_iou(region.bbox, used) > 0.72 for used in used_box_regions):
            continue
        x1, y1, _, y2 = region.bbox
        center_y = (y1 + y2) / 2
        left_labels = [
            label
            for label in english_lines
            if y1 - 10 <= (label.bbox[1] + label.bbox[3]) / 2 <= y2 + 10
            and label.bbox[2] <= x1
            and 0 <= x1 - label.bbox[2] <= width * 0.28
            and not any(bbox_iou(label.bbox, used) > 0.4 for used in used_labels)
        ]
        if not left_labels:
            continue
        label = min(left_labels, key=lambda item: (x1 - item.bbox[2], abs(((item.bbox[1] + item.bbox[3]) / 2) - center_y)))
        input_region = VisualRegion("INPUT_LINE", region.bbox, 0.82, "opencv_closed_cell_line")
        field = make_field(
            page_number,
            len(fields) + 1,
            slugify(label.text),
            label,
            None,
            input_region,
            "RIGHT_OF",
            width,
            height,
        )
        fields.append(field)
        used_labels.append(label.bbox)
        used_box_regions.append(region.bbox)

    # Input lines on dark backgrounds: office fields placed to the right.
    dark_right_geometries: list[tuple[int, int, int]] = []
    page_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for x1, y, x2, _ in horizontal_lines:
        if x2 - x1 < 60:
            continue
        background_patch = page_gray[max(0, y - 9) : min(height, y + 10), x1:x2]
        if (
            x1 < width * 0.65
            or x2 - x1 > 180
            or background_patch.size == 0
            or float(np.mean(background_patch)) >= 180
        ):
            continue
        right_candidates = [
            line
            for line in english_lines
            if abs(((line.bbox[1] + line.bbox[3]) / 2) - y) <= 18
            and line.bbox[2] < x1
            and 0 <= x1 - line.bbox[2] <= 300
            and not any(bbox_iou(line.bbox, used) > 0.4 for used in used_labels)
        ]
        if right_candidates and x2 - x1 <= 220:
            label = min(right_candidates, key=lambda item: x1 - item.bbox[2])
            letters = "".join(char for char in label.text if char.isalpha())
            if not letters or (len(letters) > 3 and letters.isupper()):
                continue
            relationship = "RIGHT_OF"
            extension = int((x2 - x1) * 0.45)
            start_x = max(label.bbox[2] + 8, x1 - extension)
            region = VisualRegion("INPUT_LINE", (start_x, y - 18, x2 + 4, y + 7), 0.78, "opencv_hough_line")
            translation = translation_below(label, region.bbox[1], words)
            field = make_field(
                page_number,
                len(fields) + 1,
                slugify(label.text),
                label,
                translation,
                region,
                relationship,
                width,
                height,
            )
            fields.append(field)
            used_labels.append(label.bbox)
            dark_right_geometries.append((x1, x2, y))

    # Recover a weak/missed line when several neighboring office lines establish
    # a stable right-hand column (for example a low-contrast first row).
    if len(dark_right_geometries) >= 2:
        common_x1 = round(float(np.median([item[0] for item in dark_right_geometries])))
        common_x2 = round(float(np.median([item[1] for item in dark_right_geometries])))
        min_y = min(item[2] for item in dark_right_geometries) - 45
        max_y = max(item[2] for item in dark_right_geometries) + 45
        for label in english_lines:
            if any(bbox_iou(label.bbox, used) > 0.4 for used in used_labels):
                continue
            label_y = round((label.bbox[1] + label.bbox[3]) / 2)
            if not (min_y <= label_y <= max_y and label.bbox[2] < common_x1):
                continue
            patch = page_gray[label.bbox[1] : label.bbox[3], label.bbox[0] : label.bbox[2]]
            letters = "".join(char for char in label.text if char.isalpha())
            if patch.size == 0 or float(np.mean(patch)) >= 205 or not letters:
                continue
            if len(letters) > 3 and letters.isupper():
                continue
            start_x = max(label.bbox[2] + 8, common_x1 - int((common_x2 - common_x1) * 0.45))
            region = VisualRegion(
                "INPUT_LINE",
                (start_x, label_y - 18, common_x2 + 4, label_y + 7),
                0.68,
                "inferred_from_neighbor_lines",
            )
            field = make_field(
                page_number,
                len(fields) + 1,
                slugify(label.text),
                label,
                None,
                region,
                "RIGHT_OF",
                width,
                height,
            )
            fields.append(field)
            used_labels.append(label.bbox)

    # Signature and declaration-date regions. Reject page-spanning section
    # borders, then infer a missing sibling line from the detected columns.
    semantic_line_labels = [
        label
        for label in english_lines
        if re.search(r"(?i)\b(signature|date)\b", label.text)
        and not any(bbox_iou(label.bbox, used) > 0.4 for used in used_labels)
    ]
    line_assignments: dict[int, tuple[int, int, int, int]] = {}
    for label_index, label in enumerate(semantic_line_labels):
        center_x = (label.bbox[0] + label.bbox[2]) / 2
        candidates = [
            line
            for line in horizontal_lines
            if 20 < line[1] - label.bbox[3] <= 140
            and line[0] - 20 <= center_x <= line[2] + 20
            and 180 <= line[2] - line[0] <= width * 0.45
        ]
        if candidates:
            line_assignments[label_index] = min(
                candidates,
                key=lambda item: (
                    abs(item[0] - label.bbox[0]),
                    item[1] - label.bbox[3],
                    -(item[2] - item[0]),
                ),
            )
    detected_widths = [line[2] - line[0] for line in line_assignments.values()]
    detected_y = [line[1] for line in line_assignments.values()]
    for label_index, label in enumerate(semantic_line_labels):
        inferred = False
        if label_index in line_assignments:
            x1, y, x2, _ = line_assignments[label_index]
        elif detected_widths and detected_y:
            inferred = True
            line_width = round(float(np.median(detected_widths)))
            x1 = max(0, label.bbox[0])
            x2 = min(width, x1 + line_width)
            y = round(float(np.median(detected_y)))
        else:
            continue
        relationship = "SIGNATURE_BELOW" if "signature" in label.text.casefold() else "BELOW"
        region_type = "SIGNATURE_AREA" if relationship == "SIGNATURE_BELOW" else "INPUT_LINE"
        translation = translation_below(label, y, words)
        region_top = (
            translation.bbox[3] + 5
            if translation
            else round(label.bbox[3] + (y - label.bbox[3]) * 0.5)
        )
        region = VisualRegion(
            region_type,
            (x1, region_top, x2, y + 5),
            0.66 if inferred else 0.82,
            "inferred_from_sibling_lines" if inferred else "opencv_hough_line",
        )
        field = make_field(
            page_number,
            len(fields) + 1,
            slugify(label.text),
            label,
            translation,
            region,
            relationship,
            width,
            height,
        )
        fields.append(field)
        used_labels.append(label.bbox)

    # Radio groups: question line followed by exactly two nearby circles.
    for question in [line for line in english_lines if "?" in line.text]:
        qx1, _, qx2, qy2 = question.bbox
        nearby = [
            circle
            for circle in circles
            if 10 <= circle[1] - qy2 <= 85 and qx1 - 25 <= circle[0] <= max(qx2 + 80, qx1 + 250)
        ]
        nearby.sort(key=lambda item: item[0])
        if len(nearby) < 2:
            continue
        pair = min(
            ((nearby[i], nearby[i + 1]) for i in range(len(nearby) - 1)),
            key=lambda item: abs((item[1][0] - item[0][0]) - 114),
        )
        if not (55 <= pair[1][0] - pair[0][0] <= 190):
            continue
        option_regions = []
        for circle in pair:
            cx, cy, radius = circle
            option_regions.append((cx - radius - 2, cy - radius - 2, cx + radius + 2, cy + radius + 2))
        group_bbox = (
            option_regions[0][0],
            min(item[1] for item in option_regions),
            min(width, option_regions[-1][2] + 80),
            max(item[3] for item in option_regions) + 22,
        )
        region = VisualRegion("RADIO_GROUP", group_bbox, 0.82, "opencv_hough_circles")
        translation = translation_below(question, group_bbox[1], words)
        field = make_field(
            page_number,
            len(fields) + 1,
            slugify(question.text),
            question,
            translation,
            region,
            "GROUP_BELOW",
            width,
            height,
        )
        options = []
        for option_index, (value, option_bbox) in enumerate(zip(("yes", "no"), option_regions), start=1):
            label_bbox = (
                option_bbox[2] + 5,
                option_bbox[1],
                min(width, option_bbox[2] + 75),
                option_bbox[3] + 24,
            )
            options.append(
                {
                    "option_id": f"{field['field_id']}_opt_{option_index}",
                    "value": value,
                    "label": {
                        "label_id": f"{field['field_id']}_opt_label_{option_index}",
                        "primary_text": value.title(),
                        "primary_language": "en",
                        "translations": {"en": value.title()},
                        "semantic_class": "RADIO_LABEL",
                        "bbox": normalized_bbox(label_bbox, width, height),
                        "ocr_confidence": 0.6,
                    },
                    "input_region": {
                        "region_id": f"{field['field_id']}_opt_region_{option_index}",
                        "region_type": "RADIO_BUTTON",
                        "bbox": normalized_bbox(option_bbox, width, height),
                        "detection_confidence": 0.86,
                    },
                    "relationship": {
                        "relationship_id": f"{field['field_id']}_opt_rel_{option_index}",
                        "type": "RADIO_BEFORE",
                        "confidence": 0.8,
                        "method": "rule_based",
                    },
                }
            )
        field["options"] = options
        fields.append(field)
        used_labels.append(question.bbox)

    # Dedicated checkbox detector. Label OCR is helpful but intentionally not
    # required because Myanmar option text may not be recognized reliably.
    for checkbox_candidate in checkbox_analysis["filtered"]:
        raw_square = checkbox_candidate.bbox
        sx1, sy1, sx2, sy2 = raw_square
        anchor_words = [
            word
            for word in words
            if has_latin(word.text)
            and sx2 + 3 <= word.bbox[0] <= sx2 + 32
            and sy1 - 8 <= word.center[1] <= sy2 + 8
        ]
        if anchor_words:
            anchor = min(anchor_words, key=lambda item: item.bbox[0])
            candidate_words = [
                word
                for word in words
                if has_latin(word.text)
                and anchor.bbox[0] - 2 <= word.bbox[0] <= sx2 + 240
                and abs(word.center[1] - anchor.center[1]) <= 9
            ]
            label_lines = group_text_lines(candidate_words, y_tolerance=9, max_gap=35)
            label = min(label_lines, key=lambda item: item.bbox[0]) if label_lines else None
        else:
            label = None
        if label is None:
            label = TextLine(
                text="Checkbox option",
                bbox=(sx2 + 4, sy1, min(width, sx2 + 120), sy2),
                confidence=0.0,
                words=[],
            )
        if label.text.upper() in {"DETAILS", "FORM"}:
            continue
        padding = CHECKBOX_PARAMETERS["output_padding_px"]
        square = (
            max(0, sx1 - padding),
            max(0, sy1 - padding),
            min(width, sx2 + padding),
            min(height, sy2 + padding),
        )
        region = VisualRegion(
            "CHECKBOX",
            square,
            checkbox_candidate.confidence,
            checkbox_candidate.source_detector,
        )
        translation = translation_below(label, sy2 + 45, words)
        field = make_field(
            page_number,
            len(fields) + 1,
            slugify(label.text),
            label,
            translation,
            region,
            "CHECKBOX_BEFORE",
            width,
            height,
        )
        fields.append(field)

    fields, input_line_removals = filter_emitted_input_lines(
        fields,
        width,
        height,
        [*contour_analysis["merged"], *line_analysis["merged"]],
        [(word.text, word.bbox) for word in words],
        [item.bbox for item in contour_analysis["column_boundaries"]],
    )

    fields.sort(key=lambda item: (item["label"]["bbox"][1], item["label"]["bbox"][0]))
    sections = detect_sections(image, lines, width, height)
    for field in fields:
        section_id = section_for(field, sections)
        if section_id:
            field["section_id"] = section_id

    analysis = {
        "page_number": page_number,
        "source_file": str(image_path),
        "quality": detect_quality(image),
        "counts": {
            "ocr_words": len(words),
            "ocr_lines": len(lines),
            "dark_regions": len(dark_regions),
            "input_boxes": len(boxes),
            "horizontal_lines": len(horizontal_lines),
            "circle_candidates": len(circles),
            "fields": len(fields),
            "sections": len(sections),
        },
        "ocr_words": [
            {"text": word.text, "confidence": word.confidence, "bbox": list(word.bbox), "source": word.source}
            for word in words
        ],
        "visual_regions": [
            {"region_type": item.region_type, "bbox": list(item.bbox), "confidence": item.confidence, "source": item.source}
            for item in boxes
        ],
        "horizontal_lines": [list(item) for item in horizontal_lines],
        "circle_candidates": [list(item) for item in circles],
        "input_line_rejections": input_line_removals,
    }
    if args.candidate_diagnostics:
        combined_merged = [*contour_analysis["merged"], *line_analysis["merged"]]
        combined_filtered = [*contour_analysis["filtered"], *line_analysis["filtered"]]
        combined_rejected = [*contour_analysis["rejected"], *line_analysis["rejected"]]
        analysis["candidate_diagnostics"] = {
            "detector_version": "detector_v2_1",
            "parameters": DETECTOR_V2_PARAMETERS,
            "raw_contours": [item.to_dict() for item in contour_analysis["raw"]],
            "raw_lines": [item.to_dict() for item in line_analysis["raw"]],
            "merged_candidates": [item.to_dict() for item in combined_merged],
            "filtered_candidates": [item.to_dict() for item in combined_filtered],
            "rejected_candidates": [item.to_dict() for item in combined_rejected],
            "column_boundaries": [item.to_dict() for item in contour_analysis["column_boundaries"]],
            "rejection_reason_counts": rejection_counts(combined_rejected),
        }
        analysis["checkbox_diagnostics"] = {
            "detector_version": "checkbox_detector_v1",
            "parameters": CHECKBOX_PARAMETERS,
            "raw_checkbox_candidates": [item.to_dict() for item in checkbox_analysis["raw"]],
            "filtered_checkbox_candidates": [item.to_dict() for item in checkbox_analysis["filtered"]],
            "rejected_checkbox_candidates": [item.to_dict() for item in checkbox_analysis["rejected"]],
            "checkbox_groups": checkbox_analysis["groups"],
        }
        analysis["_candidate_overlay_items"] = combined_merged + contour_analysis["column_boundaries"]
        analysis["_checkbox_overlay_items"] = checkbox_analysis["raw"]
    page = {
        "page_id": f"page_{page_number}",
        "page_number": page_number,
        "source_file": image_path.name,
        "width_px": width,
        "height_px": height,
        "rotation_degrees": 0,
        "anchors": [
            {
                "anchor_id": f"auto_anchor_p{page_number}_{index:02d}",
                "text": section["title"],
                "language": "en",
                "bbox": section["bbox"],
                "ocr_confidence": section["confidence"],
                "weight": 0.8,
            }
            for index, section in enumerate(sections, start=1)
        ],
        "sections": sections,
        "fields": fields,
        "unassigned_regions": [],
    }
    return page, analysis, draw_overlay(image, fields, sections, width, height)


def ensure_unique_keys(pages: list[dict[str, Any]]) -> None:
    fields = [field for page in pages for field in page["fields"]]
    counts: dict[str, int] = {}
    for field in fields:
        base = field["key"]
        counts[base] = counts.get(base, 0) + 1
    used: set[str] = set()
    generic = {"name", "contact_number", "date", "address"}
    for field in fields:
        key = field["key"]
        if counts[key] > 1 or key in generic:
            section = field.get("section_id", "")
            section_key = re.sub(r"^auto_sec_", "", section)
            section_key = re.sub(r"_details$", "", section_key)
            if section_key and not key.startswith(section_key + "_"):
                key = f"{section_key}_{key}"
        candidate = key
        suffix = 2
        while candidate in used:
            candidate = f"{key}_{suffix}"
            suffix += 1
        field["key"] = candidate[:128]
        used.add(field["key"])


def main() -> int:
    args = parse_args()
    command = configure_tesseract(args.tesseract_cmd)
    requested_languages = set(args.languages.split("+"))
    missing = requested_languages - set(pytesseract.get_languages(config=""))
    if missing:
        raise RuntimeError(f"Missing Tesseract languages: {sorted(missing)}")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "overlays").mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    for page_number, image_path in enumerate(args.images, start=1):
        page, analysis, overlay = build_page(page_number, image_path.resolve(), args)
        pages.append(page)
        analyses.append(analysis)
        cv2.imwrite(str(args.artifacts / "overlays" / f"page_{page_number}_auto_overlay.png"), overlay)
        if args.candidate_diagnostics:
            diagnostics_dir = args.artifacts / "candidate_diagnostics" / f"page_{page_number}"
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            diagnostics = analysis["candidate_diagnostics"]
            for name in (
                "raw_contours",
                "raw_lines",
                "merged_candidates",
                "filtered_candidates",
                "rejected_candidates",
            ):
                (diagnostics_dir / f"{name}.json").write_text(
                    json.dumps(diagnostics[name], ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            candidate_items = analysis.pop("_candidate_overlay_items")
            cv2.imwrite(
                str(diagnostics_dir / "candidate_overlay.png"),
                draw_candidate_overlay(cv2.imread(str(image_path)), candidate_items),
            )
            checkbox_diagnostics = analysis["checkbox_diagnostics"]
            for name in (
                "raw_checkbox_candidates",
                "filtered_checkbox_candidates",
                "rejected_checkbox_candidates",
                "checkbox_groups",
            ):
                (diagnostics_dir / f"{name}.json").write_text(
                    json.dumps(checkbox_diagnostics[name], ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            checkbox_items = analysis.pop("_checkbox_overlay_items")
            cv2.imwrite(
                str(diagnostics_dir / "checkbox_overlay.png"),
                draw_checkbox_overlay(cv2.imread(str(image_path)), checkbox_items),
            )
        print(
            f"Page {page_number}: {analysis['counts']['ocr_words']} OCR words, "
            f"{analysis['counts']['input_boxes']} boxes, {analysis['counts']['fields']} draft fields"
        )

    ensure_unique_keys(pages)
    total_fields = sum(len(page["fields"]) for page in pages)
    template = {
        "schema_version": "1.0.0",
        "template_id": f"tpl_{args.template_code}_auto_draft",
        "template_name": args.template_name,
        "template_code": args.template_code,
        "version": args.version,
        "document_class": args.document_class,
        "status": "review_required",
        "description": "Automatically generated rule-based baseline template draft.",
        "languages": ["my", "en"],
        "coordinate_system": {
            "type": "normalized_0_1",
            "origin": "top_left",
            "bbox_order": "x_min_y_min_x_max_y_max",
        },
        "source": {
            "blank_document_id": f"{args.template_code}_automatic_input",
            "original_filename": args.images[0].name,
            "mime_type": "image/png",
        },
        "pages": pages,
        "ocr_config": {
            "default_engine": "tesseract",
            "languages": ["my", "en"],
            "confidence_threshold": args.min_ocr_confidence / 100.0,
            "digit_normalization": "preserve",
            "unicode_normalization": "NFC",
            "preprocessing": ["deskew", "denoise", "contrast", "orientation_correction"],
            "engine_options": {"tesseract_languages": args.languages, "psm": 3},
        },
        "recognition": {
            "page_count": len(pages),
            "auto_match_threshold": 0.9,
            "manual_review_threshold": 0.75,
        },
        "review": {
            "status": "pending",
            "required": True,
            "total_fields": total_fields,
            "reviewed_fields": 0,
            "notes": "Rule-based automatic draft. Review every label, region, key, type, relationship, and OCR route before approval.",
        },
        "metadata": {
            "generator": "scripts/automatic_template_registration.py",
            "baseline": "tesseract_opencv_spatial_rules_v2_1_life_checkbox_recovery_v1",
            "tesseract_executable": command,
        },
    }

    from jsonschema import Draft202012Validator

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(template), key=lambda item: list(item.path))
    if errors:
        messages = [f"{'/'.join(map(str, error.path))}: {error.message}" for error in errors]
        raise ValueError("Generated draft failed schema validation:\n" + "\n".join(messages[:20]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    analysis_path = args.artifacts / "analysis.json"
    analysis_path.write_text(json.dumps({"pages": analyses}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Draft fields: {total_fields}")
    print(f"Schema validation: passed")
    print(f"Draft template: {args.output.resolve()}")
    print(f"Analysis artifacts: {args.artifacts.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
