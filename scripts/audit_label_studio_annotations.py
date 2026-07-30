#!/usr/bin/env python3
"""Audit Label Studio template-registration exports against their source forms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import fitz
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

FORM_SPECS = {
    "vehicle_damage_claim_label_studio.json": {
        "form_id": "vehicle_damage_claim_v1",
        "name": "Vehicle Damage Claim",
        "source_pages": [
            ROOT / "data" / "Vehicle Damage Claim Form - Page(1).png",
            ROOT / "data" / "Vehicle Damage Claim Form - Page(2).png",
        ],
    },
    "fire_insurance_claim_form.json": {
        "form_id": "fire_insurance_claim_v1",
        "name": "Fire Insurance Claim",
        "source": ROOT / "data" / "fire_insurance_claim_form.pdf",
    },
    "death_claim_annotation.json": {
        "form_id": "life_insurance_death_claim_v1",
        "name": "Life Insurance Death Claim",
        "source": ROOT / "data" / "life_insurance_claim_form.pdf",
    },
    "health_insurance_claim_label_studio.json": {
        "form_id": "health_insurance_claim_v1",
        "name": "Health Insurance Claim",
        "source": ROOT / "data" / "health_insurance_claim_form.pdf",
    },
    "health-insurance_json(new).json": {
        "form_id": "health_insurance_claim_v2",
        "name": "Health Insurance Claim v2",
        "source": ROOT / "data" / "health_insurance_claim_form(new).pdf",
    },
    "equipment_damage_claim.json": {
        "form_id": "equipment_damage_claim_v1",
        "name": "Equipment Damage Claim",
        "source": ROOT / "data" / "equipment_damage_claim.pdf",
    },
    "public_utility_service.json": {
        "form_id": "public_utility_service_compensation_v1",
        "name": "Public Utility Service Compensation",
        "source": ROOT / "data" / "public_utility_service_compensation.pdf",
    },
    "travel_claim_annotation.json": {
        "form_id": "travel_delay_claim_v1",
        "name": "Travel Delay Claim",
        "source": ROOT / "data" / "travel_delay_claim.pdf",
        "selected_pages": [1],
    },
}

SEMANTIC_LABELS = {
    "OCR_TEXT",
    "FORM_TITLE",
    "SECTION_HEADER",
    "FIELD_LABEL",
    "CHECKBOX_LABEL",
    "RADIO_LABEL",
    "TABLE_HEADER",
    "INSTRUCTION",
    "SIGNATURE_LABEL",
    "FOOTER",
    "PAGE_NUMBER",
    "OTHER",
}
VISUAL_LABELS = {
    "TEXT_INPUT_BOX",
    "MULTILINE_BOX",
    "INPUT_LINE",
    "CHECKBOX",
    "CHECKBOX_GROUP",
    "RADIO_BUTTON",
    "RADIO_GROUP",
    "TABLE",
    "TABLE_CELL",
    "SIGNATURE_AREA",
    "PHOTO_AREA",
    "STAMP_AREA",
    "CHARACTER_BOX_GROUP",
}
ALLOWED_REGION_LABELS = SEMANTIC_LABELS | VISUAL_LABELS
ALLOWED_RELATION_LABELS = {
    "BELOW",
    "ABOVE",
    "RIGHT_OF",
    "INSIDE",
    "GROUP_BELOW",
    "CHECKBOX_BEFORE",
    "CHECKBOX_AFTER",
    "RADIO_BEFORE",
    "RADIO_AFTER",
    "TABLE_BELOW",
    "SIGNATURE_BELOW",
    "HAS_TRANSLATION",
    "NO_RELATION",
}

COLORS = {
    "FORM_TITLE": (210, 80, 20),
    "SECTION_HEADER": (255, 160, 0),
    "FIELD_LABEL": (20, 160, 20),
    "TABLE_HEADER": (70, 90, 180),
    "CHECKBOX_LABEL": (180, 40, 170),
    "RADIO_LABEL": (180, 120, 0),
    "SIGNATURE_LABEL": (200, 40, 90),
    "TEXT_INPUT_BOX": (20, 190, 20),
    "MULTILINE_BOX": (20, 160, 80),
    "INPUT_LINE": (0, 150, 255),
    "CHECKBOX": (190, 40, 190),
    "CHECKBOX_GROUP": (160, 50, 180),
    "RADIO_BUTTON": (190, 130, 0),
    "RADIO_GROUP": (210, 90, 0),
    "TABLE": (40, 40, 220),
    "TABLE_CELL": (80, 110, 190),
    "SIGNATURE_AREA": (220, 50, 100),
}


@dataclass
class Region:
    region_id: str
    label: str
    bbox_percent: tuple[float, float, float, float]
    width_px: int
    height_px: int
    text: str = ""

    @property
    def bbox_normalized(self) -> tuple[float, float, float, float]:
        x, y, width, height = self.bbox_percent
        return x / 100, y / 100, (x + width) / 100, (y + height) / 100

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_normalized
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Relation:
    source_id: str
    target_id: str
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit all configured annotation exports.")
    parser.add_argument("--annotations-dir", type=Path, default=ROOT / "data" / "annotations")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "annotation_audit")
    return parser.parse_args()


def issue(severity: str, code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"severity": severity, "code": code, "message": message, "details": details}


def infer_page_number(task: dict[str, Any], task_index: int) -> int:
    data = task.get("data", {})
    if isinstance(data.get("page_number"), int):
        return int(data["page_number"])
    name = unquote(str(data.get("source_filename") or data.get("image") or ""))
    patterns = [r"page[_\s(.-]*(\d+)", r"form-(\d+)\.png", r"-(\d+)\s*-\s*copy"]
    for pattern in patterns:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return task_index


def parse_annotation(annotation: dict[str, Any]) -> tuple[dict[str, Region], list[Relation], list[dict[str, Any]]]:
    rectangle_results: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}
    relations: list[Relation] = []
    raw_relations: list[dict[str, Any]] = []
    for result in annotation.get("result", []):
        result_type = result.get("type")
        if result_type == "rectanglelabels":
            rectangle_results[result["id"]] = result
        elif result_type == "textarea":
            values = result.get("value", {}).get("text", [])
            texts[result.get("id", "")] = "\n".join(str(value) for value in values).strip()
        elif result_type == "relation":
            labels = result.get("labels") or result.get("value", {}).get("labels") or []
            for label in labels:
                relations.append(Relation(result.get("from_id", ""), result.get("to_id", ""), label))
            raw_relations.append(result)

    regions: dict[str, Region] = {}
    for region_id, result in rectangle_results.items():
        value = result.get("value", {})
        labels = value.get("rectanglelabels", [])
        label = labels[0] if labels else "UNLABELED"
        regions[region_id] = Region(
            region_id=region_id,
            label=label,
            bbox_percent=(
                float(value.get("x", 0)),
                float(value.get("y", 0)),
                float(value.get("width", 0)),
                float(value.get("height", 0)),
            ),
            width_px=int(result.get("original_width") or 0),
            height_px=int(result.get("original_height") or 0),
            text=texts.get(region_id, ""),
        )
    return regions, relations, raw_relations


def iou(first: Region, second: Region) -> float:
    ax1, ay1, ax2, ay2 = first.bbox_normalized
    bx1, by1, bx2, by2 = second.bbox_normalized
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if intersection <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return intersection / max(1e-12, area_a + area_b - intersection)


def contains(outer: Region, inner: Region, margin: float = 0.003) -> bool:
    x1, y1, x2, y2 = outer.bbox_normalized
    cx, cy = inner.center
    return x1 - margin <= cx <= x2 + margin and y1 - margin <= cy <= y2 + margin


def has_latin(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def has_myanmar(text: str) -> bool:
    return any("\u1000" <= character <= "\u109f" for character in text)


def relation_pair_is_valid(relation: Relation, regions: dict[str, Region]) -> bool:
    if relation.source_id not in regions or relation.target_id not in regions:
        return False
    source = regions[relation.source_id]
    target = regions[relation.target_id]
    if relation.label == "HAS_TRANSLATION":
        return source.label in SEMANTIC_LABELS and target.label in SEMANTIC_LABELS
    if relation.label in {"BELOW", "ABOVE", "RIGHT_OF"}:
        return (
            source.label in SEMANTIC_LABELS
            and target.label
            in {
                "TEXT_INPUT_BOX",
                "MULTILINE_BOX",
                "INPUT_LINE",
                "CHECKBOX_GROUP",
                "RADIO_GROUP",
            }
        ) or (
            relation.label == "ABOVE"
            and source.label == "SIGNATURE_LABEL"
            and target.label == "SIGNATURE_AREA"
        )
    if relation.label in {"CHECKBOX_BEFORE", "CHECKBOX_AFTER"}:
        return source.label == "CHECKBOX" and target.label == "CHECKBOX_LABEL"
    if relation.label in {"RADIO_BEFORE", "RADIO_AFTER"}:
        return source.label == "RADIO_BUTTON" and target.label == "RADIO_LABEL"
    if relation.label == "GROUP_BELOW":
        return source.label == "RADIO_LABEL" and target.label == "RADIO_GROUP"
    if relation.label == "SIGNATURE_BELOW":
        return source.label == "SIGNATURE_LABEL" and target.label == "SIGNATURE_AREA"
    if relation.label == "TABLE_BELOW":
        return source.label == "SECTION_HEADER" and target.label == "TABLE"
    if relation.label == "INSIDE":
        return (
            (source.label == "TABLE_CELL" and target.label == "TABLE")
            or (source.label == "TABLE_HEADER" and target.label == "TABLE_CELL")
            or (
                source.label
                in {
                    "FIELD_LABEL",
                    "CHECKBOX_LABEL",
                    "RADIO_LABEL",
                    "INSTRUCTION",
                    "CHECKBOX_GROUP",
                    "RADIO_GROUP",
                }
                and target.label == "TABLE_CELL"
            )
        )
    if relation.label == "NO_RELATION":
        return True
    return False


def relation_geometry_is_valid(relation: Relation, regions: dict[str, Region]) -> bool:
    """Check that a directional relation agrees with page geometry."""
    if relation.source_id not in regions or relation.target_id not in regions:
        return False
    source = regions[relation.source_id]
    target = regions[relation.target_id]
    source_x, source_y = source.center
    target_x, target_y = target.center
    tolerance = 0.001

    if relation.label == "ABOVE":
        return target_y < source_y - tolerance
    if relation.label in {"BELOW", "GROUP_BELOW", "TABLE_BELOW", "SIGNATURE_BELOW"}:
        return target_y > source_y + tolerance
    if relation.label == "RIGHT_OF":
        return target_x > source_x + tolerance
    if relation.label in {"CHECKBOX_BEFORE", "RADIO_BEFORE"}:
        return source_x < target_x - tolerance
    if relation.label in {"CHECKBOX_AFTER", "RADIO_AFTER"}:
        return source_x > target_x + tolerance
    if relation.label == "INSIDE":
        return contains(target, source, margin=0.004)
    return True


def audit_task(
    task: dict[str, Any], task_index: int, page_number: int
) -> tuple[dict[str, Any], dict[str, Region], list[Relation]]:
    findings: list[dict[str, Any]] = []
    annotations = task.get("annotations", [])
    if len(annotations) != 1:
        findings.append(
            issue(
                "error",
                "annotation_count",
                f"Expected exactly one submitted annotation; found {len(annotations)}.",
            )
        )
    if not annotations:
        return {"task_index": task_index, "page_number": page_number, "findings": findings}, {}, []

    annotation = annotations[0]
    regions, relations, raw_relations = parse_annotation(annotation)
    inbound: dict[str, list[Relation]] = defaultdict(list)
    outbound: dict[str, list[Relation]] = defaultdict(list)
    for relation in relations:
        outbound[relation.source_id].append(relation)
        inbound[relation.target_id].append(relation)

    dimensions = {(region.width_px, region.height_px) for region in regions.values()}
    if len(dimensions) != 1:
        findings.append(issue("error", "mixed_dimensions", "Regions use inconsistent original dimensions.", dimensions=sorted(dimensions)))
    for region in regions.values():
        if region.label not in ALLOWED_REGION_LABELS:
            findings.append(
                issue(
                    "error",
                    "unknown_region_label",
                    "Region label is not present in the annotation contract.",
                    region_id=region.region_id,
                    label=region.label,
                )
            )
        x, y, width, height = region.bbox_percent
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > 100.0001 or y + height > 100.0001:
            findings.append(issue("error", "invalid_bbox", "Region has an invalid or out-of-page box.", region_id=region.region_id, label=region.label, bbox=region.bbox_percent))
        if region.label in SEMANTIC_LABELS and not region.text:
            severity = "warning" if region.label == "OTHER" else "error"
            findings.append(issue(severity, "missing_transcription", "Semantic text region has no transcription.", region_id=region.region_id, label=region.label))
        if region.label in VISUAL_LABELS and region.text:
            findings.append(issue("warning", "visual_has_text", "Visual region retains transcription text; verify this was not an OCR region relabeled without clearing text.", region_id=region.region_id, label=region.label, text=region.text))

    seen_relations: set[tuple[str, str, str]] = set()
    for relation in relations:
        key = (relation.source_id, relation.target_id, relation.label)
        if key in seen_relations:
            findings.append(issue("warning", "duplicate_relation", "Duplicate relationship.", source_id=relation.source_id, target_id=relation.target_id, relation=relation.label))
        seen_relations.add(key)
        if relation.source_id not in regions or relation.target_id not in regions:
            findings.append(issue("error", "orphan_relation", "Relationship endpoint does not exist.", source_id=relation.source_id, target_id=relation.target_id, relation=relation.label))
            continue
        if relation.label not in ALLOWED_RELATION_LABELS:
            findings.append(
                issue(
                    "error",
                    "unknown_relation_label",
                    "Relationship label is not present in the Label Studio annotation contract.",
                    source_id=relation.source_id,
                    target_id=relation.target_id,
                    relation=relation.label,
                )
            )
            continue
        if not relation_pair_is_valid(relation, regions):
            findings.append(issue("error", "invalid_relation_pair", "Relationship direction or endpoint labels are invalid.", source_id=relation.source_id, source_label=regions[relation.source_id].label, target_id=relation.target_id, target_label=regions[relation.target_id].label, relation=relation.label))
        elif not relation_geometry_is_valid(relation, regions):
            findings.append(
                issue(
                    "error",
                    "relation_geometry_mismatch",
                    "Relationship label or direction does not agree with the region geometry.",
                    source_id=relation.source_id,
                    source_label=regions[relation.source_id].label,
                    source_center=regions[relation.source_id].center,
                    target_id=relation.target_id,
                    target_label=regions[relation.target_id].label,
                    target_center=regions[relation.target_id].center,
                    relation=relation.label,
                )
            )
        if relation.label == "HAS_TRANSLATION":
            source = regions[relation.source_id]
            target = regions[relation.target_id]
            if has_myanmar(source.text) and has_latin(target.text) and not has_latin(source.text):
                findings.append(issue("warning", "translation_reversed", "HAS_TRANSLATION appears to run Burmese -> English; project convention is English -> Burmese.", source_id=source.region_id, source_text=source.text, target_id=target.region_id, target_text=target.text))

    primary_for_visual = {
        "TEXT_INPUT_BOX": {"BELOW", "ABOVE", "RIGHT_OF"},
        "MULTILINE_BOX": {"BELOW", "ABOVE", "RIGHT_OF"},
        "INPUT_LINE": {"BELOW", "ABOVE", "RIGHT_OF"},
        "CHECKBOX": {"CHECKBOX_BEFORE", "CHECKBOX_AFTER"},
        "RADIO_BUTTON": {"RADIO_BEFORE", "RADIO_AFTER"},
        "RADIO_GROUP": {"GROUP_BELOW", "INSIDE"},
        "SIGNATURE_AREA": {"SIGNATURE_BELOW", "ABOVE"},
        "TABLE": {"TABLE_BELOW"},
        "TABLE_CELL": {"INSIDE"},
    }
    for region in regions.values():
        expected = primary_for_visual.get(region.label)
        if not expected:
            continue
        connected = [item for item in inbound[region.region_id] + outbound[region.region_id] if item.label in expected]
        if not connected:
            severity = "warning" if region.label in {"TABLE", "TABLE_CELL"} else "error"
            findings.append(issue(severity, "unlinked_visual_region", "Visual region has no expected structural relationship.", region_id=region.region_id, label=region.label, expected_relations=sorted(expected)))
        elif region.label not in {"TABLE", "TABLE_CELL"} and len(connected) > 1:
            findings.append(issue("warning", "multiply_linked_visual_region", "Visual region has more than one primary relationship.", region_id=region.region_id, label=region.label, count=len(connected)))

    for region in regions.values():
        expected: set[str] | None = None
        if region.label == "FIELD_LABEL":
            expected = {"BELOW", "ABOVE", "RIGHT_OF", "INSIDE"}
        elif region.label == "CHECKBOX_LABEL":
            expected = {"CHECKBOX_BEFORE", "CHECKBOX_AFTER"}
        elif region.label == "SIGNATURE_LABEL":
            expected = {"SIGNATURE_BELOW", "ABOVE"}
        elif region.label == "TABLE_HEADER":
            expected = {"INSIDE"}
        is_translation_target = any(item.label == "HAS_TRANSLATION" for item in inbound[region.region_id])
        if expected and not is_translation_target and not any(item.label in expected for item in inbound[region.region_id] + outbound[region.region_id]):
            findings.append(issue("warning", "unlinked_semantic_region", "Semantic label has no expected field/structure relationship.", region_id=region.region_id, label=region.label, text=region.text, expected_relations=sorted(expected)))

    region_list = list(regions.values())
    for first_index, first in enumerate(region_list):
        for second in region_list[first_index + 1 :]:
            overlap = iou(first, second)
            if overlap >= 0.985 and first.label == second.label:
                findings.append(issue("warning", "duplicate_region", "Two same-class regions nearly duplicate one another.", first_id=first.region_id, second_id=second.region_id, label=first.label, iou=round(overlap, 6)))

    tables = [region for region in regions.values() if region.label == "TABLE"]
    cells = [region for region in regions.values() if region.label == "TABLE_CELL"]
    headers = [region for region in regions.values() if region.label == "TABLE_HEADER"]
    for table in tables:
        contained_cells = [cell for cell in cells if contains(table, cell, margin=0.005)]
        if not contained_cells:
            findings.append(issue("error", "empty_table", "TABLE contains no detected TABLE_CELL centers.", table_id=table.region_id))
        for cell in contained_cells:
            if not any(item.label == "INSIDE" and item.source_id == cell.region_id and item.target_id == table.region_id for item in relations):
                findings.append(issue("warning", "missing_cell_table_inside", "TABLE_CELL is geometrically inside TABLE but lacks TABLE_CELL -> TABLE INSIDE.", table_id=table.region_id, cell_id=cell.region_id))
    for header in headers:
        containing_cells = [cell for cell in cells if contains(cell, header, margin=0.004)]
        if not containing_cells:
            findings.append(issue("warning", "header_outside_cell", "TABLE_HEADER center is not inside any TABLE_CELL.", header_id=header.region_id, text=header.text))
        elif not any(item.label == "INSIDE" and item.source_id == header.region_id and item.target_id in {cell.region_id for cell in containing_cells} for item in relations):
            findings.append(issue("warning", "missing_header_cell_inside", "TABLE_HEADER is geometrically inside a cell but lacks TABLE_HEADER -> TABLE_CELL INSIDE.", header_id=header.region_id, text=header.text))
    for first_index, first in enumerate(cells):
        for second in cells[first_index + 1 :]:
            overlap = iou(first, second)
            if overlap > 0.08:
                findings.append(issue("warning", "overlapping_table_cells", "TABLE_CELL regions overlap substantially.", first_id=first.region_id, second_id=second.region_id, iou=round(overlap, 6)))

    summary = {
        "task_index": task_index,
        "task_id": task.get("id"),
        "page_number": page_number,
        "image": task.get("data", {}).get("image"),
        "source_filename": task.get("data", {}).get("source_filename"),
        "region_count": len(regions),
        "relation_count": len(relations),
        "region_labels": dict(Counter(region.label for region in regions.values())),
        "relation_labels": dict(Counter(relation.label for relation in relations)),
        "dimensions": sorted([list(item) for item in dimensions]),
        "draft_created_at": annotation.get("draft_created_at"),
        "findings": findings,
    }
    return summary, regions, relations


def task_signature(regions: dict[str, Region], relations: list[Relation]) -> str:
    region_records = sorted(
        (
            region.label,
            tuple(round(value, 4) for value in region.bbox_percent),
            region.text,
        )
        for region in regions.values()
    )
    id_to_record = {
        region.region_id: (region.label, tuple(round(value, 4) for value in region.bbox_percent), region.text)
        for region in regions.values()
    }
    relation_records = sorted(
        (id_to_record.get(item.source_id), id_to_record.get(item.target_id), item.label)
        for item in relations
    )
    return hashlib.sha256(json.dumps([region_records, relation_records], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_source_page(spec: dict[str, Any], page_number: int, width: int, height: int) -> np.ndarray:
    if "source_pages" in spec:
        path = spec["source_pages"][page_number - 1]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
    else:
        document = fitz.open(spec["source"])
        page = document[page_number - 1]
        scale = max(width / page.rect.width, height / page.rect.height)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
        image = cv2.cvtColor(array[:, :, :3], cv2.COLOR_RGB2BGR)
    if image.shape[1] != width or image.shape[0] != height:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


def draw_overlay(image: np.ndarray, regions: dict[str, Region], relations: list[Relation]) -> np.ndarray:
    overlay = image.copy()
    for index, region in enumerate(sorted(regions.values(), key=lambda item: (item.bbox_percent[1], item.bbox_percent[0])), start=1):
        x, y, width, height = region.bbox_percent
        x1 = round(x / 100 * image.shape[1])
        y1 = round(y / 100 * image.shape[0])
        x2 = round((x + width) / 100 * image.shape[1])
        y2 = round((y + height) / 100 * image.shape[0])
        color = COLORS.get(region.label, (120, 120, 120))
        thickness = 3 if region.label == "TABLE" else 2
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
        label = f"{index}:{region.label}"
        cv2.putText(overlay, label[:38], (x1, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
    return overlay


def make_contact_sheet(images: list[tuple[str, np.ndarray]], output: Path) -> None:
    target_width = 700
    rendered: list[tuple[str, np.ndarray]] = []
    for title, image in images:
        scale = target_width / image.shape[1]
        resized = cv2.resize(image, (target_width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        rendered.append((title, resized))
    total_height = sum(image.shape[0] + 45 for _, image in rendered)
    sheet = np.full((total_height, target_width, 3), 255, dtype=np.uint8)
    y = 0
    for title, image in rendered:
        cv2.putText(sheet, title[:95], (8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
        y += 45
        sheet[y : y + image.shape[0]] = image
        y += image.shape[0]
    cv2.imwrite(str(output), sheet)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.output_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"forms": []}

    for annotation_name, spec in FORM_SPECS.items():
        annotation_path = args.annotations_dir / annotation_name
        form_findings: list[dict[str, Any]] = []
        if not annotation_path.is_file():
            report["forms"].append({"name": spec["name"], "annotation_file": str(annotation_path), "findings": [issue("error", "missing_annotation_file", "Annotation export is missing.")]})
            continue
        tasks = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        task_records = []
        page_to_tasks: dict[int, list[int]] = defaultdict(list)
        signatures: dict[int, list[tuple[int, str]]] = defaultdict(list)
        contact_images: list[tuple[str, np.ndarray]] = []
        for task_index, task in enumerate(tasks, start=1):
            page_number = infer_page_number(task, task_index)
            page_to_tasks[page_number].append(task_index)
            task_record, regions, relations = audit_task(task, task_index, page_number)
            task_records.append(task_record)
            signatures[page_number].append((task_index, task_signature(regions, relations)))
            if regions:
                first = next(iter(regions.values()))
                try:
                    source = load_source_page(spec, page_number, first.width_px, first.height_px)
                    overlay = draw_overlay(source, regions, relations)
                    overlay_path = overlays_dir / f"{annotation_path.stem}_task_{task_index}_page_{page_number}.png"
                    cv2.imwrite(str(overlay_path), overlay)
                    task_record["overlay"] = str(overlay_path.relative_to(args.output_dir))
                    contact_images.append((f"Task {task_index} / page {page_number}", overlay))
                except Exception as error:
                    task_record["findings"].append(issue("error", "source_render_failed", "Could not render source page for visual comparison.", error=str(error)))

        expected_page_count = len(spec.get("source_pages", []))
        if "source" in spec:
            expected_page_count = fitz.open(spec["source"]).page_count
        expected_pages = list(spec.get("selected_pages") or range(1, expected_page_count + 1))
        for page_number in expected_pages:
            if page_number not in page_to_tasks:
                form_findings.append(issue("error", "missing_page_task", "Source PDF/image page has no annotation task.", page_number=page_number))
        unexpected_pages = sorted(set(page_to_tasks) - set(expected_pages))
        for page_number in unexpected_pages:
            form_findings.append(
                issue(
                    "error",
                    "excluded_or_unknown_page_task",
                    "Annotation task maps to a page that is not selected for this dataset.",
                    page_number=page_number,
                )
            )
        for page_number, indexes in page_to_tasks.items():
            if len(indexes) > 1:
                page_signatures = [signature for _, signature in signatures[page_number]]
                identical = len(set(page_signatures)) == 1
                form_findings.append(issue("error", "duplicate_page_tasks", "More than one annotation task maps to the same source page.", page_number=page_number, task_indexes=indexes, identical=identical))

        if contact_images:
            contact_path = args.output_dir / f"{annotation_path.stem}_contact_sheet.png"
            make_contact_sheet(contact_images, contact_path)
        else:
            contact_path = None
        severity_counts = Counter(
            item["severity"]
            for item in form_findings
            + [finding for task_record in task_records for finding in task_record.get("findings", [])]
        )
        report["forms"].append(
            {
                "name": spec["name"],
                "form_id": spec["form_id"],
                "annotation_file": str(annotation_path.resolve()),
                "source": str((spec.get("source") or spec.get("source_pages", [None])[0]).resolve()),
                "task_count": len(tasks),
                "expected_page_count": expected_page_count,
                "selected_pages": expected_pages,
                "severity_counts": dict(severity_counts),
                "automated_status": (
                    "NEEDS_CORRECTION"
                    if severity_counts["error"]
                    else "REVIEW_WARNINGS"
                    if severity_counts["warning"]
                    else "PASS"
                ),
                "findings": form_findings,
                "tasks": task_records,
                "contact_sheet": str(contact_path.relative_to(args.output_dir)) if contact_path else None,
            }
        )

    json_path = args.output_dir / "audit.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown = ["# Annotation audit", ""]
    for form in report["forms"]:
        markdown.extend(
            [
                f"## {form['name']}",
                "",
                f"- Annotation: `{form['annotation_file']}`",
                f"- Tasks/selected pages: {form.get('task_count', 0)} / {len(form.get('selected_pages', []))}",
                f"- Automated status: **{form.get('automated_status', 'UNKNOWN')}**",
                f"- Findings: {form.get('severity_counts', {})}",
                f"- Contact sheet: `{form.get('contact_sheet')}`",
                "",
            ]
        )
        all_findings = [(None, item) for item in form.get("findings", [])]
        for task in form.get("tasks", []):
            all_findings.extend((task["task_index"], item) for item in task.get("findings", []))
        if not all_findings:
            markdown.append("No structural findings.\n")
            continue
        for task_index, finding in all_findings:
            prefix = f"Task {task_index}: " if task_index else ""
            markdown.append(
                f"- **{finding['severity'].upper()} `{finding['code']}`** - {prefix}{finding['message']} "
                f"`{json.dumps(finding.get('details', {}), ensure_ascii=False)}`"
            )
        markdown.append("")
    markdown_path = args.output_dir / "audit.md"
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"Audit JSON: {json_path}")
    print(f"Audit Markdown: {markdown_path}")
    for form in report["forms"]:
        print(f"{form['name']}: tasks={form.get('task_count')} expected_pages={form.get('expected_page_count')} findings={form.get('severity_counts')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
