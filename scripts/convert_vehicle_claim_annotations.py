"""Convert the reviewed Label Studio pilot into the OCR template schema.

This converter is intentionally explicit about business keys and field types. The
geometry, transcriptions, translations, relationships, and options come from the
reviewed Label Studio export; business semantics come from the mappings below.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


TEXT_LABELS = {
    "FIELD_LABEL",
    "CHECKBOX_LABEL",
    "RADIO_LABEL",
    "SIGNATURE_LABEL",
}
INPUT_REGION_LABELS = {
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

SECTION_KEYS = {
    (1, "FOR OFFICE USE ONLY"): "office_use_only",
    (1, "POLICYHOLDER DETAILS"): "policyholder_details",
    (1, "VEHICLE DETAILS"): "vehicle_details",
    (1, "DRIVER DETAILS"): "driver_details",
    (1, "ACCIDENT DETAILS"): "accident_details",
    (2, "DAMAGE DETAILS"): "damage_details",
    (2, "THIRD-PARTY / WITNESS DETAILS"): "third_party_witness_details",
    (2, "POLICE REPORT"): "police_report",
    (2, "DOCUMENTS ATTACHED"): "documents_attached",
    (2, "DECLARATION"): "declaration",
}

FIELD_KEYS = {
    (1, "Claim No"): "claim_no",
    (1, "Form No"): "form_no",
    (1, "Date Received"): "date_received",
    (1, "Branch"): "branch",
    (1, "Name"): "policyholder_name",
    (1, "NRC / ID"): "policyholder_nrc_id",
    (1, "Phone Number"): "policyholder_phone_number",
    (1, "Email"): "policyholder_email",
    (1, "Address"): "policyholder_address",
    (1, "Policy Number"): "policy_number",
    (1, "Insurance Type"): "insurance_type",
    (1, "Vehicle Registration No"): "vehicle_registration_no",
    (1, "Make / Brand"): "vehicle_make_brand",
    (1, "Model"): "vehicle_model",
    (1, "Year"): "vehicle_year",
    (1, "Colour"): "vehicle_colour",
    (1, "Engine No"): "engine_no",
    (1, "Chassis No"): "chassis_no",
    (1, "Odometer"): "odometer",
    (1, "Vehicle Use"): "vehicle_use",
    (1, "Driver Name"): "driver_name",
    (1, "Age"): "driver_age",
    (1, "Driving License No"): "driving_license_no",
    (1, "Valid Until"): "driving_license_valid_until",
    (1, "Relationship to Insured"): "driver_relationship_to_insured",
    (1, "Contact Number"): "driver_contact_number",
    (1, "Accident Date"): "accident_date",
    (1, "Accident Time"): "accident_time",
    (1, "Place / Location"): "accident_location",
    (1, "Weather Condition"): "weather_condition",
    (1, "Road Condition"): "road_condition",
    (1, "Purpose of Use"): "purpose_of_use",
    (1, "Description of Accident"): "accident_description",
    (2, "Damaged Parts"): "damaged_parts",
    (2, "Nature of Damage"): "nature_of_damage",
    (2, "Estimated Repair Cost"): "estimated_repair_cost",
    (2, "Garage / Workshop Name"): "garage_workshop_name",
    (2, "Vehicle Drivable?"): "vehicle_drivable",
    (2, "Towing Required?"): "towing_required",
    (2, "Third Party Name"): "third_party_name",
    (2, "Third Party Vehicle No"): "third_party_vehicle_no",
    (2, "Contact Number"): "third_party_contact_number",
    (2, "Insurance Company"): "third_party_insurance_company",
    (2, "Witness Name"): "witness_name",
    (2, "Witness Contact"): "witness_contact",
    (2, "Was report lodged?"): "police_report_lodged",
    (2, "Police Station"): "police_station",
    (2, "Report / FIR No"): "police_report_fir_no",
    (2, "Policy Copy"): "policy_copy_attached",
    (2, "Registration Card"): "registration_card_attached",
    (2, "Driving License"): "driving_license_attached",
    (2, "Photos"): "photos_attached",
    (2, "Repair Estimate"): "repair_estimate_attached",
    (2, "Police Report"): "police_report_attached",
    (2, "Other"): "other_document_attached",
    (2, "Insured Signature"): "insured_signature",
    (2, "Driver Signature"): "driver_signature",
    (2, "Date"): "declaration_date",
}

FIELD_SECTIONS = {
    "claim_no": "office_use_only",
    "form_no": "office_use_only",
    "date_received": "office_use_only",
    "branch": "office_use_only",
    "policyholder_name": "policyholder_details",
    "policyholder_nrc_id": "policyholder_details",
    "policyholder_phone_number": "policyholder_details",
    "policyholder_email": "policyholder_details",
    "policyholder_address": "policyholder_details",
    "policy_number": "policyholder_details",
    "insurance_type": "policyholder_details",
    "vehicle_registration_no": "vehicle_details",
    "vehicle_make_brand": "vehicle_details",
    "vehicle_model": "vehicle_details",
    "vehicle_year": "vehicle_details",
    "vehicle_colour": "vehicle_details",
    "engine_no": "vehicle_details",
    "chassis_no": "vehicle_details",
    "odometer": "vehicle_details",
    "vehicle_use": "vehicle_details",
    "driver_name": "driver_details",
    "driver_age": "driver_details",
    "driving_license_no": "driver_details",
    "driving_license_valid_until": "driver_details",
    "driver_relationship_to_insured": "driver_details",
    "driver_contact_number": "driver_details",
    "accident_date": "accident_details",
    "accident_time": "accident_details",
    "accident_location": "accident_details",
    "weather_condition": "accident_details",
    "road_condition": "accident_details",
    "purpose_of_use": "accident_details",
    "accident_description": "accident_details",
    "damaged_parts": "damage_details",
    "nature_of_damage": "damage_details",
    "estimated_repair_cost": "damage_details",
    "garage_workshop_name": "damage_details",
    "vehicle_drivable": "damage_details",
    "towing_required": "damage_details",
    "third_party_name": "third_party_witness_details",
    "third_party_vehicle_no": "third_party_witness_details",
    "third_party_contact_number": "third_party_witness_details",
    "third_party_insurance_company": "third_party_witness_details",
    "witness_name": "third_party_witness_details",
    "witness_contact": "third_party_witness_details",
    "police_report_lodged": "police_report",
    "police_station": "police_report",
    "police_report_fir_no": "police_report",
    "policy_copy_attached": "documents_attached",
    "registration_card_attached": "documents_attached",
    "driving_license_attached": "documents_attached",
    "photos_attached": "documents_attached",
    "repair_estimate_attached": "documents_attached",
    "police_report_attached": "documents_attached",
    "other_document_attached": "documents_attached",
    "insured_signature": "declaration",
    "driver_signature": "declaration",
    "declaration_date": "declaration",
}

TYPE_BY_KEY = {
    "policyholder_name": "person_name",
    "policyholder_nrc_id": "nrc_number",
    "policyholder_phone_number": "phone_number",
    "policyholder_email": "email",
    "policyholder_address": "address",
    "policy_number": "policy_number",
    "vehicle_registration_no": "text",
    "vehicle_year": "integer",
    "odometer": "integer",
    "driver_name": "person_name",
    "driver_age": "integer",
    "driving_license_valid_until": "date",
    "driver_contact_number": "phone_number",
    "accident_date": "date",
    "accident_time": "time",
    "accident_location": "address",
    "accident_description": "long_text",
    "estimated_repair_cost": "currency",
    "vehicle_drivable": "radio_group",
    "towing_required": "radio_group",
    "third_party_name": "person_name",
    "third_party_contact_number": "phone_number",
    "witness_name": "person_name",
    "witness_contact": "phone_number",
    "police_report_lodged": "radio_group",
    "policy_copy_attached": "checkbox",
    "registration_card_attached": "checkbox",
    "driving_license_attached": "checkbox",
    "photos_attached": "checkbox",
    "repair_estimate_attached": "checkbox",
    "police_report_attached": "checkbox",
    "other_document_attached": "checkbox",
    "insured_signature": "signature",
    "driver_signature": "signature",
    "declaration_date": "date",
}


@dataclass
class Region:
    id: str
    label: str
    bbox_percent: list[float]
    width_px: int
    height_px: int
    text_values: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(part.strip() for part in self.text_values if part.strip()).strip()

    @property
    def bbox(self) -> list[float]:
        x, y, width, height = self.bbox_percent
        return [
            round(x / 100.0, 6),
            round(y / 100.0, 6),
            round((x + width) / 100.0, 6),
            round((y + height) / 100.0, 6),
        ]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class Relation:
    source_id: str
    target_id: str
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/annotations/vehicle_damage_claim_label_studio.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/vehicle_damage_claim_template.json"),
    )
    return parser.parse_args()


def language_of(text: str) -> str:
    return "my" if re.search(r"[\u1000-\u109f\uaa60-\uaa7f]", text) else "en"


def union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        round(min(box[0] for box in boxes), 6),
        round(min(box[1] for box in boxes), 6),
        round(max(box[2] for box in boxes), 6),
        round(max(box[3] for box in boxes), 6),
    ]


def parse_task(task: dict[str, Any]) -> tuple[dict[str, Region], list[Relation]]:
    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not annotations:
        raise ValueError(f"Task {task.get('id')} has no submitted annotation.")
    annotation = annotations[-1]
    regions: dict[str, Region] = {}
    pending_text: dict[str, list[str]] = {}
    relations: list[Relation] = []

    for result in annotation.get("result", []):
        result_type = result.get("type")
        result_id = result.get("id")
        value = result.get("value", {})
        if result_type == "rectanglelabels":
            labels = value.get("rectanglelabels", [])
            if len(labels) != 1:
                raise ValueError(f"Region {result_id} must have exactly one class.")
            regions[result_id] = Region(
                id=result_id,
                label=labels[0],
                bbox_percent=[value[k] for k in ("x", "y", "width", "height")],
                width_px=int(result["original_width"]),
                height_px=int(result["original_height"]),
            )
        elif result_type == "textarea":
            pending_text.setdefault(result_id, []).extend(value.get("text", []))
        elif result_type == "relation":
            labels = result.get("labels") or value.get("labels", [])
            if len(labels) != 1:
                raise ValueError(
                    f"Relation {result.get('from_id')}->{result.get('to_id')} "
                    "must have exactly one class."
                )
            relations.append(
                Relation(result["from_id"], result["to_id"], labels[0])
            )

    for region_id, texts in pending_text.items():
        if region_id in regions:
            regions[region_id].text_values.extend(texts)

    for relation in relations:
        if relation.source_id not in regions or relation.target_id not in regions:
            raise ValueError(f"Orphan relation: {relation}")
    return regions, relations


def related_translation_ids(region_id: str, relations: list[Relation]) -> list[str]:
    return [
        relation.target_id
        for relation in relations
        if relation.label == "HAS_TRANSLATION" and relation.source_id == region_id
    ]


def make_label(
    region: Region,
    regions: dict[str, Region],
    relations: list[Relation],
) -> dict[str, Any]:
    if not region.text:
        raise ValueError(f"Text label region {region.id} has no transcription.")
    translation_regions = [
        regions[region_id]
        for region_id in related_translation_ids(region.id, relations)
    ]
    all_regions = [region, *translation_regions]
    translations = {item_lang: item.text for item in all_regions if (item_lang := language_of(item.text))}
    return {
        "label_id": f"label_{region.id}",
        "primary_text": region.text,
        "primary_language": language_of(region.text),
        "translations": translations,
        "semantic_class": region.label,
        "bbox": union_bbox([item.bbox for item in all_regions]),
        "ocr_confidence": 1.0,
    }


def make_input_region(region: Region, region_type: str | None = None) -> dict[str, Any]:
    return {
        "region_id": f"region_{region.id}",
        "region_type": region_type or region.label,
        "bbox": region.bbox,
        "detection_confidence": 1.0,
    }


def make_relationship(key: str, relationship_type: str) -> dict[str, Any]:
    return {
        "relationship_id": f"rel_{key}",
        "type": relationship_type,
        "confidence": 1.0,
        "method": "manual",
    }


def validation_for(key: str, field_type: str) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    if field_type in {"date", "time"}:
        rules.append(
            {
                "rule_id": f"val_{key}_format",
                "type": "date_format" if field_type == "date" else "custom",
                "parameters": {
                    "accepted_formats": (
                        ["YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY"]
                        if field_type == "date"
                        else ["HH:mm", "hh:mm a"]
                    )
                },
                "severity": "warning",
            }
        )
    elif field_type == "email":
        rules.append(
            {
                "rule_id": f"val_{key}_email",
                "type": "email",
                "parameters": {},
                "severity": "warning",
            }
        )
    elif field_type == "phone_number":
        rules.append(
            {
                "rule_id": f"val_{key}_phone",
                "type": "phone_number",
                "parameters": {"country": "MM", "allow_myanmar_digits": True},
                "severity": "warning",
            }
        )
    elif field_type == "nrc_number":
        rules.append(
            {
                "rule_id": f"val_{key}_nrc",
                "type": "nrc_number",
                "parameters": {"allow_myanmar_digits": True},
                "severity": "warning",
            }
        )
    elif field_type in {"integer", "currency"}:
        rules.append(
            {
                "rule_id": f"val_{key}_range",
                "type": "numeric_range",
                "parameters": {"minimum": 0},
                "severity": "warning",
            }
        )
    return {"on_failure": "require_review", "rules": rules}


def ocr_for(field_type: str) -> tuple[str, dict[str, Any]]:
    if field_type == "checkbox":
        return "checkbox_mark", {
            "enabled": True,
            "engine": "opencv_mark_detector",
            "mode": "checkbox",
            "confidence_threshold": 0.8,
        }
    if field_type == "radio_group":
        return "checkbox_mark", {
            "enabled": True,
            "engine": "opencv_mark_detector",
            "mode": "radio",
            "confidence_threshold": 0.8,
        }
    if field_type == "signature":
        return "signature", {
            "enabled": True,
            "engine": "opencv_signature_presence",
            "mode": "signature_presence",
            "confidence_threshold": 0.8,
        }
    mode = "digits" if field_type in {"integer", "decimal", "currency", "percentage"} else "handwritten_text"
    return "handwritten", {
        "enabled": True,
        "engine": "pending_handwriting_model",
        "mode": mode,
        "languages": ["my", "en"],
        "confidence_threshold": 0.8,
        "preprocessing": ["deskew", "denoise", "contrast"],
    }


def field_record(
    page_number: int,
    label_region: Region,
    input_region: Region,
    relationship_type: str,
    regions: dict[str, Region],
    relations: list[Relation],
) -> dict[str, Any]:
    key = FIELD_KEYS.get((page_number, label_region.text))
    if not key:
        raise ValueError(
            f"No business key mapping for page {page_number} label {label_region.text!r}."
        )
    field_type = TYPE_BY_KEY.get(key, "text")
    input_style, ocr = ocr_for(field_type)
    return {
        "field_id": f"fld_{key}",
        "key": key,
        "section_id": f"sec_{FIELD_SECTIONS[key]}",
        "label": make_label(label_region, regions, relations),
        "input_region": make_input_region(input_region),
        "relationship": make_relationship(key, relationship_type),
        "field_type": field_type,
        "input_style": input_style,
        "required": False,
        "repeatable": False,
        "ocr": ocr,
        "validation": validation_for(key, field_type),
        "generation_confidence": 1.0,
        "confidence_breakdown": {
            "label": 1.0,
            "region": 1.0,
            "relationship": 1.0,
            "field_type": 1.0,
            "key_generation": 1.0,
            "ocr_selection": 0.5,
        },
        "review": {"status": "accepted"},
    }


def contains(outer: Region, inner: Region, margin: float = 0.005) -> bool:
    x1, y1, x2, y2 = outer.bbox
    cx, cy = inner.center
    return x1 - margin <= cx <= x2 + margin and y1 - margin <= cy <= y2 + margin


def radio_field(
    page_number: int,
    question: Region,
    group: Region,
    regions: dict[str, Region],
    relations: list[Relation],
) -> dict[str, Any]:
    record = field_record(
        page_number, question, group, "GROUP_BELOW", regions, relations
    )
    option_relations = [
        relation
        for relation in relations
        if relation.label == "RADIO_BEFORE"
        and regions[relation.source_id].label == "RADIO_BUTTON"
        and contains(group, regions[relation.source_id], margin=0.015)
    ]
    if len(option_relations) != 2:
        raise ValueError(
            f"Radio group {question.text!r} must contain two RADIO_BEFORE options; "
            f"found {len(option_relations)}."
        )
    options = []
    for option_index, relation in enumerate(
        sorted(option_relations, key=lambda item: regions[item.source_id].center[0]),
        start=1,
    ):
        button = regions[relation.source_id]
        option_label = regions[relation.target_id]
        option_value = option_label.text.strip().lower().rstrip("?")
        options.append(
            {
                "option_id": f"opt_{record['key']}_{option_index}",
                "value": option_value,
                "label": make_label(option_label, regions, relations),
                "input_region": make_input_region(button),
                "relationship": make_relationship(
                    f"{record['key']}_{option_index}", "RADIO_BEFORE"
                ),
            }
        )
    record["options"] = options
    return record


def build_sections(
    page_number: int,
    regions: dict[str, Region],
    relations: list[Relation],
) -> list[dict[str, Any]]:
    sections = []
    for region in regions.values():
        section_key = SECTION_KEYS.get((page_number, region.text))
        if not section_key:
            continue
        translation_boxes = [
            regions[item_id].bbox
            for item_id in related_translation_ids(region.id, relations)
        ]
        sections.append(
            {
                "section_id": f"sec_{section_key}",
                "title": region.text,
                "bbox": union_bbox([region.bbox, *translation_boxes]),
                "confidence": 1.0,
            }
        )
    sections.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return sections


def build_anchors(
    page_number: int,
    regions: dict[str, Region],
) -> list[dict[str, Any]]:
    candidates = [
        region
        for region in regions.values()
        if region.text
        and (
            region.label == "FORM_TITLE"
            or (region.label == "SECTION_HEADER" and language_of(region.text) == "en")
        )
    ]
    candidates.sort(key=lambda region: (region.bbox[1], region.bbox[0]))
    return [
        {
            "anchor_id": f"anchor_p{page_number}_{index:02d}",
            "text": region.text,
            "language": language_of(region.text),
            "bbox": region.bbox,
            "ocr_confidence": 1.0,
            "weight": 1.0 if region.label == "FORM_TITLE" else 0.8,
        }
        for index, region in enumerate(candidates, start=1)
    ]


def build_fields(
    page_number: int,
    regions: dict[str, Region],
    relations: list[Relation],
) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    consumed_relation_indexes: set[int] = set()

    for index, relation in enumerate(relations):
        source = regions[relation.source_id]
        target = regions[relation.target_id]
        if (
            relation.label in {"BELOW", "RIGHT_OF", "SIGNATURE_BELOW"}
            and source.label in TEXT_LABELS
            and target.label in INPUT_REGION_LABELS
        ):
            fields.append(
                field_record(
                    page_number,
                    source,
                    target,
                    relation.label,
                    regions,
                    relations,
                )
            )
            consumed_relation_indexes.add(index)
        elif (
            relation.label == "CHECKBOX_BEFORE"
            and source.label == "CHECKBOX"
            and target.label == "CHECKBOX_LABEL"
        ):
            fields.append(
                field_record(
                    page_number,
                    target,
                    source,
                    relation.label,
                    regions,
                    relations,
                )
            )
            consumed_relation_indexes.add(index)
        elif (
            relation.label == "GROUP_BELOW"
            and source.label == "RADIO_LABEL"
            and target.label == "RADIO_GROUP"
        ):
            fields.append(
                radio_field(
                    page_number, source, target, regions, relations
                )
            )
            consumed_relation_indexes.add(index)

    keys = [item["key"] for item in fields]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate generated field keys: {duplicates}")

    expected_keys = {key for (page, _), key in FIELD_KEYS.items() if page == page_number}
    missing = sorted(expected_keys - set(keys))
    unexpected = sorted(set(keys) - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"Page {page_number} field mismatch. Missing={missing}, unexpected={unexpected}"
        )

    fields.sort(
        key=lambda item: (
            item["label"]["bbox"][1],
            item["label"]["bbox"][0],
        )
    )
    return fields


def build_template(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    pages = []
    total_fields = 0
    for page_number, task in enumerate(tasks, start=1):
        regions, relations = parse_task(task)
        fields = build_fields(page_number, regions, relations)
        total_fields += len(fields)
        first_region = next(iter(regions.values()))
        pages.append(
            {
                "page_id": f"page_{page_number}",
                "page_number": page_number,
                "source_file": task.get("data", {}).get(
                    "source_filename", f"page_{page_number}.png"
                ),
                "width_px": first_region.width_px,
                "height_px": first_region.height_px,
                "rotation_degrees": 0,
                "anchors": build_anchors(page_number, regions),
                "sections": build_sections(page_number, regions, relations),
                "fields": fields,
                "unassigned_regions": [],
            }
        )

    return {
        "schema_version": "1.0.0",
        "template_id": "tpl_vehicle_damage_claim_v1",
        "template_name": "Vehicle Damage Claim Form",
        "template_code": "vehicle_damage_claim",
        "version": "1.0",
        "document_class": "vehicle_damage_claim",
        "status": "review_required",
        "description": "Two-page bilingual Future Motor Insurance vehicle damage claim form.",
        "department": "Motor Claims",
        "languages": ["my", "en"],
        "coordinate_system": {
            "type": "normalized_0_1",
            "origin": "top_left",
            "bbox_order": "x_min_y_min_x_max_y_max",
        },
        "source": {
            "blank_document_id": "vehicle_damage_claim_blank_v1",
            "original_filename": "Vehicle Damage Claim Form - Page(1).png",
            "mime_type": "image/png",
        },
        "pages": pages,
        "ocr_config": {
            "default_engine": "tesseract",
            "languages": ["my", "en"],
            "confidence_threshold": 0.5,
            "digit_normalization": "preserve",
            "unicode_normalization": "NFC",
            "preprocessing": [
                "deskew",
                "denoise",
                "contrast",
                "orientation_correction",
            ],
            "engine_options": {"tesseract_languages": "eng+mya", "psm": 3},
        },
        "recognition": {
            "page_count": 2,
            "auto_match_threshold": 0.9,
            "manual_review_threshold": 0.75,
        },
        "review": {
            "status": "in_progress",
            "required": True,
            "total_fields": total_fields,
            "reviewed_fields": total_fields,
            "notes": "Geometry and relationships were manually reviewed; generated keys, field types, OCR routing, and validation rules require template review and testing.",
        },
        "metadata": {
            "annotation_source": "Label Studio",
            "annotation_file": "data/annotations/vehicle_damage_claim_label_studio.json",
            "converter": "scripts/convert_vehicle_claim_annotations.py",
        },
    }


def main() -> int:
    args = parse_args()
    tasks = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(tasks, list) or len(tasks) != 2:
        raise ValueError("Expected a two-task Label Studio JSON export.")
    template = build_template(tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Template: {args.output.resolve()}")
    print(f"Pages: {len(template['pages'])}")
    print(f"Fields: {template['review']['total_fields']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
