#!/usr/bin/env python3
"""Convert reviewed Label Studio exports into schema-valid ground-truth templates.

Geometry, text, translations, and relationships come from Label Studio. Stable
business keys and field types come from an explicit, reviewable profile file.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
TEXT_LABELS = {"FIELD_LABEL", "CHECKBOX_LABEL", "RADIO_LABEL", "SIGNATURE_LABEL"}
TEXT_INPUTS = {"TEXT_INPUT_BOX", "MULTILINE_BOX", "INPUT_LINE"}
MYANMAR_RE = re.compile(r"[\u1000-\u109f\uaa60-\uaa7f]")
LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class Region:
    region_id: str
    label: str
    bbox_percent: list[float]
    width_px: int
    height_px: int
    text_values: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(item.strip() for item in self.text_values if item.strip()).strip()

    @property
    def bbox(self) -> list[float]:
        x, y, width, height = self.bbox_percent
        return [round(x / 100, 6), round(y / 100, 6), round((x + width) / 100, 6), round((y + height) / 100, 6)]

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
    parser.add_argument("--profile", choices=["fire", "health", "health_new", "death", "all"], default="all")
    parser.add_argument("--profiles", type=Path, default=ROOT / "configs" / "ground_truth_profiles.json")
    parser.add_argument("--schema", type=Path, default=ROOT / "schemas" / "template.schema.json")
    return parser.parse_args()


def normalized_text(text: str) -> str:
    return " ".join(text.split())


def safe_key(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    value = re.sub(r"_+", "_", value)
    return value or "item"


def language_of(text: str) -> str:
    if LATIN_RE.search(text):
        return "en"
    if MYANMAR_RE.search(text):
        return "my"
    return "en"


def union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        round(min(box[0] for box in boxes), 6),
        round(min(box[1] for box in boxes), 6),
        round(max(box[2] for box in boxes), 6),
        round(max(box[3] for box in boxes), 6),
    ]


def contains(outer: Region, inner: Region, margin: float = 0.015) -> bool:
    x1, y1, x2, y2 = outer.bbox
    cx, cy = inner.center
    return x1 - margin <= cx <= x2 + margin and y1 - margin <= cy <= y2 + margin


def parse_task(task: dict[str, Any]) -> tuple[dict[str, Region], list[Relation]]:
    annotations = [item for item in task.get("annotations", []) if not item.get("was_cancelled")]
    if not annotations:
        raise ValueError("A task has no submitted annotation.")
    annotation = annotations[-1]
    regions: dict[str, Region] = {}
    pending_text: dict[str, list[str]] = {}
    relations: list[Relation] = []
    for result in annotation.get("result", []):
        result_type = result.get("type")
        result_id = result.get("id", "")
        value = result.get("value", {})
        if result_type == "rectanglelabels":
            labels = value.get("rectanglelabels", [])
            if len(labels) != 1:
                raise ValueError(f"Region {result_id} must have exactly one class.")
            regions[result_id] = Region(
                region_id=result_id,
                label=labels[0],
                bbox_percent=[float(value[key]) for key in ("x", "y", "width", "height")],
                width_px=int(result.get("original_width") or 0),
                height_px=int(result.get("original_height") or 0),
            )
        elif result_type == "textarea":
            pending_text.setdefault(result_id, []).extend(str(item) for item in value.get("text", []))
        elif result_type == "relation":
            labels = result.get("labels") or value.get("labels") or []
            if len(labels) != 1:
                raise ValueError(f"Relationship {result.get('from_id')}->{result.get('to_id')} must have one class.")
            relations.append(Relation(result.get("from_id", ""), result.get("to_id", ""), labels[0]))
    for region_id, values in pending_text.items():
        if region_id in regions:
            regions[region_id].text_values.extend(values)
    for relation in relations:
        if relation.source_id not in regions or relation.target_id not in regions:
            raise ValueError(f"Orphan relationship: {relation}")
    return regions, relations


def translation_regions(region: Region, regions: dict[str, Region], relations: list[Relation]) -> list[Region]:
    return [
        regions[item.target_id]
        for item in relations
        if item.label == "HAS_TRANSLATION" and item.source_id == region.region_id
    ]


def make_label(
    region: Region,
    regions: dict[str, Region],
    relations: list[Relation],
    semantic_class: str | None = None,
) -> dict[str, Any]:
    if not region.text:
        raise ValueError(f"Text region {region.region_id} ({region.label}) has no transcription.")
    translations = translation_regions(region, regions, relations)
    all_regions = [region, *translations]
    language_values: dict[str, str] = {}
    for item in all_regions:
        if item.text:
            language_values[language_of(item.text)] = normalized_text(item.text)
    return {
        "label_id": f"label_{region.region_id}",
        "primary_text": normalized_text(region.text),
        "primary_language": language_of(region.text),
        "translations": language_values,
        "semantic_class": semantic_class or region.label,
        "bbox": union_bbox([item.bbox for item in all_regions]),
        "ocr_confidence": 1.0,
    }


def make_input_region(region: Region) -> dict[str, Any]:
    return {
        "region_id": f"region_{region.region_id}",
        "region_type": region.label,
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


def ocr_for(field_type: str) -> tuple[str, dict[str, Any]]:
    if field_type == "checkbox":
        return "checkbox_mark", {"enabled": True, "engine": "opencv_mark_detector", "mode": "checkbox", "confidence_threshold": 0.8}
    if field_type == "radio_group":
        return "checkbox_mark", {"enabled": True, "engine": "opencv_mark_detector", "mode": "radio", "confidence_threshold": 0.8}
    if field_type == "signature":
        return "signature", {"enabled": True, "engine": "opencv_signature_presence", "mode": "signature_presence", "confidence_threshold": 0.8}
    if field_type == "table":
        return "mixed", {"enabled": True, "engine": "pending_table_ocr", "mode": "table", "languages": ["my", "en"], "confidence_threshold": 0.8}
    mode = "digits" if field_type in {"integer", "decimal", "currency", "percentage"} else "handwritten_text"
    input_style = "numeric_handwriting" if mode == "digits" else "handwritten"
    return input_style, {
        "enabled": True,
        "engine": "pending_handwriting_model",
        "mode": mode,
        "languages": ["my", "en"],
        "confidence_threshold": 0.8,
        "preprocessing": ["deskew", "denoise", "contrast"],
    }


def validation_for(key: str, field_type: str) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    if field_type == "date":
        rules.append({"rule_id": f"val_{key}_date", "type": "date_format", "parameters": {"accepted_formats": ["YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY"]}, "severity": "warning"})
    elif field_type == "email":
        rules.append({"rule_id": f"val_{key}_email", "type": "email", "parameters": {}, "severity": "warning"})
    elif field_type == "phone_number":
        rules.append({"rule_id": f"val_{key}_phone", "type": "phone_number", "parameters": {"country": "MM", "allow_myanmar_digits": True}, "severity": "warning"})
    elif field_type == "nrc_number":
        rules.append({"rule_id": f"val_{key}_nrc", "type": "nrc_number", "parameters": {"allow_myanmar_digits": True}, "severity": "warning"})
    return {"on_failure": "require_review", "rules": rules}


def mapping_table(profile: dict[str, Any]) -> dict[tuple[int, str], tuple[str, str]]:
    mappings: dict[tuple[int, str], tuple[str, str]] = {}
    for raw, values in profile["fields"].items():
        page_text, label_text = raw.split("|", 1)
        mappings[(int(page_text), normalized_text(label_text))] = (values[0], values[1])
    return mappings


def build_sections(page_number: int, regions: dict[str, Region], relations: list[Relation]) -> list[dict[str, Any]]:
    translation_targets = {
        item.target_id for item in relations if item.label == "HAS_TRANSLATION"
    }
    candidates = [
        item for item in regions.values()
        if item.label == "SECTION_HEADER" and item.text and item.region_id not in translation_targets and LATIN_RE.search(item.text)
    ]
    candidates.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    used_ids: Counter[str] = Counter()
    sections: list[dict[str, Any]] = []
    for item in candidates:
        base = safe_key(re.sub(r"^\s*\d+[.)]?\s*", "", normalized_text(item.text)))[:80]
        used_ids[base] += 1
        suffix = f"_{used_ids[base]}" if used_ids[base] > 1 else ""
        translated = translation_regions(item, regions, relations)
        sections.append({
            "section_id": f"sec_p{page_number}_{base}{suffix}",
            "title": normalized_text(item.text),
            "bbox": union_bbox([item.bbox, *[value.bbox for value in translated]]),
            "confidence": 1.0,
        })
    return sections


def section_for(label: Region, sections: list[dict[str, Any]]) -> str | None:
    candidates = [item for item in sections if item["bbox"][1] <= label.center[1] + 0.002]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item["bbox"][1])["section_id"]


def make_field(
    page_number: int,
    label_region: Region,
    input_region: Region,
    relationship_type: str,
    field_mapping: tuple[str, str],
    regions: dict[str, Region],
    relations: list[Relation],
    sections: list[dict[str, Any]],
    semantic_class: str | None = None,
) -> dict[str, Any]:
    key, field_type = field_mapping
    input_style, ocr = ocr_for(field_type)
    record: dict[str, Any] = {
        "field_id": f"fld_{key}",
        "key": key,
        "label": make_label(label_region, regions, relations, semantic_class),
        "input_region": make_input_region(input_region),
        "relationship": make_relationship(key, relationship_type),
        "field_type": field_type,
        "input_style": input_style,
        "required": False,
        "repeatable": field_type == "table",
        "ocr": ocr,
        "validation": validation_for(key, field_type),
        "generation_confidence": 1.0,
        "confidence_breakdown": {"label": 1.0, "region": 1.0, "relationship": 1.0, "field_type": 1.0, "key_generation": 1.0, "ocr_selection": 0.5},
        "review": {"status": "accepted"},
    }
    section_id = section_for(label_region, sections)
    if section_id:
        record["section_id"] = section_id
    return record


def radio_options(
    key: str,
    group: Region,
    regions: dict[str, Region],
    relations: list[Relation],
) -> list[dict[str, Any]]:
    option_relations = [
        item for item in relations
        if item.label in {"RADIO_BEFORE", "RADIO_AFTER"}
        and regions[item.source_id].label == "RADIO_BUTTON"
        and regions[item.target_id].label == "RADIO_LABEL"
        and contains(group, regions[item.source_id])
    ]
    if not option_relations:
        raise ValueError(f"Radio group {group.region_id} contains no linked options.")
    option_relations.sort(key=lambda item: (regions[item.source_id].center[1], regions[item.source_id].center[0]))
    options = []
    for index, item in enumerate(option_relations, start=1):
        button = regions[item.source_id]
        label = regions[item.target_id]
        options.append({
            "option_id": f"opt_{key}_{index}",
            "value": safe_key(normalized_text(label.text)),
            "label": make_label(label, regions, relations),
            "input_region": make_input_region(button),
            "relationship": make_relationship(f"{key}_{index}", item.label),
        })
    return options


def build_fields(
    page_number: int,
    regions: dict[str, Region],
    relations: list[Relation],
    sections: list[dict[str, Any]],
    mappings: dict[tuple[int, str], tuple[str, str]],
) -> tuple[list[dict[str, Any]], set[tuple[int, str]]]:
    fields: list[dict[str, Any]] = []
    used_mappings: set[tuple[int, str]] = set()
    for relation in relations:
        source = regions[relation.source_id]
        target = regions[relation.target_id]
        label_region: Region | None = None
        input_region: Region | None = None
        semantic_override: str | None = None
        if relation.label in {"BELOW", "ABOVE", "RIGHT_OF"} and source.label in TEXT_LABELS and target.label in TEXT_INPUTS:
            label_region, input_region = source, target
        elif relation.label == "ABOVE" and source.label == "SIGNATURE_LABEL" and target.label == "SIGNATURE_AREA":
            label_region, input_region = source, target
        elif relation.label == "SIGNATURE_BELOW" and source.label == "SIGNATURE_LABEL" and target.label == "SIGNATURE_AREA":
            label_region, input_region = source, target
        elif relation.label in {"CHECKBOX_BEFORE", "CHECKBOX_AFTER"} and source.label == "CHECKBOX" and target.label == "CHECKBOX_LABEL":
            label_region, input_region = target, source
        elif relation.label == "GROUP_BELOW" and source.label == "RADIO_LABEL" and target.label == "RADIO_GROUP":
            label_region, input_region = source, target
        elif relation.label == "TABLE_BELOW" and source.label == "SECTION_HEADER" and target.label == "TABLE":
            label_region, input_region, semantic_override = source, target, "TABLE_HEADER"
        if label_region is None or input_region is None:
            continue
        token = (page_number, normalized_text(label_region.text))
        if token not in mappings:
            raise ValueError(f"Missing business mapping for page {page_number} label {label_region.text!r}.")
        record = make_field(page_number, label_region, input_region, relation.label, mappings[token], regions, relations, sections, semantic_override)
        if relation.label == "GROUP_BELOW":
            record["options"] = radio_options(record["key"], input_region, regions, relations)
        fields.append(record)
        used_mappings.add(token)
    keys = [item["key"] for item in fields]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate output field keys on page {page_number}: {duplicates}")
    fields.sort(key=lambda item: (item["label"]["bbox"][1], item["label"]["bbox"][0]))
    return fields, used_mappings


def build_anchors(page_number: int, regions: dict[str, Region]) -> list[dict[str, Any]]:
    candidates = [
        item for item in regions.values()
        if item.text and LATIN_RE.search(item.text) and item.label in {"FORM_TITLE", "SECTION_HEADER"}
    ]
    candidates.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    return [
        {
            "anchor_id": f"anchor_p{page_number}_{index:02d}",
            "text": normalized_text(item.text),
            "language": "en",
            "bbox": item.bbox,
            "ocr_confidence": 1.0,
            "weight": 1.0 if item.label == "FORM_TITLE" else 0.8,
        }
        for index, item in enumerate(candidates, start=1)
    ]


def build_template(profile_name: str, profile: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    input_path = root / profile["input"]
    tasks = json.loads(input_path.read_text(encoding="utf-8-sig"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{input_path} is not a Label Studio task list.")
    if len(tasks) != len(profile["source_files"]):
        raise ValueError(f"Profile {profile_name} expects {len(profile['source_files'])} tasks, found {len(tasks)}.")
    mappings = mapping_table(profile)
    all_used: set[tuple[int, str]] = set()
    pages: list[dict[str, Any]] = []
    total_fields = 0
    for page_number, task in enumerate(tasks, start=1):
        regions, relations = parse_task(task)
        if not regions:
            raise ValueError(f"Page {page_number} has no regions.")
        dimensions = {(item.width_px, item.height_px) for item in regions.values()}
        if len(dimensions) != 1:
            raise ValueError(f"Page {page_number} has inconsistent original dimensions: {dimensions}")
        width_px, height_px = next(iter(dimensions))
        sections = build_sections(page_number, regions, relations)
        fields, used = build_fields(page_number, regions, relations, sections, mappings)
        all_used.update(used)
        total_fields += len(fields)
        pages.append({
            "page_id": f"page_{page_number}",
            "page_number": page_number,
            "source_file": profile["source_files"][page_number - 1],
            "width_px": width_px,
            "height_px": height_px,
            "rotation_degrees": 0,
            "anchors": build_anchors(page_number, regions),
            "sections": sections,
            "fields": fields,
            "unassigned_regions": [],
        })
    unused = sorted(set(mappings) - all_used)
    if unused:
        raise ValueError(f"Unused configured field mappings for {profile_name}: {unused}")
    return {
        "schema_version": "1.0.0",
        "template_id": profile["template_id"],
        "template_name": profile["template_name"],
        "template_code": profile["template_code"],
        "version": "1.0",
        "document_class": profile["document_class"],
        "status": "testing",
        "description": profile["description"],
        "department": profile["department"],
        "languages": ["my", "en"],
        "coordinate_system": {"type": "normalized_0_1", "origin": "top_left", "bbox_order": "x_min_y_min_x_max_y_max"},
        "source": {
            "blank_document_id": f"{profile['template_code']}_blank_v1",
            "original_filename": Path(profile["source_pdf"]).name,
            "mime_type": "application/pdf",
        },
        "pages": pages,
        "ocr_config": {
            "default_engine": "tesseract",
            "languages": ["my", "en"],
            "confidence_threshold": 0.5,
            "digit_normalization": "preserve",
            "unicode_normalization": "NFC",
            "preprocessing": ["deskew", "denoise", "contrast", "orientation_correction"],
            "engine_options": {"tesseract_languages": "eng+mya", "psm": 3},
        },
        "recognition": {"page_count": len(pages), "auto_match_threshold": 0.9, "manual_review_threshold": 0.75},
        "review": {
            "status": "approved",
            "required": True,
            "total_fields": total_fields,
            "reviewed_fields": total_fields,
            "notes": "Geometry, transcriptions, and relationships came from the corrected Label Studio export. Business keys and field types are defined in configs/ground_truth_profiles.json.",
        },
        "metadata": {
            "ground_truth": True,
            "annotation_source": "Label Studio",
            "annotation_file": profile["input"],
            "business_mapping": "configs/ground_truth_profiles.json",
            "converter": "scripts/convert_label_studio_ground_truth.py",
        },
    }


def validate_template(template: dict[str, Any], schema: dict[str, Any]) -> None:
    errors = sorted(Draft202012Validator(schema).iter_errors(template), key=lambda item: list(item.path))
    if errors:
        messages = [f"{'/'.join(map(str, item.path))}: {item.message}" for item in errors]
        raise ValueError("Ground-truth template failed schema validation:\n" + "\n".join(messages[:30]))


def write_review(template: dict[str, Any], output_path: Path) -> Path:
    review_path = output_path.with_suffix(".review.md")
    lines = [
        f"# {template['template_name']} ground-truth review",
        "",
        "Review these business keys and field types before treating the file as frozen ground truth.",
        "",
        "| Page | Label | Key | Field type | Region type | Relationship |",
        "|---:|---|---|---|---|---|",
    ]
    for page in template["pages"]:
        for item in page["fields"]:
            label = item["label"]["primary_text"].replace("|", "\\|")
            lines.append(
                f"| {page['page_number']} | {label} | `{item['key']}` | `{item['field_type']}` | "
                f"`{item['input_region']['region_type']}` | `{item['relationship']['type']}` |"
            )
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return review_path


def main() -> int:
    args = parse_args()
    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    selected = list(profiles) if args.profile == "all" else [args.profile]
    for name in selected:
        profile = profiles[name]
        template = build_template(name, profile)
        validate_template(template, schema)
        output_path = ROOT / profile["output"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        review_path = write_review(template, output_path)
        print(f"{name}: {template['review']['total_fields']} fields, schema valid")
        print(f"  template: {output_path}")
        print(f"  review:   {review_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
