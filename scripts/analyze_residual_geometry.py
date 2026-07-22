#!/usr/bin/env python3
"""Trace development geometry false negatives through every diagnostic stage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2

from evaluation_core import validate_template, verify_checksum


ROOT = Path(__file__).resolve().parents[1]
IOU_THRESHOLD = 0.5
NEAR_CENTER_THRESHOLD = 0.08
EVIDENCE_IOU_THRESHOLD = 0.12
CONTAINMENT_THRESHOLD = 0.55
STRUCTURAL_TYPES = {"SECTION_CONTAINER", "POSSIBLE_TABLE"}
REQUIRED_DIAGNOSTICS = (
    "raw_contours.json", "raw_lines.json", "raw_checkbox_candidates.json",
    "merged_candidates.json", "filtered_candidates.json", "filtered_checkbox_candidates.json",
    "rejected_candidates.json", "rejected_checkbox_candidates.json",
)

FAILURE_CATEGORIES = {
    "NOT_DETECTED", "DETECTED_BUT_REJECTED", "WRONG_REGION_TYPE",
    "BOUNDING_BOX_IOU_TOO_LOW", "SUPPRESSED_AS_DUPLICATE",
    "SUPPRESSED_AS_SECTION_CONTAINER", "SUPPRESSED_AS_POSSIBLE_TABLE",
    "MERGED_WITH_NEIGHBOR", "SPLIT_INCORRECTLY", "OCR_CONTEXT_FAILURE",
    "RELATIONSHIP_ONLY_ERROR", "UNKNOWN",
}

FIX_DESCRIPTIONS = {
    "LIFE_CHECKBOX_RECOVERY": "Isolate Life checkbox contour loss without changing the frozen checkbox_v1 thresholds until its candidates are understood.",
    "FIRE_INPUT_LINE_RECOVERY": "Implement a focused Fire input-line candidate recovery from the diagnosed rejection or emission stage.",
    "LIFE_INPUT_LINE_RECOVERY": "Implement a focused Life input-line recovery using the diagnosed stage and rejection evidence.",
    "FIRE_MULTILINE_RECOVERY": "Recover multiline regions from existing structural contours without weakening structural-container suppression.",
    "TABLE_STRUCTURE_IMPLEMENTATION": "Design table-region emission from POSSIBLE_TABLE diagnostics as a separate implementation task.",
    "SIGNATURE_REGION_IMPLEMENTATION": "Design signature-area emission as a separate implementation task.",
    "SEMANTIC_ONLY_ERROR": "Correct semantic classification only; geometry is already matched.",
    "RELATIONSHIP_ONLY_ERROR": "Correct relationship classification only; geometry is already matched.",
    "KEY_ONLY_ERROR": "Correct generated keys only; geometry is already matched.",
}


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    stage: str
    bbox: tuple[float, float, float, float]
    region_type: str
    rejection_reasons: tuple[str, ...] = ()
    inside_possible_table: bool = False
    inside_section_container: bool = False
    nearby_ocr_text: str = ""
    nearby_ocr_distance: float | None = None
    column_id: str = ""
    accepted: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", default="development")
    parser.add_argument("--form-id", action="append", dest="form_ids")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def area(bbox: Sequence[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def intersection(first: Sequence[float], second: Sequence[float]) -> float:
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(0.0, min(first[3], second[3]) - max(first[1], second[1]))


def bbox_iou(first: Sequence[float], second: Sequence[float]) -> float:
    overlap = intersection(first, second)
    union = area(first) + area(second) - overlap
    return overlap / union if union else 0.0


def containment(first: Sequence[float], second: Sequence[float]) -> float:
    """Fraction of first bbox contained by second bbox."""
    return intersection(first, second) / area(first) if area(first) else 0.0


def center_distance(first: Sequence[float], second: Sequence[float]) -> float:
    first_center = ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2)
    second_center = ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2)
    return math.dist(first_center, second_center) / math.sqrt(2)


def stable_id(form_id: str, page_number: int, field_id: str) -> str:
    digest = hashlib.sha1(f"{form_id}|{page_number}|{field_id}".encode()).hexdigest()[:10]
    return f"miss_{digest}"


def analysis_sort_key(item: dict[str, Any]) -> tuple[str, int, str]:
    return item["form_id"], int(item["page_number"]), item["ground_truth_field_id"]


def normalized_candidate(item: dict[str, Any], stage: str, width: int, height: int) -> Candidate:
    pixel = item.get("pixel_bbox")
    if pixel:
        x1, y1, x2, y2 = pixel
        # Hough lines have zero height or width. One pixel preserves proximity
        # and overlap evidence without pretending they are filled regions.
        if x2 == x1:
            x2 += max(1, int(item.get("thickness", 1)))
        if y2 == y1:
            y2 += max(1, int(item.get("thickness", 1)))
        bbox = (x1 / width, y1 / height, x2 / width, y2 / height)
    else:
        bbox = tuple(float(value) for value in item["normalized_bbox"])
    return Candidate(
        candidate_id=str(item.get("candidate_id", "")),
        stage=stage,
        bbox=bbox,
        region_type=str(item.get("predicted_region_type") or ("CHECKBOX" if "checkbox" in item.get("source_detector", "") else "UNKNOWN")),
        rejection_reasons=tuple(sorted(item.get("rejection_reasons", []))),
        inside_possible_table=bool(item.get("inside_possible_table", False)),
        inside_section_container=bool(item.get("inside_section_container", False)),
        nearby_ocr_text=str(item.get("nearby_ocr_text", "")),
        nearby_ocr_distance=float(item["nearby_ocr_distance"]) if item.get("nearby_ocr_distance") is not None else None,
        column_id=str(item.get("column_id", "")),
        accepted=bool(item.get("accepted", False)),
    )


def emitted_candidates(template: dict[str, Any], page_number: int) -> list[Candidate]:
    page = next((item for item in template["pages"] if int(item["page_number"]) == page_number), None)
    if page is None:
        return []
    result = []
    for field in page.get("fields", []):
        region = field.get("input_region", {})
        result.append(Candidate(
            candidate_id=region.get("region_id", field.get("field_id", "")),
            stage="emitted",
            bbox=tuple(region.get("bbox", (0, 0, 0, 0))),
            region_type=region.get("region_type", "UNKNOWN"),
            accepted=True,
        ))
    return result


def best_iou(truth_bbox: Sequence[float], candidates: Sequence[Candidate]) -> Candidate | None:
    return max(candidates, key=lambda item: (bbox_iou(truth_bbox, item.bbox), -center_distance(truth_bbox, item.bbox), item.candidate_id), default=None)


def nearest_center(truth_bbox: Sequence[float], candidates: Sequence[Candidate]) -> Candidate | None:
    return min(candidates, key=lambda item: (center_distance(truth_bbox, item.bbox), -bbox_iou(truth_bbox, item.bbox), item.candidate_id), default=None)


def best_containment(truth_bbox: Sequence[float], candidates: Sequence[Candidate]) -> Candidate | None:
    return max(candidates, key=lambda item: (max(containment(truth_bbox, item.bbox), containment(item.bbox, truth_bbox)), bbox_iou(truth_bbox, item.bbox), item.candidate_id), default=None)


def compatible_region_type(truth_type: str, candidate_type: str) -> bool:
    compatible = {
        "CHECKBOX": {"CHECKBOX"},
        "INPUT_LINE": {"INPUT_LINE", "TEXT_INPUT_BOX"},
        "MULTILINE_BOX": {"MULTILINE_BOX", "TEXT_INPUT_BOX", "SECTION_CONTAINER"},
        "TABLE": {"TABLE", "POSSIBLE_TABLE"},
        "SIGNATURE_AREA": {"SIGNATURE_AREA", "SIGNATURE_REGION"},
        "SIGNATURE_REGION": {"SIGNATURE_AREA", "SIGNATURE_REGION"},
    }
    return candidate_type in compatible.get(truth_type, {truth_type})


def has_evidence(truth_type: str, truth_bbox: Sequence[float], candidate: Candidate | None) -> bool:
    if candidate is None:
        return False
    compatible = compatible_region_type(truth_type, candidate.region_type)
    return (
        bbox_iou(truth_bbox, candidate.bbox) >= EVIDENCE_IOU_THRESHOLD
        or containment(truth_bbox, candidate.bbox) >= CONTAINMENT_THRESHOLD
        or (compatible and containment(candidate.bbox, truth_bbox) >= CONTAINMENT_THRESHOLD)
        or (compatible and center_distance(truth_bbox, candidate.bbox) <= NEAR_CENTER_THRESHOLD)
    )


def evidence_candidate(truth_type: str, truth_bbox: Sequence[float], candidates: Sequence[Candidate]) -> Candidate | None:
    eligible = [item for item in candidates if has_evidence(truth_type, truth_bbox, item)]
    return max(
        eligible,
        key=lambda item: (
            compatible_region_type(truth_type, item.region_type),
            bbox_iou(truth_bbox, item.bbox),
            containment(truth_bbox, item.bbox),
            containment(item.bbox, truth_bbox),
            -center_distance(truth_bbox, item.bbox),
            item.candidate_id,
        ),
        default=None,
    )


def classify_failure(
    truth_type: str,
    truth_bbox: Sequence[float],
    raw: Sequence[Candidate],
    merged: Sequence[Candidate],
    filtered: Sequence[Candidate],
    rejected: Sequence[Candidate],
    structural: Sequence[Candidate],
    emitted: Sequence[Candidate],
) -> tuple[str, str, Candidate | None, str]:
    emitted_best = best_iou(truth_bbox, emitted)
    if emitted_best and bbox_iou(truth_bbox, emitted_best.bbox) >= IOU_THRESHOLD:
        if emitted_best.region_type != truth_type:
            return "final_template_field_emission", "WRONG_REGION_TYPE", emitted_best, "Geometry was emitted at evaluation IoU but under a different region type."
        return "evaluator_matching", "RELATIONSHIP_ONLY_ERROR", emitted_best, "Geometry and type match; any remaining mismatch is non-geometric."

    rejected_near = evidence_candidate(truth_type, truth_bbox, rejected)
    if rejected_near is not None:
        reasons = set(rejected_near.rejection_reasons)
        if any("DUPLICATE" in reason.upper() for reason in reasons):
            return "duplicate_suppression", "SUPPRESSED_AS_DUPLICATE", rejected_near, "Matching candidate was rejected as a duplicate."
        if rejected_near.region_type == "SECTION_CONTAINER" or any("section" in reason.casefold() for reason in reasons):
            return "structural_filtering", "SUPPRESSED_AS_SECTION_CONTAINER", rejected_near, "Candidate was classified or suppressed as a section container."
        if rejected_near.region_type == "POSSIBLE_TABLE" or any("table" in reason.casefold() or "grid" in reason.casefold() for reason in reasons):
            return "structural_filtering", "SUPPRESSED_AS_POSSIBLE_TABLE", rejected_near, "Candidate was classified or suppressed as table structure."
        return "candidate_filtering", "DETECTED_BUT_REJECTED", rejected_near, "Nearby candidate appears in rejected diagnostics."

    structural_best = evidence_candidate(truth_type, truth_bbox, structural)
    if structural_best is not None:
        category = "SUPPRESSED_AS_POSSIBLE_TABLE" if structural_best.region_type == "POSSIBLE_TABLE" else "SUPPRESSED_AS_SECTION_CONTAINER"
        return "structural_classification", category, structural_best, "Ground-truth region is represented by a structural candidate that is not emitted as a field."

    filtered_best = evidence_candidate(truth_type, truth_bbox, filtered)
    if filtered_best is not None:
        if filtered_best.region_type != truth_type:
            return "candidate_classification", "WRONG_REGION_TYPE", filtered_best, "Accepted candidate has a different predicted region type."
        return "final_template_field_emission", "BOUNDING_BOX_IOU_TOO_LOW", filtered_best, "Accepted candidate was not emitted with evaluation-quality overlap."

    merged_best = evidence_candidate(truth_type, truth_bbox, merged)
    if merged_best is not None:
        if containment(truth_bbox, merged_best.bbox) >= CONTAINMENT_THRESHOLD and area(merged_best.bbox) > area(truth_bbox) * 1.8:
            return "candidate_merging", "MERGED_WITH_NEIGHBOR", merged_best, "Merged candidate contains the truth region plus substantial neighboring area."
        if merged_best.region_type != truth_type:
            return "candidate_classification", "WRONG_REGION_TYPE", merged_best, "Merged candidate was classified as a different type."
        return "candidate_filtering", "DETECTED_BUT_REJECTED", merged_best, "Candidate reached the merged stage but not the filtered stage."

    raw_overlaps = [item for item in raw if compatible_region_type(truth_type, item.region_type) and intersection(truth_bbox, item.bbox) > 0]
    raw_best = evidence_candidate(truth_type, truth_bbox, raw)
    if len(raw_overlaps) >= 2 and sum(containment(item.bbox, truth_bbox) for item in raw_overlaps) >= 1.0:
        return "raw_detection", "SPLIT_INCORRECTLY", raw_best, "Truth region overlaps multiple raw fragments but no usable merged candidate."
    if raw_best is not None:
        return "candidate_merging", "DETECTED_BUT_REJECTED", raw_best, "Raw geometry was detected but did not survive later candidate stages."
    if emitted_best and compatible_region_type(truth_type, emitted_best.region_type) and (
        bbox_iou(truth_bbox, emitted_best.bbox) > 0 or center_distance(truth_bbox, emitted_best.bbox) <= NEAR_CENTER_THRESHOLD
    ):
        return "evaluator_matching", "BOUNDING_BOX_IOU_TOO_LOW", emitted_best, "Nearest emitted region did not reach the evaluation IoU threshold."
    return "raw_detection", "NOT_DETECTED", raw_best, "No sufficiently close raw, filtered, structural, or emitted geometry was found."


def is_geometry_failure(record: dict[str, Any]) -> bool:
    return record.get("status") == "false_negative" and bool(record.get("truth_region_type"))


def recommended_fix_group(form_id: str, region_type: str, category: str) -> str:
    if category == "RELATIONSHIP_ONLY_ERROR":
        return "RELATIONSHIP_ONLY_ERROR"
    if region_type == "CHECKBOX" and form_id == "life_insurance_death_claim":
        return "LIFE_CHECKBOX_RECOVERY"
    if region_type == "INPUT_LINE":
        return "FIRE_INPUT_LINE_RECOVERY" if form_id == "fire_insurance_claim" else "LIFE_INPUT_LINE_RECOVERY"
    if region_type == "MULTILINE_BOX":
        return "FIRE_MULTILINE_RECOVERY"
    if region_type == "TABLE":
        return "TABLE_STRUCTURE_IMPLEMENTATION"
    if region_type in {"SIGNATURE_AREA", "SIGNATURE_REGION"}:
        return "SIGNATURE_REGION_IMPLEMENTATION"
    return "SEMANTIC_ONLY_ERROR" if category == "WRONG_REGION_TYPE" else "UNKNOWN"


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required candidate diagnostic file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_page_stages(diagnostics: Path, width: int, height: int, template: dict[str, Any], page_number: int) -> dict[str, list[Candidate]]:
    for filename in REQUIRED_DIAGNOSTICS:
        if not (diagnostics / filename).is_file():
            raise FileNotFoundError(f"Required candidate diagnostic file is missing: {diagnostics / filename}")
    loaded = {name: read_json(diagnostics / name) for name in REQUIRED_DIAGNOSTICS}
    raw = [normalized_candidate(item, "raw_contour", width, height) for item in loaded["raw_contours.json"]]
    raw += [normalized_candidate(item, "raw_line", width, height) for item in loaded["raw_lines.json"]]
    raw += [normalized_candidate(item, "raw_checkbox", width, height) for item in loaded["raw_checkbox_candidates.json"]]
    merged = [normalized_candidate(item, "merged", width, height) for item in loaded["merged_candidates.json"]]
    filtered = [normalized_candidate(item, "filtered", width, height) for item in loaded["filtered_candidates.json"]]
    filtered += [normalized_candidate(item, "filtered_checkbox", width, height) for item in loaded["filtered_checkbox_candidates.json"]]
    rejected = [normalized_candidate(item, "rejected", width, height) for item in loaded["rejected_candidates.json"]]
    rejected += [normalized_candidate(item, "rejected_checkbox", width, height) for item in loaded["rejected_checkbox_candidates.json"]]
    structural = [item for item in merged if item.region_type in STRUCTURAL_TYPES]
    return {"raw": raw, "merged": merged, "filtered": filtered, "rejected": rejected, "structural": structural, "emitted": emitted_candidates(template, page_number)}


def candidate_fields(prefix: str, candidate: Candidate | None, truth_bbox: Sequence[float]) -> dict[str, Any]:
    return {
        f"{prefix}_candidate_id": candidate.candidate_id if candidate else "",
        f"{prefix}_candidate_bbox": json.dumps(candidate.bbox, separators=(",", ":")) if candidate else "",
        f"{prefix}_iou": round(bbox_iou(truth_bbox, candidate.bbox), 6) if candidate else "",
    }


def draw_overlay(image: Any, records: Sequence[dict[str, Any]], candidates: dict[str, dict[str, Candidate | None]]) -> Any:
    overlay = image.copy()
    height, width = overlay.shape[:2]
    colors = {"truth": (0, 0, 255), "raw": (0, 215, 255), "filtered": (0, 180, 0), "emitted": (255, 80, 0)}
    for index, record in enumerate(records, 1):
        truth_bbox = tuple(json.loads(record["ground_truth_bbox"]))
        items = [("truth", truth_bbox)]
        ref = candidates[record["analysis_id"]]
        for name in ("raw", "filtered", "emitted"):
            candidate = ref[name]
            if candidate:
                items.append((name, candidate.bbox))
        for name, bbox in items:
            pixels = (round(bbox[0] * width), round(bbox[1] * height), round(bbox[2] * width), round(bbox[3] * height))
            cv2.rectangle(overlay, pixels[:2], pixels[2:], colors[name], 2)
        anchor_x, anchor_y = round(truth_bbox[0] * width), max(15, round(truth_bbox[1] * height) - 7)
        raw_iou = record["nearest_raw_iou"] or 0
        filtered_iou = record["nearest_filtered_iou"] or 0
        emitted_iou = record["nearest_emitted_iou"] or 0
        label = f"{index} {record['failure_category']} R:{raw_iou} F:{filtered_iou} E:{emitted_iou}"
        cv2.putText(overlay, label, (anchor_x, anchor_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 0, 200), 1, cv2.LINE_AA)
    return overlay


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output: Path, rows: list[dict[str, Any]], detail_rows: list[dict[str, Any]], checksums: dict[str, str]) -> None:
    rows.sort(key=analysis_sort_key)
    detail_rows.sort(key=lambda item: (item["form_id"], int(item["page_number"]), item["ground_truth_field_id"], item["stage"]))
    missed_columns = [
        "analysis_id", "form_id", "form_family", "page_number", "ground_truth_field_id", "ground_truth_region_type", "ground_truth_bbox",
        "nearest_raw_candidate_id", "nearest_raw_candidate_bbox", "nearest_raw_iou",
        "nearest_filtered_candidate_id", "nearest_filtered_candidate_bbox", "nearest_filtered_iou",
        "nearest_emitted_candidate_id", "nearest_emitted_candidate_bbox", "nearest_emitted_iou",
        "nearest_candidate_type", "failure_stage", "failure_category", "rejection_reasons",
        "inside_possible_table", "inside_section_container", "column_id", "nearby_ocr_text", "nearby_ocr_distance",
        "recommended_fix_group", "diagnostic_notes",
    ]
    write_csv(output / "missed_regions.csv", rows, missed_columns)
    detail_columns = list(detail_rows[0]) if detail_rows else ["analysis_id", "form_id", "page_number", "ground_truth_field_id", "stage"]
    write_csv(output / "nearest_candidate_analysis.csv", detail_rows, detail_columns)

    rejection_counts: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        reasons = row["rejection_reasons"].split("|") if row["rejection_reasons"] else ["NONE"]
        for reason in reasons:
            rejection_counts[(row["form_id"], row["ground_truth_region_type"], reason)] += 1
    rejection_rows = [
        {"form_id": key[0], "ground_truth_region_type": key[1], "rejection_reason": key[2], "count": count}
        for key, count in sorted(rejection_counts.items())
    ]
    write_csv(output / "rejection_reason_summary.csv", rejection_rows, ("form_id", "ground_truth_region_type", "rejection_reason", "count"))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["recommended_fix_group"]].append(row)
    fix_groups = {
        "schema_version": "1.0.0",
        "groups": [
            {
                "group_id": group_id,
                "count": len(grouped[group_id]),
                "forms": sorted({item["form_id"] for item in grouped[group_id]}),
                "region_types": sorted({item["ground_truth_region_type"] for item in grouped[group_id]}),
                "failure_categories": sorted({item["failure_category"] for item in grouped[group_id]}),
                "analysis_ids": [item["analysis_id"] for item in grouped[group_id]],
                "recommended_task": FIX_DESCRIPTIONS.get(group_id, "Review this residual group before changing production logic."),
            }
            for group_id in sorted(grouped)
        ],
    }
    (output / "recommended_fix_groups.json").write_text(json.dumps(fix_groups, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    counter = lambda key: dict(sorted(Counter(str(item[key]) for item in rows).items()))
    summary = {
        "schema_version": "1.0.0",
        "analysis_name": output.name,
        "false_negative_count": len(rows),
        "by_form": counter("form_id"),
        "by_region_type": counter("ground_truth_region_type"),
        "by_failure_category": counter("failure_category"),
        "by_failure_stage": counter("failure_stage"),
        "by_recommended_fix_group": counter("recommended_fix_group"),
        "rejection_reasons": dict(sorted(Counter(reason for item in rows for reason in item["rejection_reasons"].split("|") if reason).items())),
        "ground_truth_integrity": {"algorithm": "sha256", "verified": True, "checksums": dict(sorted(checksums.items()))},
        "candidate_processing_stages": [
            "raw contour or line detection", "candidate feature generation", "candidate merging",
            "candidate classification", "structural filtering", "duplicate suppression",
            "final template-field emission", "evaluator matching",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Residual development geometry analysis", "",
        f"Analyzed **{len(rows)}** unmatched ground-truth regions. No predictions or ground truth were modified.", "",
        "## Candidate-processing pipeline", "",
    ]
    lines.extend(f"{index}. {stage}" for index, stage in enumerate(summary["candidate_processing_stages"], 1))
    for title, key in (("Form", "by_form"), ("Region type", "by_region_type"), ("Failure category", "by_failure_category"), ("Candidate-processing stage", "by_failure_stage"), ("Rejection reason", "rejection_reasons"), ("Recommended future implementation stage", "by_recommended_fix_group")):
        lines.extend(["", f"## By {title}", "", "| Group | Count |", "|---|---:|"])
        lines.extend(f"| `{name}` | {count} |" for name, count in summary[key].items())
    lines.extend(["", "## Individual false negatives", "", "| Form | Page | Field | Type | Stage | Category | Fix group |", "|---|---:|---|---|---|---|---|"])
    for row in rows:
        lines.append(f"| `{row['form_id']}` | {row['page_number']} | `{row['ground_truth_field_id']}` | `{row['ground_truth_region_type']}` | `{row['failure_stage']}` | `{row['failure_category']}` | `{row['recommended_fix_group']}` |")
    lines.extend(["", "Ground-truth SHA-256 verification passed for every selected development form."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    manifest_path, run_dir, output = args.manifest.resolve(), args.run_dir.resolve(), args.output_dir.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    available = {item["form_id"]: item for item in manifest["forms"] if item["split"] == args.split}
    selected_ids = args.form_ids or sorted(available)
    unknown = sorted(set(selected_ids) - set(available))
    if unknown:
        raise ValueError(f"Unknown form(s) for split {args.split!r}: {unknown}")
    selected = [available[form_id] for form_id in sorted(selected_ids)]
    if args.split != "development":
        raise ValueError("Residual geometry analysis is restricted to the development split.")

    schema = json.loads((ROOT / manifest["template_schema"]).read_text(encoding="utf-8"))
    checksums: dict[str, str] = {}
    templates: dict[str, dict[str, Any]] = {}
    truth_field_ids: dict[str, set[str]] = {}
    predictions: dict[str, dict[str, Any]] = {}
    for form in selected:
        truth_path = ROOT / form["ground_truth_template"]
        checksums[form["form_id"]] = verify_checksum(truth_path, form["ground_truth_sha256"])
        templates[form["form_id"]] = json.loads(truth_path.read_text(encoding="utf-8"))
        validate_template(templates[form["form_id"]], schema, truth_path)
        truth_field_ids[form["form_id"]] = {
            field["field_id"]
            for page in templates[form["form_id"]]["pages"]
            for field in page.get("fields", [])
        }
        prediction_path = ROOT / form["predicted_template_output"]
        predictions[form["form_id"]] = json.loads(prediction_path.read_text(encoding="utf-8"))
        validate_template(predictions[form["form_id"]], schema, prediction_path)

    unmatched_path = run_dir / "unmatched_truth.csv"
    if not unmatched_path.is_file():
        raise FileNotFoundError(f"Benchmark unmatched-truth report is missing: {unmatched_path}")
    with unmatched_path.open(encoding="utf-8-sig", newline="") as stream:
        unmatched = [row for row in csv.DictReader(stream) if row["form_id"] in selected_ids and is_geometry_failure(row)]

    if output.exists():
        shutil.rmtree(output)
    (output / "overlays").mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    overlay_records: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    overlay_candidates: dict[str, dict[str, Candidate | None]] = {}
    page_cache: dict[tuple[str, int], Any] = {}

    for truth in sorted(unmatched, key=lambda item: (item["form_id"], int(item["page_number"]), item["truth_field_id"])):
        if truth["truth_field_id"] not in truth_field_ids[truth["form_id"]]:
            raise ValueError(f"Unmatched-truth field is absent from frozen ground truth: {truth['truth_field_id']}")
        form = available[truth["form_id"]]
        page_number = int(truth["page_number"])
        image_path = ROOT / form["page_images"][page_number - 1]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Development page image is missing: {image_path}")
        page_cache[(truth["form_id"], page_number)] = image
        height, width = image.shape[:2]
        diagnostics = run_dir / "forms" / truth["form_id"] / "generator_artifacts" / "candidate_diagnostics" / f"page_{page_number}"
        stages = load_page_stages(diagnostics, width, height, predictions[truth["form_id"]], page_number)
        truth_bbox = tuple(float(truth[key]) for key in ("truth_x1", "truth_y1", "truth_x2", "truth_y2"))
        stage, category, evidence, notes = classify_failure(truth["truth_region_type"], truth_bbox, **stages)
        if category not in FAILURE_CATEGORIES:
            raise RuntimeError(f"Unsupported failure category: {category}")
        raw_nearest = nearest_center(truth_bbox, stages["raw"])
        filtered_nearest = nearest_center(truth_bbox, stages["filtered"])
        emitted_nearest = nearest_center(truth_bbox, stages["emitted"])
        # Rejection reasons belong only to the candidate that explains the
        # selected failure. Do not attach a nearby unrelated rejected shape to
        # an emitted-box or evaluator-matching failure.
        rejection_source = evidence if evidence and evidence.rejection_reasons else None
        group = recommended_fix_group(truth["form_id"], truth["truth_region_type"], category)
        analysis_id = stable_id(truth["form_id"], page_number, truth["truth_field_id"])
        row: dict[str, Any] = {
            "analysis_id": analysis_id,
            "form_id": truth["form_id"], "form_family": truth["form_family"], "page_number": page_number,
            "ground_truth_field_id": truth["truth_field_id"], "ground_truth_region_type": truth["truth_region_type"],
            "ground_truth_bbox": json.dumps(truth_bbox, separators=(",", ":")),
            **candidate_fields("nearest_raw", raw_nearest, truth_bbox),
            **candidate_fields("nearest_filtered", filtered_nearest, truth_bbox),
            **candidate_fields("nearest_emitted", emitted_nearest, truth_bbox),
            "nearest_candidate_type": evidence.region_type if evidence else "",
            "failure_stage": stage, "failure_category": category,
            "rejection_reasons": "|".join(rejection_source.rejection_reasons) if rejection_source else "",
            "inside_possible_table": evidence.inside_possible_table if evidence else False,
            "inside_section_container": evidence.inside_section_container if evidence else False,
            "column_id": evidence.column_id if evidence else "",
            "nearby_ocr_text": evidence.nearby_ocr_text if evidence else "",
            "nearby_ocr_distance": evidence.nearby_ocr_distance if evidence and evidence.nearby_ocr_distance is not None else "",
            "recommended_fix_group": group, "diagnostic_notes": notes,
        }
        rows.append(row)
        overlay_records[(truth["form_id"], page_number)].append(row)
        overlay_candidates[analysis_id] = {"raw": raw_nearest, "filtered": filtered_nearest, "emitted": emitted_nearest}
        for stage_name, candidates in stages.items():
            best = best_iou(truth_bbox, candidates)
            nearest = nearest_center(truth_bbox, candidates)
            contained = best_containment(truth_bbox, candidates)
            same_type = best_iou(truth_bbox, [item for item in candidates if item.region_type == truth["truth_region_type"]])
            details.append({
                "analysis_id": analysis_id, "form_id": truth["form_id"], "page_number": page_number,
                "ground_truth_field_id": truth["truth_field_id"], "ground_truth_region_type": truth["truth_region_type"], "stage": stage_name,
                "best_iou_candidate_id": best.candidate_id if best else "", "best_iou": round(bbox_iou(truth_bbox, best.bbox), 6) if best else "",
                "nearest_center_candidate_id": nearest.candidate_id if nearest else "", "center_distance": round(center_distance(truth_bbox, nearest.bbox), 6) if nearest else "",
                "best_containment_candidate_id": contained.candidate_id if contained else "",
                "truth_in_candidate": round(containment(truth_bbox, contained.bbox), 6) if contained else "",
                "candidate_in_truth": round(containment(contained.bbox, truth_bbox), 6) if contained else "",
                "same_type_candidate_id": same_type.candidate_id if same_type else "",
                "accepted_under_different_type": bool(best and best.region_type != truth["truth_region_type"] and bbox_iou(truth_bbox, best.bbox) >= EVIDENCE_IOU_THRESHOLD),
            })

    write_reports(output, rows, details, checksums)
    for (form_id, page_number), records in sorted(overlay_records.items()):
        overlay = draw_overlay(page_cache[(form_id, page_number)], records, overlay_candidates)
        cv2.imwrite(str(output / "overlays" / f"{form_id}_page_{page_number}_residuals.png"), overlay)
    print(f"Residual regions: {len(rows)}")
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
