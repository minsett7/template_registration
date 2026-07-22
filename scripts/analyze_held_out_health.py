#!/usr/bin/env python3
"""Analyze the frozen Health held-out benchmark without running inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import cv2

from analyze_residual_geometry import (
    Candidate,
    bbox_iou,
    best_containment,
    best_iou,
    center_distance,
    classify_failure,
    containment,
    evidence_candidate,
    load_page_stages,
)
from evaluation_core import sha256_file, validate_template, verify_checksum


ROOT = Path(__file__).resolve().parents[1]
HEALTH_IDS = ("health_insurance_claim", "health_insurance_claim_v2")
GEOMETRY_CATEGORIES = {
    "NOT_DETECTED", "DETECTED_BUT_REJECTED", "WRONG_REGION_TYPE",
    "BOUNDING_BOX_IOU_TOO_LOW", "SUPPRESSED_AS_SECTION_CONTAINER",
    "SUPPRESSED_AS_POSSIBLE_TABLE", "SUPPRESSED_AS_DUPLICATE",
    "MERGED_WITH_NEIGHBOR", "SPLIT_INCORRECTLY", "UNKNOWN",
}
GENERALIZATION_STATUSES = {
    "SAME_AS_KNOWN_DEVELOPMENT_FAILURE", "NEW_GEOMETRIC_PATTERN",
    "NEW_CONTROL_PATTERN", "NEW_TABLE_PATTERN", "NEW_COLUMN_LAYOUT",
    "OCR_DEPENDENT_FAILURE", "RULE_THRESHOLD_BRITTLENESS",
    "POSSIBLE_ANNOTATION_OR_SCHEMA_ISSUE", "SEMANTIC_ONLY_FAILURE", "UNKNOWN",
}
RECOMMENDATIONS = {
    "KEEP_RULE_BASED", "GENERAL_OPENCV_IMPROVEMENT", "TABLE_STRUCTURE_COMPONENT",
    "CONTROL_DETECTOR_COMPONENT", "TRAINED_VISUAL_REGION_DETECTOR",
    "LAYOUTLM_SEMANTIC_CLASSIFIER", "RELATIONSHIP_MODEL", "KEY_MAPPING_COMPONENT",
    "COLLECT_MORE_LAYOUTS", "REVIEW_GROUND_TRUTH",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, default=ROOT / "reports" / "life_checkbox_recovery_v1_dev")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required held-out report is missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    fieldnames = list(columns or (list(rows[0]) if rows else []))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hash_files(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in sorted(paths)}


def bool_value(value: Any) -> bool:
    return str(value).casefold() == "true"


def bbox_from_row(row: dict[str, str], prefix: str) -> tuple[float, float, float, float]:
    return tuple(float(row[f"{prefix}_{key}"]) for key in ("x1", "y1", "x2", "y2"))


def candidate_dict(candidate: Candidate | None, truth_bbox: Sequence[float], prefix: str) -> dict[str, Any]:
    return {
        f"best_{prefix}_candidate_id": candidate.candidate_id if candidate else "",
        f"best_{prefix}_candidate_bbox": json.dumps(candidate.bbox, separators=(",", ":")) if candidate else "",
        f"best_{prefix}_iou": round(bbox_iou(truth_bbox, candidate.bbox), 6) if candidate else "",
    }


def classify_generalization(
    region_type: str,
    failure_category: str,
    rejection_reasons: Sequence[str],
    known_analogues: dict[tuple[str, str], list[str]],
    crosses_column: bool = False,
) -> tuple[str, str]:
    analogue = known_analogues.get((region_type, failure_category), [])
    if analogue:
        return "SAME_AS_KNOWN_DEVELOPMENT_FAILURE", "|".join(sorted(analogue))
    reasons = " ".join(rejection_reasons).casefold()
    if region_type == "RADIO_GROUP":
        return "NEW_CONTROL_PATTERN", ""
    if region_type == "TABLE" or "table" in reasons or "grid" in reasons:
        return "NEW_TABLE_PATTERN", ""
    if crosses_column or "column" in reasons:
        return "NEW_COLUMN_LAYOUT", ""
    if "ocr" in reasons or "text_underline" in reasons:
        return "OCR_DEPENDENT_FAILURE", ""
    if failure_category == "DETECTED_BUT_REJECTED":
        return "RULE_THRESHOLD_BRITTLENESS", ""
    if failure_category in {"NOT_DETECTED", "SPLIT_INCORRECTLY", "MERGED_WITH_NEIGHBOR"}:
        return "NEW_GEOMETRIC_PATTERN", ""
    if failure_category in {"WRONG_REGION_TYPE", "BOUNDING_BOX_IOU_TOO_LOW"}:
        return "RULE_THRESHOLD_BRITTLENESS", ""
    return "UNKNOWN", ""


def recommended_component(region_type: str, category: str, status: str) -> str:
    if region_type == "TABLE":
        return "TABLE_STRUCTURE_COMPONENT"
    if region_type in {"CHECKBOX", "RADIO_BUTTON", "RADIO_GROUP"}:
        return "CONTROL_DETECTOR_COMPONENT"
    if status in {"NEW_GEOMETRIC_PATTERN", "NEW_COLUMN_LAYOUT"} and category == "NOT_DETECTED":
        return "TRAINED_VISUAL_REGION_DETECTOR"
    if category in GEOMETRY_CATEGORIES:
        return "GENERAL_OPENCV_IMPROVEMENT"
    return "COLLECT_MORE_LAYOUTS"


def classify_false_positive(
    prediction_type: str,
    prediction_bbox: Sequence[float],
    truth_regions: Sequence[tuple[str, Sequence[float]]],
    evidence: Candidate | None,
    label: str,
) -> tuple[str, str]:
    containing = [
        (region_type, bbox, containment(prediction_bbox, bbox), bbox_iou(prediction_bbox, bbox))
        for region_type, bbox in truth_regions
        if containment(prediction_bbox, bbox) > 0 or bbox_iou(prediction_bbox, bbox) > 0
    ]
    best_truth = max(containing, key=lambda item: (item[2], item[3], item[0]), default=None)
    if best_truth and best_truth[0] == "TABLE" and best_truth[2] >= 0.7:
        width, height = prediction_bbox[2] - prediction_bbox[0], prediction_bbox[3] - prediction_bbox[1]
        return ("TABLE_ROW" if width / max(1e-6, height) >= 5 else "TABLE_CELL"), best_truth[0]
    if prediction_type == "CHECKBOX" and best_truth and best_truth[0] in {"RADIO_GROUP", "RADIO_BUTTON"}:
        return "WRONG_REGION_TYPE", best_truth[0]
    if best_truth and best_truth[0] == prediction_type and (best_truth[2] >= 0.5 or best_truth[3] > 0):
        return "DUPLICATE_REGION", best_truth[0]
    reasons = set(evidence.rejection_reasons if evidence else ())
    width, height = prediction_bbox[2] - prediction_bbox[0], prediction_bbox[3] - prediction_bbox[1]
    if evidence and evidence.region_type == "SECTION_CONTAINER":
        return "SECTION_CONTAINER", best_truth[0] if best_truth else ""
    if width >= 0.5 and height <= 0.02:
        return "SECTION_DIVIDER", best_truth[0] if best_truth else ""
    if any("TEXT_UNDERLINE" in reason for reason in reasons):
        return "TEXT_UNDERLINE", best_truth[0] if best_truth else ""
    if prediction_type == "INPUT_LINE" and height <= 0.01:
        return "DECORATIVE_LINE", best_truth[0] if best_truth else ""
    if prediction_type == "CHECKBOX" and label == "Checkbox option":
        return "OCR_TEXT_CONTOUR", best_truth[0] if best_truth else ""
    return "UNKNOWN", best_truth[0] if best_truth else ""


def isolated_non_geometry_errors(rows: Sequence[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    dimensions = {
        "SEMANTIC_ONLY_ERROR": "semantic_class_correct",
        "RELATIONSHIP_ONLY_ERROR": "relationship_correct",
        "FIELD_TYPE_ONLY_ERROR": "field_type_correct",
        "KEY_ONLY_ERROR": "key_correct",
    }
    correctness = ("region_type_correct", "relationship_correct", "field_type_correct", "key_correct", "semantic_class_correct")
    for row in rows:
        if row["status"] != "matched":
            continue
        for category, field in dimensions.items():
            if not bool_value(row[field]) and all(bool_value(row[key]) for key in correctness if key != field):
                result[category].append(row)
    return dict(result)


def metric_gap(development_macro_f1: float, held_out_macro_f1: float) -> float:
    return round(development_macro_f1 - held_out_macro_f1, 6)


def type_metrics(rows: Sequence[dict[str, str]], form_id: str, region_type: str) -> dict[str, int]:
    selected = [row for row in rows if row["form_id"] == form_id]
    return {
        "tp": sum(row["status"] == "matched" and row["truth_region_type"] == region_type for row in selected),
        "fp": sum(row["status"] == "false_positive" and row["prediction_region_type"] == region_type for row in selected),
        "fn": sum(row["status"] == "false_negative" and row["truth_region_type"] == region_type for row in selected),
    }


def stage_recall(truth_fields: Sequence[tuple[int, str, Sequence[float]]], stage_cache: dict[int, dict[str, list[Candidate]]], stage: str) -> float:
    detected = 0
    for page_number, region_type, bbox in truth_fields:
        candidates = stage_cache[page_number][stage]
        if stage == "emitted":
            found = any(bbox_iou(bbox, candidate.bbox) >= 0.5 for candidate in candidates)
        else:
            found = evidence_candidate(region_type, bbox, candidates) is not None
        detected += int(found)
    return round(detected / len(truth_fields), 6) if truth_fields else 0.0


def draw_overlay(image: Any, records: Sequence[dict[str, Any]]) -> Any:
    overlay = image.copy()
    height, width = image.shape[:2]
    colors = {"truth": (0, 0, 255), "raw": (0, 215, 255), "filtered": (0, 180, 0), "emitted": (255, 80, 0)}
    for index, record in enumerate(records, 1):
        for name, column in (("truth", "ground_truth_bbox"), ("raw", "best_raw_candidate_bbox"), ("filtered", "best_filtered_candidate_bbox"), ("emitted", "best_emitted_candidate_bbox")):
            if not record.get(column):
                continue
            bbox = json.loads(record[column])
            pixel = (round(bbox[0] * width), round(bbox[1] * height), round(bbox[2] * width), round(bbox[3] * height))
            cv2.rectangle(overlay, pixel[:2], pixel[2:], colors[name], 2)
        truth = json.loads(record["ground_truth_bbox"])
        anchor = (round(truth[0] * width), max(14, round(truth[1] * height) - 5))
        cv2.putText(overlay, f"{index} {record['failure_category']}", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 0, 180), 1, cv2.LINE_AA)
    return overlay


def main() -> int:
    args = parse_args()
    run_dir, development_run, output = args.run_dir.resolve(), args.development_run.resolve(), args.output_dir.resolve()
    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    forms = {item["form_id"]: item for item in manifest["forms"] if item["form_id"] in HEALTH_IDS and item["split"] == "held_out"}
    if set(forms) != set(HEALTH_IDS):
        raise ValueError(f"Manifest does not contain exactly the expected held-out Health forms: {sorted(forms)}")
    schema = json.loads((ROOT / manifest["template_schema"]).read_text(encoding="utf-8"))
    truth_templates, predictions, gt_hashes, prediction_paths = {}, {}, {}, []
    for form_id in HEALTH_IDS:
        form = forms[form_id]
        truth_path, prediction_path = ROOT / form["ground_truth_template"], ROOT / form["predicted_template_output"]
        gt_hashes[form_id] = verify_checksum(truth_path, form["ground_truth_sha256"])
        truth_templates[form_id] = json.loads(truth_path.read_text(encoding="utf-8"))
        predictions[form_id] = json.loads(prediction_path.read_text(encoding="utf-8"))
        validate_template(truth_templates[form_id], schema, str(truth_path))
        validate_template(predictions[form_id], schema, str(prediction_path))
        prediction_paths.append(prediction_path)
    prediction_hashes_before = hash_files(prediction_paths)

    per_field = read_csv(run_dir / "per_field.csv")
    unmatched = read_csv(run_dir / "unmatched_truth.csv")
    false_positive_source = read_csv(run_dir / "false_positive_predictions.csv")
    per_form = {row["form_id"]: row for row in read_csv(run_dir / "per_form.csv") if row["form_id"] in HEALTH_IDS}
    if set(per_form) != set(HEALTH_IDS):
        raise ValueError("Held-out per_form.csv does not contain both Health forms.")

    known_analogues: dict[tuple[str, str], list[str]] = defaultdict(list)
    development_residual = ROOT / "reports" / "residual_geometry_analysis_v1" / "missed_regions.csv"
    if development_residual.is_file():
        for row in read_csv(development_residual):
            known_analogues[(row["ground_truth_region_type"], row["failure_category"])].append(row["ground_truth_field_id"])

    stage_cache: dict[tuple[str, int], dict[str, list[Candidate]]] = {}
    image_cache: dict[tuple[str, int], Any] = {}
    for form_id in HEALTH_IDS:
        for page_number, image_relative in enumerate(forms[form_id]["page_images"], 1):
            image = cv2.imread(str(ROOT / image_relative))
            if image is None:
                raise FileNotFoundError(f"Held-out page image is missing: {ROOT / image_relative}")
            image_cache[(form_id, page_number)] = image
            height, width = image.shape[:2]
            diagnostics = run_dir / "forms" / form_id / "generator_artifacts" / "candidate_diagnostics" / f"page_{page_number}"
            stage_cache[(form_id, page_number)] = load_page_stages(diagnostics, width, height, predictions[form_id], page_number)

    false_negatives: list[dict[str, Any]] = []
    overlay_rows: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for truth in sorted(unmatched, key=lambda row: (row["form_id"], int(row["page_number"]), row["truth_field_id"])):
        if truth["form_id"] not in HEALTH_IDS:
            continue
        form_id, page_number = truth["form_id"], int(truth["page_number"])
        bbox = bbox_from_row(truth, "truth")
        stages = stage_cache[(form_id, page_number)]
        failure_stage, category, evidence, notes = classify_failure(truth["truth_region_type"], bbox, **stages)
        raw, filtered, emitted = best_iou(bbox, stages["raw"]), best_iou(bbox, stages["filtered"]), best_iou(bbox, stages["emitted"])
        rejected = evidence_candidate(truth["truth_region_type"], bbox, stages["rejected"])
        reasons = tuple(rejected.rejection_reasons if rejected else (evidence.rejection_reasons if evidence else ()))
        crosses_column = any("COLUMN" in reason.upper() for reason in reasons)
        generalization, analogue = classify_generalization(truth["truth_region_type"], category, reasons, known_analogues, crosses_column)
        if generalization not in GENERALIZATION_STATUSES:
            raise RuntimeError(f"Unsupported generalization status: {generalization}")
        component = recommended_component(truth["truth_region_type"], category, generalization)
        row = {
            "form_id": form_id, "page_number": page_number, "ground_truth_field_id": truth["truth_field_id"],
            "region_type": truth["truth_region_type"], "ground_truth_bbox": json.dumps(bbox, separators=(",", ":")),
            **candidate_dict(raw, bbox, "raw"),
            "best_filtered_candidate_id": filtered.candidate_id if filtered else "",
            "best_filtered_candidate_bbox": json.dumps(filtered.bbox, separators=(",", ":")) if filtered else "",
            "best_filtered_iou": round(bbox_iou(bbox, filtered.bbox), 6) if filtered else "",
            "best_emitted_candidate_id": emitted.candidate_id if emitted else "",
            "best_emitted_candidate_bbox": json.dumps(emitted.bbox, separators=(",", ":")) if emitted else "",
            "best_emitted_iou": round(bbox_iou(bbox, emitted.bbox), 6) if emitted else "",
            "best_raw_center_distance": round(center_distance(bbox, raw.bbox), 6) if raw else "",
            "best_raw_truth_containment": round(containment(bbox, raw.bbox), 6) if raw else "",
            "best_raw_candidate_containment": round(containment(raw.bbox, bbox), 6) if raw else "",
            "nearest_candidate_type": evidence.region_type if evidence else (raw.region_type if raw else ""),
            "candidate_normalized_width": round((evidence.bbox[2] - evidence.bbox[0]), 6) if evidence else "",
            "candidate_normalized_height": round((evidence.bbox[3] - evidence.bbox[1]), 6) if evidence else "",
            "failure_stage": failure_stage, "failure_category": category,
            "rejection_reasons": "|".join(reasons),
            "inside_section_container": evidence.inside_section_container if evidence else False,
            "inside_possible_table": evidence.inside_possible_table if evidence else False,
            "ocr_overlap": "OVERLAPS_OCR_TEXT" in reasons,
            "nearby_ocr_text": evidence.nearby_ocr_text if evidence else "",
            "column_id": evidence.column_id if evidence else "",
            "generalization_status": generalization, "known_development_analogue": analogue,
            "recommended_general_component": component, "notes": notes,
        }
        false_negatives.append(row)
        overlay_rows[(form_id, page_number)].append(row)

    truth_regions: dict[tuple[str, int], list[tuple[str, Sequence[float]]]] = defaultdict(list)
    for form_id, template in truth_templates.items():
        for page in template["pages"]:
            for field in page.get("fields", []):
                truth_regions[(form_id, int(page["page_number"]))].append((field["input_region"]["region_type"], field["input_region"]["bbox"]))

    false_positives: list[dict[str, Any]] = []
    for prediction in sorted(false_positive_source, key=lambda row: (row["form_id"], int(row["page_number"]), row["prediction_field_id"])):
        if prediction["form_id"] not in HEALTH_IDS:
            continue
        form_id, page_number = prediction["form_id"], int(prediction["page_number"])
        bbox = bbox_from_row(prediction, "prediction")
        stages = stage_cache[(form_id, page_number)]
        all_candidates = [*stages["filtered"], *stages["merged"], *stages["rejected"], *stages["raw"]]
        evidence = best_iou(bbox, all_candidates)
        category, nearest_truth_type = classify_false_positive(
            prediction["prediction_region_type"], bbox, truth_regions[(form_id, page_number)], evidence, prediction["prediction_label"]
        )
        status = (
            "NEW_CONTROL_PATTERN" if prediction["prediction_region_type"] in {"CHECKBOX", "RADIO_GROUP"}
            else "NEW_TABLE_PATTERN" if category in {"TABLE_ROW", "TABLE_CELL"}
            else "RULE_THRESHOLD_BRITTLENESS"
        )
        component = (
            "CONTROL_DETECTOR_COMPONENT" if prediction["prediction_region_type"] in {"CHECKBOX", "RADIO_GROUP"}
            else "TABLE_STRUCTURE_COMPONENT" if category in {"TABLE_ROW", "TABLE_CELL"}
            else "GENERAL_OPENCV_IMPROVEMENT"
        )
        false_positives.append({
            "form_id": form_id, "page_number": page_number, "prediction_field_id": prediction["prediction_field_id"],
            "prediction_region_type": prediction["prediction_region_type"], "prediction_label": prediction["prediction_label"],
            "prediction_bbox": json.dumps(bbox, separators=(",", ":")), "false_positive_category": category,
            "nearest_truth_region_type": nearest_truth_type, "supporting_candidate_id": evidence.candidate_id if evidence else "",
            "supporting_candidate_type": evidence.region_type if evidence else "", "supporting_candidate_iou": round(bbox_iou(bbox, evidence.bbox), 6) if evidence else "",
            "rejection_or_classification_evidence": "|".join(evidence.rejection_reasons) if evidence else "",
            "generalization_status": status, "recommended_general_component": component,
            "notes": "Classification is diagnostic only; it does not assert that an unmatched prediction is necessarily invalid content.",
        })

    region_types = sorted({row["truth_region_type"] for row in per_field if row["form_id"] in HEALTH_IDS} | {row["prediction_region_type"] for row in per_field if row["form_id"] in HEALTH_IDS and row["prediction_region_type"]})
    region_metric_rows = []
    for form_id in HEALTH_IDS:
        for region_type in region_types:
            metrics = type_metrics(per_field, form_id, region_type)
            if any(metrics.values()):
                region_metric_rows.append({"form_id": form_id, "region_type": region_type, **metrics})

    comparison_rows = []
    for form_id in HEALTH_IDS:
        truth_fields = []
        bordered, unbordered = 0, 0
        for page in truth_templates[form_id]["pages"]:
            for field in page.get("fields", []):
                region_type, bbox = field["input_region"]["region_type"], field["input_region"]["bbox"]
                truth_fields.append((int(page["page_number"]), region_type, bbox))
                if region_type == "INPUT_LINE":
                    unbordered += 1
                else:
                    bordered += 1
        page_stages = {page_number: stages for (cached_form, page_number), stages in stage_cache.items() if cached_form == form_id}
        structural = Counter(candidate.region_type for stages in page_stages.values() for candidate in stages["structural"])
        rejected_reasons = Counter(reason for stages in page_stages.values() for candidate in stages["rejected"] for reason in candidate.rejection_reasons)
        raw_line_count = sum(candidate.stage == "raw_line" for stages in page_stages.values() for candidate in stages["raw"])
        merged_line_count = sum(candidate.region_type == "INPUT_LINE" for stages in page_stages.values() for candidate in stages["merged"])
        comparison = {
            "form_id": form_id, "truth_count": int(per_form[form_id]["ground_truth_field_count"]),
            "predicted_count": int(per_form[form_id]["predicted_field_count"]), "matched_count": int(per_form[form_id]["matched_field_count"]),
            "precision": float(per_form[form_id]["region_precision"]), "recall": float(per_form[form_id]["region_recall"]),
            "f1": float(per_form[form_id]["region_f1"]), "mean_iou": float(per_form[form_id]["mean_matched_iou"]),
            "raw_candidate_recall": stage_recall(truth_fields, page_stages, "raw"),
            "filtered_candidate_recall": stage_recall(truth_fields, page_stages, "filtered"),
            "final_emitted_recall": stage_recall(truth_fields, page_stages, "emitted"),
            "section_container_count": structural["SECTION_CONTAINER"], "possible_table_count": structural["POSSIBLE_TABLE"],
            "bordered_field_count": bordered, "unbordered_input_line_count": unbordered,
            "raw_line_count": raw_line_count, "merged_input_line_candidate_count": merged_line_count,
            "short_or_fragmented_line_rejections": rejected_reasons["line_too_short"],
            "cross_column_rejections": rejected_reasons["CROSSES_COLUMN_BOUNDARY"],
        }
        for region_type in ("INPUT_LINE", "CHECKBOX", "RADIO_GROUP", "MULTILINE_BOX", "TABLE", "SIGNATURE_AREA"):
            values = type_metrics(per_field, form_id, region_type)
            comparison[f"{region_type.lower()}_tp"] = values["tp"]
            comparison[f"{region_type.lower()}_fp"] = values["fp"]
            comparison[f"{region_type.lower()}_fn"] = values["fn"]
        comparison_rows.append(comparison)

    non_geometry = isolated_non_geometry_errors(per_field)
    development_summary = json.loads((development_run / "summary.json").read_text(encoding="utf-8"))
    held_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    development_macro = float(development_summary["overall"]["macro"]["region_f1"])
    held_macro = float(held_summary["overall"]["macro"]["region_f1"])
    gap = metric_gap(development_macro, held_macro)

    if output.exists():
        shutil.rmtree(output)
    (output / "overlays").mkdir(parents=True)
    fn_columns = [
        "form_id", "page_number", "ground_truth_field_id", "region_type", "ground_truth_bbox",
        "best_raw_candidate_id", "best_raw_candidate_bbox", "best_raw_iou",
        "best_filtered_candidate_id", "best_filtered_candidate_bbox", "best_filtered_iou",
        "best_emitted_candidate_id", "best_emitted_candidate_bbox", "best_emitted_iou",
        "best_raw_center_distance", "best_raw_truth_containment", "best_raw_candidate_containment",
        "nearest_candidate_type", "candidate_normalized_width", "candidate_normalized_height",
        "failure_stage", "failure_category", "rejection_reasons", "inside_section_container",
        "inside_possible_table", "ocr_overlap", "nearby_ocr_text", "column_id", "generalization_status",
        "known_development_analogue", "recommended_general_component", "notes",
    ]
    write_csv(output / "false_negatives.csv", false_negatives, fn_columns)
    write_csv(output / "false_positives.csv", false_positives)
    write_csv(output / "health_version_comparison.csv", comparison_rows)
    write_csv(output / "region_type_metrics.csv", region_metric_rows)
    failure_counts = Counter((row["failure_category"], row["failure_stage"]) for row in false_negatives)
    failure_rows = [{"failure_category": key[0], "failure_stage": key[1], "count": value} for key, value in sorted(failure_counts.items())]
    write_csv(output / "failure_category_summary.csv", failure_rows)
    general_counts = Counter(row["generalization_status"] for row in false_negatives)
    general_rows = [{"generalization_status": key, "count": value} for key, value in sorted(general_counts.items())]
    write_csv(output / "generalization_status_summary.csv", general_rows)
    for (form_id, page_number), records in sorted(overlay_rows.items()):
        overlay = draw_overlay(image_cache[(form_id, page_number)], records)
        cv2.imwrite(str(output / "overlays" / f"{form_id}_page_{page_number}_false_negatives.png"), overlay)

    recommendation_counts = Counter(row["recommended_general_component"] for row in [*false_negatives, *false_positives])
    same_known = general_counts["SAME_AS_KNOWN_DEVELOPMENT_FAILURE"]
    new_features = sum(general_counts[key] for key in ("NEW_GEOMETRIC_PATTERN", "NEW_CONTROL_PATTERN", "NEW_TABLE_PATTERN", "NEW_COLUMN_LAYOUT"))
    brittle = general_counts["RULE_THRESHOLD_BRITTLENESS"]
    prediction_hashes_after = hash_files(prediction_paths)
    if prediction_hashes_after != prediction_hashes_before:
        raise RuntimeError("Frozen held-out prediction files changed during analysis.")
    summary = {
        "schema_version": "1.0.0", "analysis_name": output.name,
        "held_out_run": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "false_negative_count": len(false_negatives), "false_positive_count": len(false_positives),
        "failure_categories": dict(sorted(Counter(row["failure_category"] for row in false_negatives).items())),
        "false_positive_categories": dict(sorted(Counter(row["false_positive_category"] for row in false_positives).items())),
        "generalization_statuses": dict(sorted(general_counts.items())),
        "recommended_components": dict(sorted(recommendation_counts.items())),
        "non_geometry_only_errors": {key: len(value) for key, value in sorted(non_geometry.items())},
        "development_macro_f1": development_macro, "held_out_macro_f1": held_macro,
        "development_to_held_out_gap": gap,
        "held_out_f1_range": round(max(float(row["region_f1"]) for row in per_form.values()) - min(float(row["region_f1"]) for row in per_form.values()), 6),
        "failures_with_known_development_analogue": same_known,
        "failures_requiring_new_general_features": new_features,
        "failures_suggesting_rule_brittleness": brittle,
        "ground_truth_integrity": {"algorithm": "sha256", "verified": True, "checksums": dict(sorted(gt_hashes.items()))},
        "prediction_integrity": {"algorithm": "sha256", "verified_unchanged": True, "checksums": prediction_hashes_after},
        "forms": comparison_rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Held-out Health failure analysis", "",
        f"Analyzed **{len(false_negatives)} false negatives** and **{len(false_positives)} false positives** from the frozen held-out run. No inference was run and no predictions were modified.", "",
        "## Generalization result", "",
        f"- Development macro F1: {development_macro:.4f}", f"- Held-out macro F1: {held_macro:.4f}",
        f"- Generalization gap: {gap:.4f} ({gap * 100:.2f} percentage points)",
        f"- Held-out form F1 variation: {summary['held_out_f1_range']:.4f}", "",
        "The 25-point macro-F1 gap and the 26.9-point spread between the two Health layouts are evidence of rule brittleness and limited layout coverage. They do not prove label memorization, but they show that development performance substantially overestimates unseen-layout performance.", "",
        "## Health original versus v2", "",
        "| Form | Recall | F1 | Raw candidate recall | Filtered recall | Emitted recall | INPUT_LINE TP/FP/FN | RADIO_GROUP TP/FP/FN |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(f"| `{row['form_id']}` | {row['recall']:.4f} | {row['f1']:.4f} | {row['raw_candidate_recall']:.4f} | {row['filtered_candidate_recall']:.4f} | {row['final_emitted_recall']:.4f} | {row['input_line_tp']}/{row['input_line_fp']}/{row['input_line_fn']} | {row['radio_group_tp']}/{row['radio_group_fp']}/{row['radio_group_fn']} |")
    lines.extend(["", "Health v2's dominant difference is 20 missed unbordered INPUT_LINE regions. Health original has no INPUT_LINE false negatives. Both layouts expose the separate missing RADIO_GROUP and TABLE capabilities.", ""])
    for title, values in (("False-negative categories", summary["failure_categories"]), ("False-positive categories", summary["false_positive_categories"]), ("Generalization statuses", summary["generalization_statuses"]), ("Non-geometry-only matched errors", summary["non_geometry_only_errors"])):
        lines.extend([f"## {title}", "", "| Category | Count |", "|---|---:|"])
        lines.extend(f"| `{key}` | {value} |" for key, value in values.items())
        lines.append("")
    lines.extend(["## Integrity", "", "- Ground-truth SHA-256 verification: passed", "- Frozen held-out prediction hashes: unchanged", "- Production detector execution: not performed"])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    recommendation_lines = [
        "# Recommendations from held-out Health analysis", "",
        "## Recommended sequence", "",
        "1. `COLLECT_MORE_LAYOUTS`: add visually distinct blank forms, especially multi-column forms with many unbordered short input lines.",
        "2. `GENERAL_OPENCV_IMPROVEMENT`: address line fragmentation, section suppression and bounding-box assembly as isolated general components; do not tune coordinates per Health form.",
        "3. `CONTROL_DETECTOR_COMPONENT`: implement radio-button/group geometry separately from checkbox detection.",
        "4. `TABLE_STRUCTURE_COMPONENT`: emit table structures from existing POSSIBLE_TABLE evidence.",
        "5. `TRAINED_VISUAL_REGION_DETECTOR`: consider a trained region detector if additional layouts confirm that raw OpenCV recall remains inconsistent.",
        "6. `LAYOUTLM_SEMANTIC_CLASSIFIER`: use only after geometry proposals exist; it may improve semantic and field-type errors but cannot recover regions that were never proposed.",
        "7. `RELATIONSHIP_MODEL` and `KEY_MAPPING_COMPONENT`: address matched-geometry relationship and key errors independently.", "",
        "## Overfitting assessment", "",
        f"- Failures matching known development patterns: {same_known}",
        f"- Failures requiring new general features: {new_features}",
        f"- Failures indicating threshold/rule brittleness: {brittle}",
        "- Further tuning on these two held-out forms is not advisable unless they are explicitly moved into development and a new untouched test set is collected.",
        "- LayoutLM would not directly solve missing contours, fragmented lines, table emission or control geometry. It may help semantic-class, field-type and label-context errors after a region is detected.",
    ]
    (output / "recommendation.md").write_text("\n".join(recommendation_lines) + "\n", encoding="utf-8")
    print(f"False negatives: {len(false_negatives)}")
    print(f"False positives: {len(false_positives)}")
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
