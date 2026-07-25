"""Shared deterministic evaluation and diagnostics for template registration."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import cv2
from jsonschema import Draft202012Validator


RATE_METRICS = (
    "region_precision",
    "region_recall",
    "region_f1",
    "mean_matched_iou",
    "region_type_accuracy",
    "relationship_accuracy",
    "field_type_accuracy",
    "key_exact_accuracy",
    "semantic_class_accuracy",
    "label_text_accuracy_at_0_8",
)
COUNT_METRICS = (
    "predicted_field_count",
    "ground_truth_field_count",
    "matched_field_count",
)
AGREEMENT_KEYS = (
    "region_type",
    "relationship",
    "field_type",
    "key",
    "semantic_class",
    "label_text",
)

CANONICAL_SPLITS = ("development", "validation", "held_out")
SPLIT_ALIASES = {
    "development": "development",
    "validation": "validation",
    "held_out": "held_out",
    "held-out": "held_out",
}


class ManifestValidationError(ValueError):
    """Raised when the benchmark manifest is malformed."""


class SchemaValidationError(ValueError):
    """Raised when a template does not satisfy template.schema.json."""


class ChecksumMismatchError(ValueError):
    """Raised when frozen ground truth differs from its recorded digest."""


def normalize_split(value: str) -> str:
    """Return a canonical dataset split while accepting the historic hyphenated spelling."""
    try:
        return SPLIT_ALIASES[value]
    except (KeyError, TypeError):
        expected = ", ".join((*CANONICAL_SPLITS, "held-out"))
        raise ManifestValidationError(f"Unknown split {value!r}; expected one of: {expected}.") from None


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_template(template: dict[str, Any], schema: dict[str, Any], label: str) -> None:
    errors = sorted(Draft202012Validator(schema).iter_errors(template), key=lambda item: list(item.path))
    if not errors:
        return
    details = [f"{'/'.join(map(str, item.path)) or '<root>'}: {item.message}" for item in errors]
    raise SchemaValidationError(f"{label} failed template schema validation:\n" + "\n".join(details[:30]))


def validate_manifest(manifest: Any) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict):
        raise ManifestValidationError("Manifest root must be an object.")
    if manifest.get("schema_version") != "1.0.0":
        raise ManifestValidationError("Manifest schema_version must be '1.0.0'.")
    if manifest.get("checksum_algorithm") != "sha256":
        raise ManifestValidationError("Manifest checksum_algorithm must be 'sha256'.")
    for key in ("generator_script", "template_schema"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ManifestValidationError(f"Manifest {key} must be a non-empty string.")
    threshold = manifest.get("default_iou_threshold")
    if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise ManifestValidationError("Manifest default_iou_threshold must be greater than 0 and at most 1.")
    forms = manifest.get("forms")
    if not isinstance(forms, list) or not forms:
        raise ManifestValidationError("Manifest forms must be a non-empty array.")
    required = {
        "form_id",
        "form_family",
        "page_images",
        "annotation_source",
        "ground_truth_template",
        "ground_truth_sha256",
        "predicted_template_output",
        "split",
        "template_name",
        "template_code",
        "document_class",
    }
    form_ids: set[str] = set()
    family_versions: set[tuple[str, str]] = set()
    for index, form in enumerate(forms):
        if not isinstance(form, dict):
            raise ManifestValidationError(f"forms[{index}] must be an object.")
        missing = sorted(required - set(form))
        if missing:
            raise ManifestValidationError(f"forms[{index}] is missing: {missing}")
        form_id = form["form_id"]
        if not isinstance(form_id, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", form_id):
            raise ManifestValidationError(f"forms[{index}].form_id must be lowercase snake_case.")
        if form_id in form_ids:
            raise ManifestValidationError(f"Duplicate form_id: {form_id}")
        form_ids.add(form_id)
        if not isinstance(form["form_family"], str) or not form["form_family"].strip():
            raise ManifestValidationError(f"forms[{index}].form_family must be a non-empty string.")
        normalize_split(form["split"])
        pages = form["page_images"]
        if not isinstance(pages, list) or not pages or not all(isinstance(item, str) and item for item in pages):
            raise ManifestValidationError(f"forms[{index}].page_images must be a non-empty string array.")
        for key in (
            "annotation_source",
            "ground_truth_template",
            "predicted_template_output",
            "template_name",
            "template_code",
            "document_class",
        ):
            if not isinstance(form[key], str) or not form[key].strip():
                raise ManifestValidationError(f"forms[{index}].{key} must be a non-empty string.")
        checksum = form["ground_truth_sha256"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ManifestValidationError(f"forms[{index}].ground_truth_sha256 must be a lowercase SHA-256 digest.")
        version = form.get("version")
        if version is not None:
            if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
                raise ManifestValidationError(f"forms[{index}].version must be a semantic numeric version.")
            family_version = (form["form_family"], version)
            if family_version in family_versions:
                raise ManifestValidationError(
                    f"Duplicate form_family/version: {form['form_family']} {version}"
                )
            family_versions.add(family_version)
        number_of_pages = form.get("number_of_pages")
        if number_of_pages is not None and number_of_pages != len(pages):
            raise ManifestValidationError(
                f"forms[{index}].number_of_pages does not match page_images."
            )
        languages = form.get("languages")
        if languages is not None and (
            not isinstance(languages, list)
            or not languages
            or not all(isinstance(item, str) and item for item in languages)
            or len(languages) != len(set(languages))
        ):
            raise ManifestValidationError(f"forms[{index}].languages must be a non-empty unique string array.")
    return forms


def verify_checksum(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ChecksumMismatchError(f"Checksum mismatch for {path}: expected {expected}, found {actual}")
    return actual


def iou(first: list[float], second: list[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if intersection <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return intersection / max(1e-9, area_a + area_b - intersection)


def normalized_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def text_similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, normalized_text(first), normalized_text(second)).ratio()


def flatten(template: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for page in template["pages"]:
        for field in page["fields"]:
            records.append({"page_number": page["page_number"], **field})
    return records


def match_fields(
    predicted: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    threshold: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    candidates: list[tuple[float, int, int]] = []
    for prediction_index, prediction in enumerate(predicted):
        for truth_index, expected in enumerate(truth):
            if prediction["page_number"] != expected["page_number"]:
                continue
            overlap = iou(prediction["input_region"]["bbox"], expected["input_region"]["bbox"])
            if overlap >= threshold:
                candidates.append((overlap, prediction_index, truth_index))
    used_predictions: set[int] = set()
    used_truth: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for overlap, prediction_index, truth_index in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
        if prediction_index in used_predictions or truth_index in used_truth:
            continue
        used_predictions.add(prediction_index)
        used_truth.add(truth_index)
        matches.append((prediction_index, truth_index, overlap))
    unmatched_predictions = sorted(set(range(len(predicted))) - used_predictions)
    unmatched_truth = sorted(set(range(len(truth))) - used_truth)
    matches.sort(key=lambda item: (truth[item[1]]["page_number"], item[1], item[0]))
    return matches, unmatched_predictions, unmatched_truth


def ratio(numerator: int | float, denominator: int | float) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def field_summary(field: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "page_number": field["page_number"],
        "field_id": field["field_id"],
        "key": field["key"],
        "label": field["label"]["primary_text"],
        "field_type": field["field_type"],
        "semantic_class": field["label"]["semantic_class"],
        "region_id": field["input_region"]["region_id"],
        "region_type": field["input_region"]["region_type"],
        "relationship": field["relationship"]["type"],
        "bbox": field["input_region"]["bbox"],
    }


def evaluate_templates(
    prediction_template: dict[str, Any],
    truth_template: dict[str, Any],
    threshold: float = 0.5,
) -> dict[str, Any]:
    predicted = flatten(prediction_template)
    truth = flatten(truth_template)
    matches, unmatched_predictions, unmatched_truth = match_fields(predicted, truth, threshold)
    agreement_counts = Counter()
    match_records: list[dict[str, Any]] = []
    for prediction_index, truth_index, overlap in matches:
        prediction = predicted[prediction_index]
        expected = truth[truth_index]
        similarity = text_similarity(prediction["label"]["primary_text"], expected["label"]["primary_text"])
        agreements = {
            "region_type": prediction["input_region"]["region_type"] == expected["input_region"]["region_type"],
            "relationship": prediction["relationship"]["type"] == expected["relationship"]["type"],
            "field_type": prediction["field_type"] == expected["field_type"],
            "key": prediction["key"] == expected["key"],
            "semantic_class": prediction["label"]["semantic_class"] == expected["label"]["semantic_class"],
            "label_text": similarity >= 0.8,
        }
        agreement_counts.update(key for key, value in agreements.items() if value)
        match_records.append({
            "prediction_index": prediction_index,
            "truth_index": truth_index,
            "page_number": expected["page_number"],
            "iou": round(overlap, 6),
            "predicted_field_id": prediction["field_id"],
            "expected_field_id": expected["field_id"],
            "predicted_region_id": prediction["input_region"]["region_id"],
            "expected_region_id": expected["input_region"]["region_id"],
            "predicted_bbox": prediction["input_region"]["bbox"],
            "expected_bbox": expected["input_region"]["bbox"],
            "predicted_key": prediction["key"],
            "expected_key": expected["key"],
            "predicted_label": prediction["label"]["primary_text"],
            "expected_label": expected["label"]["primary_text"],
            "label_similarity": round(similarity, 6),
            "predicted_field_type": prediction["field_type"],
            "expected_field_type": expected["field_type"],
            "predicted_region_type": prediction["input_region"]["region_type"],
            "expected_region_type": expected["input_region"]["region_type"],
            "predicted_relationship": prediction["relationship"]["type"],
            "expected_relationship": expected["relationship"]["type"],
            "predicted_semantic_class": prediction["label"]["semantic_class"],
            "expected_semantic_class": expected["label"]["semantic_class"],
            "agreements": agreements,
        })
    matched_count = len(matches)
    metrics = {
        "predicted_field_count": len(predicted),
        "ground_truth_field_count": len(truth),
        "matched_field_count": matched_count,
        "region_precision": ratio(matched_count, len(predicted)),
        "region_recall": ratio(matched_count, len(truth)),
        "region_f1": ratio(2 * matched_count, len(predicted) + len(truth)),
        "mean_matched_iou": round(sum(item[2] for item in matches) / matched_count, 6) if matched_count else 0.0,
        "region_type_accuracy": ratio(agreement_counts["region_type"], matched_count),
        "relationship_accuracy": ratio(agreement_counts["relationship"], matched_count),
        "field_type_accuracy": ratio(agreement_counts["field_type"], matched_count),
        "key_exact_accuracy": ratio(agreement_counts["key"], matched_count),
        "semantic_class_accuracy": ratio(agreement_counts["semantic_class"], matched_count),
        "label_text_accuracy_at_0_8": ratio(agreement_counts["label_text"], matched_count),
    }
    return {
        "iou_threshold": threshold,
        "metrics": metrics,
        "agreement_counts": {key: agreement_counts[key] for key in AGREEMENT_KEYS},
        "matched_iou_sum": round(sum(item[2] for item in matches), 12),
        "matches": match_records,
        "unmatched_predictions": [field_summary(predicted[index], index) for index in unmatched_predictions],
        "missed_ground_truth": [field_summary(truth[index], index) for index in unmatched_truth],
    }


def aggregate_results(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = list(results)
    form_count = len(values)
    counts = {key: sum(item["metrics"][key] for item in values) for key in COUNT_METRICS}
    matched = counts["matched_field_count"]
    agreements = {key: sum(item["agreement_counts"][key] for item in values) for key in AGREEMENT_KEYS}
    iou_sum = sum(float(item["matched_iou_sum"]) for item in values)
    micro = {
        **counts,
        "region_precision": ratio(matched, counts["predicted_field_count"]),
        "region_recall": ratio(matched, counts["ground_truth_field_count"]),
        "region_f1": ratio(2 * matched, counts["predicted_field_count"] + counts["ground_truth_field_count"]),
        "mean_matched_iou": ratio(iou_sum, matched),
        "region_type_accuracy": ratio(agreements["region_type"], matched),
        "relationship_accuracy": ratio(agreements["relationship"], matched),
        "field_type_accuracy": ratio(agreements["field_type"], matched),
        "key_exact_accuracy": ratio(agreements["key"], matched),
        "semantic_class_accuracy": ratio(agreements["semantic_class"], matched),
        "label_text_accuracy_at_0_8": ratio(agreements["label_text"], matched),
    }
    macro = {
        "form_count": form_count,
        **{
            key: round(sum(item["metrics"][key] for item in values) / form_count, 6) if form_count else 0.0
            for key in RATE_METRICS
        },
    }
    return {"form_count": form_count, "micro": micro, "macro": macro}


def aggregate_by_family(form_results: list[dict[str, Any]]) -> dict[str, Any]:
    families: dict[str, list[dict[str, Any]]] = {}
    for item in form_results:
        families.setdefault(item["form_family"], []).append(item["evaluation"])
    return {family: aggregate_results(families[family]) for family in sorted(families)}


def _pixels(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    return (
        round(box[0] * width),
        round(box[1] * height),
        round(box[2] * width),
        round(box[3] * height),
    )


def _center(box: list[float], width: int, height: int) -> tuple[int, int]:
    x1, y1, x2, y2 = _pixels(box, width, height)
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def draw_diagnostic_overlays(
    prediction_template: dict[str, Any],
    truth_template: dict[str, Any],
    evaluation: dict[str, Any],
    page_image_paths: list[Path],
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predicted = flatten(prediction_template)
    truth = flatten(truth_template)
    match_by_prediction = {item["prediction_index"]: item for item in evaluation["matches"]}
    match_by_truth = {item["truth_index"]: item for item in evaluation["matches"]}
    false_predictions = {item["index"] for item in evaluation["unmatched_predictions"]}
    missed_truth = {item["index"] for item in evaluation["missed_ground_truth"]}
    outputs: list[Path] = []
    for page_number, image_path in enumerate(page_image_paths, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not load overlay page image: {image_path}")
        height, width = image.shape[:2]
        font_scale = max(0.32, min(0.55, width / 2500))
        for truth_index, field in enumerate(truth):
            if field["page_number"] != page_number:
                continue
            box = field["input_region"]["bbox"]
            x1, y1, x2, y2 = _pixels(box, width, height)
            color = (0, 0, 255) if truth_index in missed_truth else (255, 100, 0)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"GT:{field['input_region']['region_id']}"
            cv2.putText(image, label[:44], (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
        for prediction_index, field in enumerate(predicted):
            if field["page_number"] != page_number:
                continue
            box = field["input_region"]["bbox"]
            x1, y1, x2, y2 = _pixels(box, width, height)
            color = (180, 0, 180) if prediction_index in false_predictions else (30, 190, 30)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
            label = f"P:{field['input_region']['region_id']}"
            cv2.putText(image, label[:44], (x1, min(height - 4, y2 + 13)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
        for match in evaluation["matches"]:
            prediction = predicted[match["prediction_index"]]
            expected = truth[match["truth_index"]]
            if expected["page_number"] != page_number:
                continue
            predicted_center = _center(prediction["input_region"]["bbox"], width, height)
            truth_center = _center(expected["input_region"]["bbox"], width, height)
            cv2.line(image, truth_center, predicted_center, (0, 180, 255), 1, cv2.LINE_AA)
            midpoint = ((truth_center[0] + predicted_center[0]) // 2, (truth_center[1] + predicted_center[1]) // 2)
            cv2.putText(image, f"IoU {match['iou']:.3f}", midpoint, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 110, 220), 1, cv2.LINE_AA)
        legend = [
            ("GT matched", (255, 100, 0)),
            ("Prediction matched", (30, 190, 30)),
            ("False negative", (0, 0, 255)),
            ("False positive", (180, 0, 180)),
            ("Matched pair", (0, 180, 255)),
        ]
        legend_y = 20
        for text, color in legend:
            cv2.rectangle(image, (8, legend_y - 9), (18, legend_y + 1), color, -1)
            cv2.putText(image, text, (24, legend_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
            legend_y += 17
        output_path = output_dir / f"page_{page_number}_diagnostic.png"
        if not cv2.imwrite(str(output_path), image):
            raise OSError(f"Failed to write overlay: {output_path}")
        outputs.append(output_path)
    return outputs
