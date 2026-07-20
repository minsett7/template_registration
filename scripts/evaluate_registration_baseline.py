#!/usr/bin/env python3
"""Compare an automatic template draft with a reviewed ground-truth template."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate automatic template registration.")
    parser.add_argument(
        "--prediction",
        type=Path,
        default=ROOT / "examples" / "vehicle_damage_claim_auto_draft.json",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=ROOT / "examples" / "vehicle_damage_claim_template.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "automatic_registration" / "evaluation.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=ROOT / "artifacts" / "automatic_registration" / "evaluation.md",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data"
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def iou(first: list[float], second: list[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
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
    for overlap, prediction_index, truth_index in sorted(candidates, reverse=True):
        if prediction_index in used_predictions or truth_index in used_truth:
            continue
        used_predictions.add(prediction_index)
        used_truth.add(truth_index)
        matches.append((prediction_index, truth_index, overlap))
    unmatched_predictions = sorted(set(range(len(predicted))) - used_predictions)
    unmatched_truth = sorted(set(range(len(truth))) - used_truth)
    return matches, unmatched_predictions, unmatched_truth


def ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def field_summary(field: dict[str, Any]) -> dict[str, Any]:
    return {
        "page_number": field["page_number"],
        "key": field["key"],
        "label": field["label"]["primary_text"],
        "field_type": field["field_type"],
        "region_type": field["input_region"]["region_type"],
        "bbox": field["input_region"]["bbox"],
    }


def draw_comparison(
    prediction_template: dict[str, Any],
    truth_template: dict[str, Any],
    matches: list[tuple[int, int, float]],
    predicted: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    unmatched_predictions: list[int],
    unmatched_truth: list[int],
    data_dir: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    matched_prediction_indexes = {item[0] for item in matches}
    matched_truth_indexes = {item[1] for item in matches}
    for page in truth_template["pages"]:
        page_number = page["page_number"]
        image = cv2.imread(str(data_dir / page["source_file"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]

        def pixels(box: list[float]) -> tuple[int, int, int, int]:
            return (
                round(box[0] * width),
                round(box[1] * height),
                round(box[2] * width),
                round(box[3] * height),
            )

        for index, field in enumerate(truth):
            if field["page_number"] != page_number:
                continue
            x1, y1, x2, y2 = pixels(field["input_region"]["bbox"])
            color = (255, 100, 0) if index in matched_truth_indexes else (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        for index, field in enumerate(predicted):
            if field["page_number"] != page_number:
                continue
            x1, y1, x2, y2 = pixels(field["input_region"]["bbox"])
            color = (30, 190, 30) if index in matched_prediction_indexes else (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
            cv2.putText(
                image,
                field["key"][:30],
                (x1, max(12, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                color,
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(output_dir / f"page_{page_number}_comparison.png"), image)


def main() -> int:
    args = parse_args()
    prediction_template = json.loads(args.prediction.read_text(encoding="utf-8"))
    truth_template = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    predicted = flatten(prediction_template)
    truth = flatten(truth_template)
    matches, unmatched_predictions, unmatched_truth = match_fields(
        predicted, truth, args.iou_threshold
    )

    match_records: list[dict[str, Any]] = []
    agreement_counts = Counter()
    for prediction_index, truth_index, overlap in matches:
        prediction = predicted[prediction_index]
        expected = truth[truth_index]
        similarity = text_similarity(
            prediction["label"]["primary_text"], expected["label"]["primary_text"]
        )
        agreements = {
            "region_type": prediction["input_region"]["region_type"]
            == expected["input_region"]["region_type"],
            "relationship": prediction["relationship"]["type"]
            == expected["relationship"]["type"],
            "field_type": prediction["field_type"] == expected["field_type"],
            "key": prediction["key"] == expected["key"],
            "semantic_class": prediction["label"]["semantic_class"]
            == expected["label"]["semantic_class"],
            "label_text": similarity >= 0.8,
        }
        agreement_counts.update(key for key, value in agreements.items() if value)
        match_records.append(
            {
                "page_number": prediction["page_number"],
                "iou": round(overlap, 6),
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
                "agreements": agreements,
            }
        )

    matched_count = len(matches)
    metrics = {
        "predicted_field_count": len(predicted),
        "ground_truth_field_count": len(truth),
        "matched_field_count": matched_count,
        "region_precision": ratio(matched_count, len(predicted)),
        "region_recall": ratio(matched_count, len(truth)),
        "region_f1": ratio(2 * matched_count, len(predicted) + len(truth)),
        "mean_matched_iou": round(
            sum(item[2] for item in matches) / matched_count, 6
        )
        if matched_count
        else 0.0,
        "region_type_accuracy": ratio(agreement_counts["region_type"], matched_count),
        "relationship_accuracy": ratio(agreement_counts["relationship"], matched_count),
        "field_type_accuracy": ratio(agreement_counts["field_type"], matched_count),
        "key_exact_accuracy": ratio(agreement_counts["key"], matched_count),
        "semantic_class_accuracy": ratio(agreement_counts["semantic_class"], matched_count),
        "label_text_accuracy_at_0_8": ratio(agreement_counts["label_text"], matched_count),
    }
    report = {
        "prediction": str(args.prediction.resolve()),
        "ground_truth": str(args.ground_truth.resolve()),
        "iou_threshold": args.iou_threshold,
        "metrics": metrics,
        "matches": sorted(match_records, key=lambda item: (item["page_number"], item["expected_key"])),
        "unmatched_predictions": [field_summary(predicted[index]) for index in unmatched_predictions],
        "missed_ground_truth": [field_summary(truth[index]) for index in unmatched_truth],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    markdown_lines = [
        "# Automatic registration baseline evaluation",
        "",
        f"IoU matching threshold: `{args.iou_threshold}`",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for key, value in metrics.items():
        formatted = f"{value:.2%}" if "count" not in key and key != "mean_matched_iou" else str(value)
        if key == "mean_matched_iou":
            formatted = f"{value:.4f}"
        markdown_lines.append(f"| `{key}` | {formatted} |")
    markdown_lines.extend(["", "## Missed ground-truth fields", ""])
    if unmatched_truth:
        markdown_lines.extend(
            f"- Page {truth[index]['page_number']}: `{truth[index]['key']}`"
            for index in unmatched_truth
        )
    else:
        markdown_lines.append("None.")
    markdown_lines.extend(["", "## False-positive predicted fields", ""])
    if unmatched_predictions:
        markdown_lines.extend(
            f"- Page {predicted[index]['page_number']}: `{predicted[index]['key']}`"
            for index in unmatched_predictions
        )
    else:
        markdown_lines.append("None.")
    args.markdown.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

    draw_comparison(
        prediction_template,
        truth_template,
        matches,
        predicted,
        truth,
        unmatched_predictions,
        unmatched_truth,
        args.data_dir,
        args.output.parent / "comparison_overlays",
    )

    print(f"Matched fields: {matched_count}/{len(truth)}")
    print(f"Region precision/recall/F1: {metrics['region_precision']:.3f} / {metrics['region_recall']:.3f} / {metrics['region_f1']:.3f}")
    print(f"Mean matched IoU: {metrics['mean_matched_iou']:.3f}")
    print(f"Relationship accuracy: {metrics['relationship_accuracy']:.3f}")
    print(f"Field type accuracy: {metrics['field_type_accuracy']:.3f}")
    print(f"Exact key accuracy: {metrics['key_exact_accuracy']:.3f}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
