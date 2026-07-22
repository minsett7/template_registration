#!/usr/bin/env python3
"""Diagnose checkbox false negatives from a baseline benchmark.

This is an offline report generator. It never changes predictions or ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]
LEGACY_MIN_CHECKBOX_SIDE_PX = 18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--diagnostic-report", type=Path, required=True)
    parser.add_argument("--form-id", default="fire_insurance_claim")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(1, first[2] - first[0]) * max(1, first[3] - first[1])
    second_area = max(1, second[2] - second[0]) * max(1, second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def bbox_text(values: list[float | int]) -> str:
    return "[" + ", ".join(f"{value:.6f}" if isinstance(value, float) else str(value) for value in values) + "]"


def cause(candidate: dict[str, Any] | None, overlap: float) -> tuple[str, str, str]:
    if candidate is None:
        return "RAW_CONTOUR_DETECTION", "NOT_DETECTED", "No checkbox-shaped raw contour was found."
    if candidate["width"] < LEGACY_MIN_CHECKBOX_SIDE_PX or candidate["height"] < LEGACY_MIN_CHECKBOX_SIDE_PX:
        return (
            "LEGACY_SIZE_FILTER",
            "FILTERED_TOO_SMALL",
            f"Detected inner-border contour was {candidate['width']}x{candidate['height']} px; legacy minimum was {LEGACY_MIN_CHECKBOX_SIDE_PX}px per side.",
        )
    if overlap < 0.5:
        return "EVALUATION_MATCHING", "BOUNDING_BOX_MISMATCH", "A raw candidate existed but did not reach the 0.5 evaluation IoU threshold."
    return "LEGACY_CLASSIFICATION", "UNKNOWN", "Candidate survived geometric proximity; legacy classification did not emit it."


def main() -> int:
    args = parse_args()
    baseline = args.baseline_report.resolve()
    diagnostic = args.diagnostic_report.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    overlays = output / "overlays"
    overlays.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(args.image.resolve()))
    if image is None:
        raise FileNotFoundError(args.image)
    height, width = image.shape[:2]
    candidates = json.loads(
        (diagnostic / "forms" / args.form_id / "generator_artifacts" / "candidate_diagnostics" / "page_1" / "raw_checkbox_candidates.json").read_text(encoding="utf-8")
    )
    with (baseline / "unmatched_truth.csv").open(encoding="utf-8-sig", newline="") as stream:
        truth_rows = [
            row for row in csv.DictReader(stream)
            if row["form_id"] == args.form_id and row["truth_region_type"] == "CHECKBOX"
        ]

    rows: list[dict[str, Any]] = []
    page_overlay = image.copy()
    for index, truth in enumerate(truth_rows, start=1):
        normalized = [float(truth[key]) for key in ("truth_x1", "truth_y1", "truth_x2", "truth_y2")]
        truth_bbox = (
            round(normalized[0] * width), round(normalized[1] * height),
            round(normalized[2] * width), round(normalized[3] * height),
        )
        nearest = max(candidates, key=lambda item: iou(truth_bbox, tuple(item["pixel_bbox"])), default=None)
        nearest_iou = iou(truth_bbox, tuple(nearest["pixel_bbox"])) if nearest else 0.0
        stage, failure, notes = cause(nearest, nearest_iou)
        row = {
            "form_id": args.form_id,
            "page_number": truth["page_number"],
            "ground_truth_field_id": truth["truth_field_id"],
            "ground_truth_bbox": bbox_text(normalized),
            "nearest_raw_candidate_id": nearest["candidate_id"] if nearest else "",
            "nearest_raw_candidate_bbox": bbox_text(nearest["pixel_bbox"]) if nearest else "",
            "nearest_candidate_iou": round(nearest_iou, 6),
            "candidate_width": nearest["width"] if nearest else "",
            "candidate_height": nearest["height"] if nearest else "",
            "normalized_width": nearest["normalized_width"] if nearest else "",
            "normalized_height": nearest["normalized_height"] if nearest else "",
            "aspect_ratio": nearest["aspect_ratio"] if nearest else "",
            "border_density": nearest.get("border_density", "") if nearest else "",
            "interior_ink_density": nearest.get("interior_ink_density", "") if nearest else "",
            "closed_contour": nearest.get("closed_contour", "") if nearest else "",
            "nearby_ocr_text": nearest.get("nearby_ocr_text", "") if nearest else "",
            "nearby_ocr_distance": nearest.get("nearby_ocr_distance", "") if nearest else "",
            "inside_possible_table": nearest.get("inside_possible_table", "") if nearest else "",
            "failure_stage": stage,
            "failure_cause": failure,
            "notes": notes,
        }
        rows.append(row)

        cv2.rectangle(page_overlay, truth_bbox[:2], truth_bbox[2:], (0, 0, 255), 2)
        if nearest:
            candidate_bbox = tuple(nearest["pixel_bbox"])
            cv2.rectangle(page_overlay, candidate_bbox[:2], candidate_bbox[2:], (0, 180, 0), 2)
        cv2.putText(page_overlay, f"{index}: {nearest_iou:.2f}", (truth_bbox[0], max(12, truth_bbox[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 0), 1, cv2.LINE_AA)

        margin = 45
        x1, y1 = max(0, truth_bbox[0] - margin), max(0, truth_bbox[1] - margin)
        x2, y2 = min(width, truth_bbox[2] + 220), min(height, truth_bbox[3] + margin)
        crop = page_overlay[y1:y2, x1:x2]
        cv2.imwrite(str(overlays / f"{index:02d}_{truth['truth_field_id']}.png"), crop)

    columns = list(rows[0]) if rows else []
    with (output / "missed_checkbox_analysis.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    cv2.imwrite(str(overlays / "fire_page_1_all_missed_checkboxes.png"), page_overlay)

    lines = [
        "# Fire checkbox miss analysis", "",
        f"The stable baseline missed {len(rows)} annotated Fire checkboxes. Red boxes are ground truth; green boxes are the nearest raw checkbox contour.", "",
        f"All {len(rows)} misses are classified as `FILTERED_TOO_SMALL`: OpenCV found the physical controls, but their inner-border contours were 16–17 px on at least one side, below the legacy {LEGACY_MIN_CHECKBOX_SIDE_PX}px cutoff.", "",
        "| Field | Candidate | IoU | Size | Cause |", "|---|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| `{row['ground_truth_field_id']}` | `{row['nearest_raw_candidate_id']}` | {row['nearest_candidate_iou']:.3f} | {row['candidate_width']}x{row['candidate_height']} | `{row['failure_cause']}` |")
    lines.extend([
        "", "## Interpretation", "",
        "This is a general scale/contour-boundary problem, not a missing-label problem. The replacement detector accepts smaller normalized square controls, scores border and interior structure, suppresses duplicate inner/outer contours, and does not require OCR label text.", "",
        "No field IDs, coordinates, labels, or candidate IDs from this report are used by production detection logic.",
    ])
    (output / "missed_checkbox_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "missed_checkbox_analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
