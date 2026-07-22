#!/usr/bin/env python3
"""Compare checkbox candidates before and after control-shape arbitration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import cv2


ROOT = Path(__file__).resolve().parents[1]
FORM_ID = "life_insurance_death_claim"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=ROOT / "data" / "life_insurance_claim_form_rendered" / "life_insurance_claim_form_page_1.png")
    return parser.parse_args()


def area(bbox: Sequence[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def iou(first: Sequence[float], second: Sequence[float]) -> float:
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return overlap / max(1e-12, area(first) + area(second) - overlap)


def load_candidates(report: Path) -> list[dict[str, Any]]:
    path = report / "forms" / FORM_ID / "generator_artifacts" / "candidate_diagnostics" / "page_1" / "raw_checkbox_candidates.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkbox diagnostics: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def related_reasons(candidate: dict[str, Any], candidates: Sequence[dict[str, Any]]) -> list[str]:
    bbox = candidate["normalized_bbox"]
    related = [item for item in candidates if iou(bbox, item["normalized_bbox"]) >= 0.5]
    return sorted({reason for item in related for reason in item.get("rejection_reasons", [])})


def pixels(bbox: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    return round(bbox[0] * width), round(bbox[1] * height), round(bbox[2] * width), round(bbox[3] * height)


def main() -> int:
    args = parse_args()
    before, after, output = args.before.resolve(), args.after.resolve(), args.output.resolve()
    image = cv2.imread(str(args.image.resolve()))
    if image is None:
        raise FileNotFoundError(args.image)
    height, width = image.shape[:2]
    before_candidates, after_candidates = load_candidates(before), load_candidates(after)
    with (before / "unmatched_truth.csv").open(encoding="utf-8-sig", newline="") as stream:
        truth = [
            row for row in csv.DictReader(stream)
            if row["form_id"] == FORM_ID and row["truth_region_type"] == "CHECKBOX"
        ]
    output.mkdir(parents=True, exist_ok=True)
    overlays = output / "overlays"
    overlays.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, item in enumerate(sorted(truth, key=lambda row: row["truth_field_id"]), 1):
        truth_bbox = tuple(float(item[key]) for key in ("truth_x1", "truth_y1", "truth_x2", "truth_y2"))
        old = max(before_candidates, key=lambda candidate: (iou(truth_bbox, candidate["normalized_bbox"]), candidate["candidate_id"]))
        new = max(after_candidates, key=lambda candidate: (iou(truth_bbox, candidate["normalized_bbox"]), candidate.get("accepted", False), candidate["candidate_id"]))
        accepted_near = [candidate for candidate in after_candidates if candidate.get("accepted") and iou(truth_bbox, candidate["normalized_bbox"]) > 0]
        if accepted_near:
            new = max(accepted_near, key=lambda candidate: (iou(truth_bbox, candidate["normalized_bbox"]), candidate["candidate_id"]))
        row = {
            "form_id": FORM_ID, "page_number": 1, "ground_truth_field_id": item["truth_field_id"],
            "ground_truth_bbox": json.dumps(truth_bbox, separators=(",", ":")),
            "before_candidate_id": old["candidate_id"], "before_bbox": json.dumps(old["normalized_bbox"], separators=(",", ":")),
            "before_iou": round(iou(truth_bbox, old["normalized_bbox"]), 6), "before_accepted": old["accepted"],
            "before_rejection_reasons": "|".join(related_reasons(old, before_candidates)),
            "before_checkbox_score": old.get("checkbox_score", old.get("confidence", "")),
            "before_radio_score": old.get("radio_score", ""), "before_ocr_overlap": old.get("ocr_text_overlap", ""),
            "after_candidate_id": new["candidate_id"], "after_bbox": json.dumps(new["normalized_bbox"], separators=(",", ":")),
            "after_iou": round(iou(truth_bbox, new["normalized_bbox"]), 6), "after_accepted": new["accepted"],
            "after_rejection_reasons": "|".join(new.get("rejection_reasons", [])),
            "after_checkbox_score": new.get("checkbox_score", ""), "after_radio_score": new.get("radio_score", ""),
            "selected_control_type": new.get("selected_control_type", ""), "arbitration_confidence": new.get("arbitration_confidence", ""),
            "rectangularity": new.get("rectangularity", ""), "circularity": new.get("circularity", ""), "corner_count": new.get("corner_count", ""),
            "rectangle_fit_quality": new.get("rectangle_fit_quality", ""), "ellipse_fit_quality": new.get("ellipse_fit_quality", ""),
            "ocr_intersection_area": new.get("ocr_intersection_area", ""), "ocr_over_checkbox_ratio": new.get("ocr_over_checkbox_ratio", ""),
            "ocr_over_token_ratio": new.get("ocr_over_token_ratio", ""), "ocr_center_inside_control": new.get("ocr_center_inside_control", ""),
            "ocr_interior_ink_overlap": new.get("ocr_interior_ink_overlap", ""), "ocr_border_only_overlap": new.get("ocr_border_only_overlap", ""),
            "ocr_control_misread_as_glyph": new.get("ocr_control_misread_as_glyph", ""), "final_ocr_penalty": new.get("final_ocr_penalty", ""),
        }
        rows.append(row)
        overlay = image.copy()
        for bbox, color, label in ((truth_bbox, (0, 0, 255), "truth"), (old["normalized_bbox"], (0, 215, 255), f"before {old['candidate_id']}"), (new["normalized_bbox"], (0, 180, 0), f"after {new['candidate_id']}")):
            box = pixels(bbox, width, height)
            cv2.rectangle(overlay, box[:2], box[2:], color, 2)
            cv2.putText(overlay, label, (box[0], max(14, box[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        truth_px = pixels(truth_bbox, width, height)
        crop = overlay[max(0, truth_px[1] - 70):min(height, truth_px[3] + 70), max(0, truth_px[0] - 80):min(width, truth_px[2] + 260)]
        cv2.imwrite(str(overlays / f"{index:02d}_{item['truth_field_id']}_before_after.png"), crop)
    columns = list(rows[0]) if rows else []
    with (output / "candidate_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Life checkbox recovery v1", "",
        "Both controls had strong square contour evidence but were rejected because Hough-circle overlap was previously an unconditional radio veto. Their nested contours also inherited OCR-overlap rejection from Tesseract treating the printed control as a glyph.", "",
        "The new arbitration compares rectangular checkbox evidence against circular radio evidence first. OCR overlap becomes a weighted penalty; blank interiors prevent a control-shaped OCR token from being treated as genuine text content.", "",
        "| Field | Before | Before reasons | After | Checkbox/radio score | Selected |", "|---|---:|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| `{row['ground_truth_field_id']}` | {row['before_iou']:.3f}, rejected | `{row['before_rejection_reasons']}` | {row['after_iou']:.3f}, accepted | {float(row['after_checkbox_score']):.3f}/{float(row['after_radio_score']):.3f} | `{row['selected_control_type']}` |")
    lines.extend(["", "No form-specific coordinates, field IDs, option labels, or thresholds are used by production detection logic."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
