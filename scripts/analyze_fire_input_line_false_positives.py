#!/usr/bin/env python3
"""Create the audited detector_v2 Fire INPUT_LINE false-positive report."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FORM_ID = "fire_insurance_claim"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "reports" / "detector_v2_dev")
    parser.add_argument("--after", type=Path, default=ROOT / "reports" / "detector_v2_1_dev")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "fire_input_line_analysis_v1")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def removals_by_field(after: Path) -> dict[str, dict[str, Any]]:
    analysis_path = after / "forms" / FORM_ID / "generator_artifacts" / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    return {
        item["field_id"]: {"page_number": page["page_number"], **item}
        for page in analysis["pages"]
        for item in page.get("input_line_rejections", [])
    }


def diagnostic_note(cause: str) -> str:
    return {
        "TABLE_CELL_BORDER": "Blank closed cell is contained by a repeated multi-row, multi-column POSSIBLE_TABLE grid.",
        "TABLE_ROW": "Hough-derived line lies in the structural table/header envelope and is not an ordinary input field.",
        "TEXT_BASELINE": "Emitted region contains OCR text and represents printed text/baseline geometry rather than blank input space.",
        "INCORRECT_BOUNDING_BOX": "Emitted region has inverted or non-positive geometry and cannot represent a valid input line.",
    }.get(cause, "No confirmed general cause was available.")


def main() -> int:
    args = parse_args()
    before, after, output = args.before.resolve(), args.after.resolve(), args.output.resolve()
    old_false_positives = [
        row
        for row in read_csv(before / "false_positive_predictions.csv")
        if row["form_id"] == FORM_ID and row["prediction_region_type"] == "INPUT_LINE"
    ]
    if len(old_false_positives) != 8:
        raise ValueError(f"Expected eight detector_v2 Fire INPUT_LINE false positives, found {len(old_false_positives)}.")
    removals = removals_by_field(after)
    rows: list[dict[str, Any]] = []
    for old in sorted(old_false_positives, key=lambda item: (int(item["page_number"]), item["prediction_field_id"])):
        field_id = old["prediction_field_id"]
        removed = removals.get(field_id)
        if removed is None:
            cause = "UNKNOWN"
            removed = {
                "candidate_id": "",
                "source_detector": "",
                "pixel_bbox": [],
                "normalized_bbox": [old[f"prediction_{axis}"] for axis in ("x1", "y1", "x2", "y2")],
                "normalized_width": "",
                "normalized_height": "",
                "line_thickness": "",
                "vertical_intersection_count": "",
                "horizontal_intersection_count": "",
                "nearby_parallel_line_count": "",
                "nearest_ocr_text": "",
                "nearest_ocr_distance": "",
                "inside_possible_table": "",
                "inside_section_container": "",
                "column_id": "",
                "duplicate_of_candidate_id": "",
                "rejection_reasons": [],
                "new_detector_status": "accepted",
            }
        else:
            cause = str(removed["assigned_cause"])
        rows.append({
            "form_id": FORM_ID,
            "page_number": int(old["page_number"]),
            "field_id": field_id,
            "candidate_id": removed["candidate_id"],
            "pixel_bbox": json.dumps(removed["pixel_bbox"], separators=(",", ":")),
            "normalized_bbox": json.dumps(removed["normalized_bbox"], separators=(",", ":")),
            "predicted_region_type": "INPUT_LINE",
            "assigned_cause": cause,
            "source_detector": removed["source_detector"],
            "normalized_width": removed["normalized_width"],
            "normalized_height": removed["normalized_height"],
            "line_thickness": removed["line_thickness"],
            "vertical_intersection_count": removed["vertical_intersection_count"],
            "horizontal_intersection_count": removed["horizontal_intersection_count"],
            "nearby_parallel_line_count": removed["nearby_parallel_line_count"],
            "nearest_ocr_text": removed["nearest_ocr_text"],
            "nearest_ocr_distance": removed["nearest_ocr_distance"],
            "inside_possible_table": removed["inside_possible_table"],
            "inside_section_container": removed["inside_section_container"],
            "column_id": removed["column_id"],
            "duplicate_of_candidate_id": removed["duplicate_of_candidate_id"],
            "previous_detector_v2_status": "accepted_false_positive",
            "new_detector_status": removed["new_detector_status"],
            "rejection_reasons": "|".join(removed["rejection_reasons"]),
            "diagnostic_notes": diagnostic_note(cause),
        })

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "fire_input_line_false_positive_analysis.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(str(row["assigned_cause"]) for row in rows)
    json_path = output / "fire_input_line_false_positive_analysis.json"
    json_path.write_text(json.dumps({"form_id": FORM_ID, "total": len(rows), "cause_counts": dict(sorted(counts.items())), "items": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Fire INPUT_LINE false-positive analysis", "",
        "This report classifies the eight unmatched `INPUT_LINE` predictions from `reports/detector_v2_dev` using candidate geometry, structural containment, OCR proximity and the detector_v2_1 removal audit.", "",
        "## Cause summary", "",
        "| Cause | Count |", "|---|---:|",
    ]
    lines.extend(f"| `{cause}` | {count} |" for cause, count in sorted(counts.items()))
    lines.extend(["", "## Individual classifications", "", "| Page | Field | Candidate | Cause | Rejection | Notes |", "|---:|---|---|---|---|---|"])
    for row in rows:
        lines.append(
            f"| {row['page_number']} | `{row['field_id']}` | `{row['candidate_id']}` | `{row['assigned_cause']}` | "
            f"`{row['rejection_reasons']}` | {row['diagnostic_notes']} |"
        )
    lines.extend([
        "", "No candidate ID, field ID, label text or Fire-specific coordinate is used by the production filtering rules. IDs appear only in this diagnostic report.",
    ])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
