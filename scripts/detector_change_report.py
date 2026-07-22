#!/usr/bin/env python3
"""Compare a detector run with a previous benchmark and summarize diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_IDS = (
    "vehicle_damage_claim",
    "fire_insurance_claim",
    "life_insurance_death_claim",
)
REGION_TYPES = ("INPUT_LINE", "MULTILINE_BOX")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "reports" / "initial_five_form")
    parser.add_argument("--after", type=Path, default=ROOT / "reports" / "detector_v2_dev")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metric_rows(report: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for row in read_csv(report / "per_form.csv"):
        if row["form_id"] in DEVELOPMENT_IDS:
            rows[row["form_id"]] = {
                key: float(row[key])
                for key in ("region_precision", "region_recall", "region_f1", "mean_matched_iou")
            }
    return rows


def type_metrics(report: Path, region_type: str) -> dict[str, dict[str, int]]:
    counts = {form_id: Counter(tp=0, fp=0, fn=0) for form_id in DEVELOPMENT_IDS}
    for row in read_csv(report / "per_field.csv"):
        form_id = row["form_id"]
        if form_id not in counts:
            continue
        status = row["status"]
        truth_type = row.get("truth_region_type", "")
        prediction_type = row.get("prediction_region_type", "")
        if status == "matched":
            if truth_type == region_type:
                counts[form_id]["tp"] += 1
        elif status == "false_negative" and truth_type == region_type:
            counts[form_id]["fn"] += 1
        elif status == "false_positive" and prediction_type == region_type:
            counts[form_id]["fp"] += 1
    return {form_id: dict(value) for form_id, value in counts.items()}


def candidate_diagnostics(report: Path) -> dict[str, Any]:
    reasons: Counter[str] = Counter()
    oversized = 0
    cross_column = 0
    structural = Counter()
    for form_id in DEVELOPMENT_IDS:
        root = report / "forms" / form_id / "generator_artifacts" / "candidate_diagnostics"
        for path in sorted(root.glob("page_*/rejected_candidates.json")):
            candidates = json.loads(path.read_text(encoding="utf-8"))
            for item in candidates:
                reasons.update(item["rejection_reasons"])
                if item["normalized_width"] >= 0.55 or item["normalized_area"] >= 0.035:
                    oversized += 1
                if "crosses_column_boundary" in item["rejection_reasons"]:
                    cross_column += 1
                if item["predicted_region_type"] in {"POSSIBLE_TABLE", "SECTION_CONTAINER"}:
                    structural[item["predicted_region_type"]] += 1
    return {
        "oversized_candidate_definition": "normalized_width >= 0.55 or normalized_area >= 0.035",
        "oversized_candidate_count": oversized,
        "cross_column_candidate_count": cross_column,
        "structural_candidate_counts": dict(sorted(structural.items())),
        "rejection_reason_counts": dict(sorted(reasons.items())),
    }


def main() -> int:
    args = parse_args()
    before, after = args.before.resolve(), args.after.resolve()
    before_metrics, after_metrics = metric_rows(before), metric_rows(after)
    forms = []
    for form_id in DEVELOPMENT_IDS:
        old, new = before_metrics[form_id], after_metrics[form_id]
        forms.append({
            "form_id": form_id,
            "before": old,
            "after": new,
            "delta": {key: round(new[key] - old[key], 6) for key in old},
        })
    type_comparison = {}
    for region_type in REGION_TYPES:
        old, new = type_metrics(before, region_type), type_metrics(after, region_type)
        type_comparison[region_type] = {
            form_id: {
                "before": old[form_id],
                "after": new[form_id],
                "delta": {key: new[form_id][key] - old[form_id][key] for key in ("tp", "fp", "fn")},
            }
            for form_id in DEVELOPMENT_IDS
        }
    vehicle = next(item for item in forms if item["form_id"] == "vehicle_damage_claim")
    result = {
        "schema_version": "1.0.0",
        "before_report": str(before),
        "after_report": str(after),
        "forms": forms,
        "region_type_detection": type_comparison,
        "candidate_diagnostics": candidate_diagnostics(after),
        "vehicle_regression": {
            "f1_delta": vehicle["delta"]["region_f1"],
            "mean_iou_delta": vehicle["delta"]["mean_matched_iou"],
            "f1_below_0_95": vehicle["after"]["region_f1"] < 0.95,
        },
        "notes": [
            "Candidate-stage counts are unavailable for the v1 run because v1 did not emit candidate diagnostics.",
            "Type TP is a geometry-matched truth region of that type; FP and FN are unmatched predictions and unmatched truth respectively.",
        ],
    }
    (after / "detector_change_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# detector_v2 development change report", "",
        "## Per-form region metrics", "",
        "| Form | F1 before | F1 after | Delta | Precision before/after | Recall before/after | IoU before/after |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in forms:
        old, new = item["before"], item["after"]
        lines.append(
            f"| `{item['form_id']}` | {old['region_f1']:.4f} | {new['region_f1']:.4f} | {item['delta']['region_f1']:+.4f} | "
            f"{old['region_precision']:.4f} / {new['region_precision']:.4f} | {old['region_recall']:.4f} / {new['region_recall']:.4f} | "
            f"{old['mean_matched_iou']:.4f} / {new['mean_matched_iou']:.4f} |"
        )
    for region_type in REGION_TYPES:
        lines.extend(["", f"## {region_type} detection", "", "| Form | Before TP/FP/FN | After TP/FP/FN |", "|---|---:|---:|"])
        for form_id in DEVELOPMENT_IDS:
            item = type_comparison[region_type][form_id]
            old, new = item["before"], item["after"]
            lines.append(f"| `{form_id}` | {old['tp']}/{old['fp']}/{old['fn']} | {new['tp']}/{new['fp']}/{new['fn']} |")
    diagnostics = result["candidate_diagnostics"]
    lines.extend([
        "", "## Candidate diagnostics", "",
        f"- Oversized candidates: {diagnostics['oversized_candidate_count']}",
        f"- Cross-column candidates: {diagnostics['cross_column_candidate_count']}",
        f"- Structural candidates: `{json.dumps(diagnostics['structural_candidate_counts'], sort_keys=True)}`", "",
        "Rejection reasons:", "",
    ])
    lines.extend(f"- `{key}`: {value}" for key, value in diagnostics["rejection_reason_counts"].items())
    lines.extend([
        "", "## Vehicle regression", "",
        f"- F1 delta: {result['vehicle_regression']['f1_delta']:+.6f}",
        f"- Mean IoU delta: {result['vehicle_regression']['mean_iou_delta']:+.6f}",
        f"- F1 below 0.95: {result['vehicle_regression']['f1_below_0_95']}", "",
        "The v1 run has no candidate-stage diagnostics, so structural and rejection counts are after-only.",
    ])
    (after / "detector_change_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(after / "detector_change_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
