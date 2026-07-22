#!/usr/bin/env python3
"""Compare one automatic template draft with reviewed ground truth."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from evaluation_core import (
    draw_diagnostic_overlays,
    evaluate_templates,
    field_summary as _field_summary,
    flatten,
    iou,
    match_fields,
    normalized_text,
    read_json,
    text_similarity,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate automatic template registration.")
    parser.add_argument("--prediction", type=Path, default=ROOT / "examples" / "vehicle_damage_claim_auto_draft.json")
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "examples" / "vehicle_damage_claim_template.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "automatic_registration" / "evaluation.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "artifacts" / "automatic_registration" / "evaluation.md")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def field_summary(field: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible summary helper."""
    value = _field_summary(field, -1)
    value.pop("index", None)
    return value


def write_markdown(path: Path, metrics: dict[str, Any], report: dict[str, Any]) -> None:
    lines = [
        "# Automatic registration baseline evaluation",
        "",
        f"IoU matching threshold: `{report['iou_threshold']}`",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for key, value in metrics.items():
        formatted = str(value)
        if "count" not in key and key != "mean_matched_iou":
            formatted = f"{value:.2%}"
        elif key == "mean_matched_iou":
            formatted = f"{value:.4f}"
        lines.append(f"| `{key}` | {formatted} |")
    lines.extend(["", "## Missed ground-truth fields", ""])
    if report["missed_ground_truth"]:
        lines.extend(f"- Page {item['page_number']}: `{item['key']}`" for item in report["missed_ground_truth"])
    else:
        lines.append("None.")
    lines.extend(["", "## False-positive predicted fields", ""])
    if report["unmatched_predictions"]:
        lines.extend(f"- Page {item['page_number']}: `{item['key']}`" for item in report["unmatched_predictions"])
    else:
        lines.append("None.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    prediction_template = read_json(args.prediction)
    truth_template = read_json(args.ground_truth)
    evaluation = evaluate_templates(prediction_template, truth_template, args.iou_threshold)
    report = {
        "prediction": str(args.prediction.resolve()),
        "ground_truth": str(args.ground_truth.resolve()),
        **evaluation,
    }
    write_json(args.output, report)
    write_markdown(args.markdown, evaluation["metrics"], evaluation)

    page_images = [args.data_dir / page["source_file"] for page in truth_template["pages"]]
    overlay_dir = args.output.parent / "comparison_overlays"
    outputs = draw_diagnostic_overlays(prediction_template, truth_template, evaluation, page_images, overlay_dir)
    for page_number, output in enumerate(outputs, start=1):
        shutil.copyfile(output, overlay_dir / f"page_{page_number}_comparison.png")

    metrics = evaluation["metrics"]
    print(f"Matched fields: {metrics['matched_field_count']}/{metrics['ground_truth_field_count']}")
    print(f"Region precision/recall/F1: {metrics['region_precision']:.3f} / {metrics['region_recall']:.3f} / {metrics['region_f1']:.3f}")
    print(f"Mean matched IoU: {metrics['mean_matched_iou']:.3f}")
    print(f"Relationship accuracy: {metrics['relationship_accuracy']:.3f}")
    print(f"Field type accuracy: {metrics['field_type_accuracy']:.3f}")
    print(f"Exact key accuracy: {metrics['key_exact_accuracy']:.3f}")
    print(f"Report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
