#!/usr/bin/env python3
"""Evaluate layout and hybrid table-cell predictions against COCO ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_MAPS = ROOT / "evaluation_page_maps.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare document_pipeline_output.json with registered COCO "
            "ground truth at IoU 0.50 and 0.75."
        )
    )
    parser.add_argument("pipeline_output", type=Path)
    parser.add_argument("--mapping-config", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--iou-thresholds",
        default="0.50,0.75",
        help="Comma-separated IoU thresholds (default: 0.50,0.75).",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_thresholds(value: str) -> list[float]:
    thresholds = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not thresholds or any(item <= 0 or item > 1 for item in thresholds):
        raise ValueError("IoU thresholds must be greater than 0 and at most 1.")
    return sorted(set(thresholds))


def resolve_registered_ground_truth(
    pipeline: dict[str, Any], mapping_path: Path
) -> tuple[Path, dict[str, str]]:
    mappings = load_json(mapping_path)
    document_id = pipeline["document_id"]
    if document_id not in mappings:
        raise KeyError(
            f"No ground-truth mapping for {document_id!r} in {mapping_path}."
        )
    entry = mappings[document_id]
    if entry.get("status") == "missing_ground_truth":
        raise RuntimeError(entry.get("notes", "Ground truth is not available."))
    annotation_path = Path(entry["annotation_file"])
    if not annotation_path.is_absolute():
        annotation_path = PROJECT_ROOT / annotation_path
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    page_map = {str(key): str(value) for key, value in entry["pages"].items()}
    return annotation_path.resolve(), page_map


def xywh_to_xyxy(bbox: Sequence[float], scale_x: float, scale_y: float) -> list[float]:
    x, y, width, height = [float(value) for value in bbox]
    return [
        x * scale_x,
        y * scale_y,
        (x + width) * scale_x,
        (y + height) * scale_y,
    ]


def load_ground_truth(
    coco_path: Path,
    page_map: dict[str, str],
    pipeline_pages: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, str]]:
    coco = load_json(coco_path)
    images_by_name = {str(item["file_name"]): item for item in coco["images"]}
    categories = {int(item["id"]): str(item["name"]) for item in coco["categories"]}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    page_by_id = {str(page["page_id"]): page for page in pipeline_pages}
    ground_truth: list[dict[str, Any]] = []
    selected_images = []
    for page_id, file_name in page_map.items():
        if page_id not in page_by_id:
            raise KeyError(f"Pipeline output has no page {page_id!r}.")
        if file_name not in images_by_name:
            raise KeyError(f"COCO annotations have no image {file_name!r}.")
        page = page_by_id[page_id]
        image = images_by_name[file_name]
        scale_x = float(page["width"]) / float(image["width"])
        scale_y = float(page["height"]) / float(image["height"])
        selected_images.append(
            {
                "page_id": page_id,
                "ground_truth_file_name": file_name,
                "ground_truth_image_id": int(image["id"]),
                "ground_truth_size": [int(image["width"]), int(image["height"])],
                "pipeline_size": [int(page["width"]), int(page["height"])],
                "coordinate_scale": [scale_x, scale_y],
            }
        )
        for annotation in annotations_by_image[int(image["id"])]:
            category_id = int(annotation["category_id"])
            ground_truth.append(
                {
                    "ground_truth_id": int(annotation["id"]),
                    "page_id": page_id,
                    "class_name": categories[category_id],
                    "category_id": category_id,
                    "bbox_px": xywh_to_xyxy(annotation["bbox"], scale_x, scale_y),
                    "read_order": annotation.get("read_order"),
                }
            )
    return ground_truth, selected_images, categories


def baseline_predictions(pages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    predictions = []
    for page in pages:
        for region in page["regions"]:
            predictions.append(
                {
                    "prediction_id": region["region_id"],
                    "page_id": page["page_id"],
                    "class_name": region["class_name"],
                    "confidence": float(region["confidence"]),
                    "bbox_px": [float(value) for value in region["bbox_px"]],
                    "read_order": region.get("read_order"),
                    "source": "PP-DocLayoutV3",
                }
            )
    return predictions


def hybrid_predictions(pages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    predictions = [
        prediction
        for prediction in baseline_predictions(pages)
        if prediction["class_name"] != "table_cell"
    ]
    for page in pages:
        for table in page["tables"]:
            for cell in table["cells"]:
                predictions.append(
                    {
                        "prediction_id": cell["cell_id"],
                        "page_id": page["page_id"],
                        "class_name": "table_cell",
                        "confidence": float(cell["confidence"]),
                        "bbox_px": [float(value) for value in cell["bbox_px"]],
                        "read_order": None,
                        "source": "RT-DETR-L_wired_table_cell_det",
                    }
                )
    return predictions


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    intersection_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    intersection_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = intersection_width * intersection_height
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return 0.0 if union <= 0 else intersection / union


def interpolated_ap(tp_flags: Sequence[int], fp_flags: Sequence[int], gt_count: int) -> float | None:
    if gt_count == 0:
        return None
    cumulative_tp = 0
    cumulative_fp = 0
    recalls = []
    precisions = []
    for tp, fp in zip(tp_flags, fp_flags):
        cumulative_tp += tp
        cumulative_fp += fp
        recalls.append(cumulative_tp / gt_count)
        precisions.append(cumulative_tp / max(1, cumulative_tp + cumulative_fp))
    total = 0.0
    for index in range(101):
        recall_level = index / 100.0
        candidates = [
            precision
            for recall, precision in zip(recalls, precisions)
            if recall >= recall_level
        ]
        total += max(candidates, default=0.0)
    return total / 101.0


def evaluate_class(
    class_name: str,
    predictions: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    iou_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    class_predictions = sorted(
        [item for item in predictions if item["class_name"] == class_name],
        key=lambda item: item["confidence"],
        reverse=True,
    )
    class_ground_truth = [
        item for item in ground_truth if item["class_name"] == class_name
    ]
    gt_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in class_ground_truth:
        gt_by_page[item["page_id"]].append(item)

    matched_gt_ids: set[int] = set()
    tp_flags: list[int] = []
    fp_flags: list[int] = []
    matches = []
    false_positives = []
    for prediction in class_predictions:
        candidates = [
            gt
            for gt in gt_by_page[prediction["page_id"]]
            if gt["ground_truth_id"] not in matched_gt_ids
        ]
        best_gt = None
        best_iou = 0.0
        for gt in candidates:
            current_iou = bbox_iou(prediction["bbox_px"], gt["bbox_px"])
            if current_iou > best_iou:
                best_iou = current_iou
                best_gt = gt
        if best_gt is not None and best_iou >= iou_threshold:
            matched_gt_ids.add(best_gt["ground_truth_id"])
            tp_flags.append(1)
            fp_flags.append(0)
            matches.append(
                {
                    "class_name": class_name,
                    "page_id": prediction["page_id"],
                    "prediction_id": prediction["prediction_id"],
                    "ground_truth_id": best_gt["ground_truth_id"],
                    "iou": round(best_iou, 6),
                    "confidence": prediction["confidence"],
                    "prediction_read_order": prediction.get("read_order"),
                    "ground_truth_read_order": best_gt.get("read_order"),
                }
            )
        else:
            tp_flags.append(0)
            fp_flags.append(1)
            false_positives.append(
                {
                    **prediction,
                    "best_unmatched_iou": round(best_iou, 6),
                }
            )

    false_negatives = [
        gt for gt in class_ground_truth if gt["ground_truth_id"] not in matched_gt_ids
    ]
    tp = sum(tp_flags)
    fp = sum(fp_flags)
    fn = len(false_negatives)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    metrics = {
        "class_name": class_name,
        "ground_truth_count": len(class_ground_truth),
        "prediction_count": len(class_predictions),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "ap": (
            None
            if len(class_ground_truth) == 0
            else round(interpolated_ap(tp_flags, fp_flags, len(class_ground_truth)) or 0.0, 6)
        ),
    }
    return metrics, matches, false_positives, false_negatives


def evaluate_mode(
    predictions: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    iou_threshold: float,
) -> dict[str, Any]:
    rows = []
    matches = []
    false_positives = []
    false_negatives = []
    for class_name in class_names:
        metrics, class_matches, class_fp, class_fn = evaluate_class(
            class_name, predictions, ground_truth, iou_threshold
        )
        rows.append(metrics)
        matches.extend(class_matches)
        false_positives.extend(class_fp)
        false_negatives.extend(class_fn)

    tp = sum(row["true_positives"] for row in rows)
    fp = sum(row["false_positives"] for row in rows)
    fn = sum(row["false_negatives"] for row in rows)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    micro_f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    measured_rows = [row for row in rows if row["ground_truth_count"] > 0]
    return {
        "iou_threshold": iou_threshold,
        "summary": {
            "ground_truth_count": sum(row["ground_truth_count"] for row in rows),
            "prediction_count": sum(row["prediction_count"] for row in rows),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "micro_precision": round(precision, 6),
            "micro_recall": round(recall, 6),
            "micro_f1": round(micro_f1, 6),
            "macro_f1": round(
                statistics.fmean(row["f1"] for row in measured_rows), 6
            ),
            "mean_ap": round(
                statistics.fmean(row["ap"] for row in measured_rows), 6
            ),
        },
        "per_class": rows,
        "matches": matches,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def reading_order_accuracy(matches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matches_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for match in matches:
        if (
            match["prediction_read_order"] is not None
            and match["ground_truth_read_order"] is not None
        ):
            matches_by_page[match["page_id"]].append(match)
    correct = 0
    total = 0
    per_page = []
    for page_id, page_matches in sorted(matches_by_page.items()):
        page_correct = 0
        page_total = 0
        for first_index, first in enumerate(page_matches):
            for second in page_matches[first_index + 1 :]:
                gt_delta = first["ground_truth_read_order"] - second["ground_truth_read_order"]
                pred_delta = first["prediction_read_order"] - second["prediction_read_order"]
                if gt_delta == 0 or pred_delta == 0:
                    continue
                page_total += 1
                if (gt_delta < 0) == (pred_delta < 0):
                    page_correct += 1
        total += page_total
        correct += page_correct
        per_page.append(
            {
                "page_id": page_id,
                "matched_regions": len(page_matches),
                "correct_pairs": page_correct,
                "total_pairs": page_total,
                "pairwise_accuracy": (
                    None if page_total == 0 else round(page_correct / page_total, 6)
                ),
            }
        )
    return {
        "matched_regions": sum(len(items) for items in matches_by_page.values()),
        "correct_pairs": correct,
        "total_pairs": total,
        "pairwise_accuracy": None if total == 0 else round(correct / total, 6),
        "per_page": per_page,
    }


def draw_error_overlays(
    pipeline_path: Path,
    pages: Sequence[dict[str, Any]],
    evaluation: dict[str, Any],
    output_dir: Path,
) -> None:
    layout_run = Path(load_json(pipeline_path)["layout_run"])
    errors_dir = output_dir / "error_overlays"
    errors_dir.mkdir(parents=True, exist_ok=True)
    false_positives_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    false_negatives_by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evaluation["false_positives"]:
        false_positives_by_page[item["page_id"]].append(item)
    for item in evaluation["false_negatives"]:
        false_negatives_by_page[item["page_id"]].append(item)

    for page in pages:
        image_path = layout_run / page["image_path"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        line_width = max(2, round(max(image.size) * 0.0015))
        for item in false_negatives_by_page[page["page_id"]]:
            bbox = item["bbox_px"]
            draw.rectangle(bbox, outline="#D81B60", width=line_width)
            draw.text(
                (bbox[0] + 2, bbox[1] + 2),
                f'FN {item["class_name"]}',
                fill="#8E0038",
                font=font,
            )
        for item in false_positives_by_page[page["page_id"]]:
            bbox = item["bbox_px"]
            draw.rectangle(bbox, outline="#F4511E", width=line_width)
            draw.text(
                (bbox[0] + 2, bbox[1] + 12),
                f'FP {item["class_name"]} {item["confidence"]:.2f}',
                fill="#9C2700",
                font=font,
            )
        image.save(errors_dir / f'{page["page_id"]}_errors_iou50.png')


def write_csv(report: dict[str, Any], output_path: Path) -> None:
    fieldnames = [
        "mode",
        "iou_threshold",
        "class_name",
        "ground_truth_count",
        "prediction_count",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
        "ap",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for mode, thresholds in report["results"].items():
            for threshold_name, evaluation in thresholds.items():
                for row in evaluation["per_class"]:
                    writer.writerow(
                        {
                            "mode": mode,
                            "iou_threshold": threshold_name,
                            **row,
                        }
                    )


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    baseline = report["results"]["baseline"]["iou_0.50"]
    hybrid = report["results"]["hybrid"]["iou_0.50"]
    baseline_cell = next(
        row for row in baseline["per_class"] if row["class_name"] == "table_cell"
    )
    hybrid_cell = next(
        row for row in hybrid["per_class"] if row["class_name"] == "table_cell"
    )
    order = report["reading_order"]
    lines = [
        "# Document pipeline evaluation",
        "",
        f"Document: `{report['document_id']}`",
        "",
        "## IoU 0.50 summary",
        "",
        "| Mode | mAP50 | Micro precision | Micro recall | Micro F1 | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| Baseline layout | {baseline['summary']['mean_ap']:.3f} | "
            f"{baseline['summary']['micro_precision']:.3f} | "
            f"{baseline['summary']['micro_recall']:.3f} | "
            f"{baseline['summary']['micro_f1']:.3f} | "
            f"{baseline['summary']['false_positives']} | "
            f"{baseline['summary']['false_negatives']} |"
        ),
        (
            f"| Hybrid table cells | {hybrid['summary']['mean_ap']:.3f} | "
            f"{hybrid['summary']['micro_precision']:.3f} | "
            f"{hybrid['summary']['micro_recall']:.3f} | "
            f"{hybrid['summary']['micro_f1']:.3f} | "
            f"{hybrid['summary']['false_positives']} | "
            f"{hybrid['summary']['false_negatives']} |"
        ),
        "",
        "## Table-cell comparison",
        "",
        "| Source | Precision | Recall | F1 | AP50 | Predictions | Ground truth |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| PP-DocLayoutV3 | {baseline_cell['precision']:.3f} | "
            f"{baseline_cell['recall']:.3f} | {baseline_cell['f1']:.3f} | "
            f"{(baseline_cell['ap'] or 0):.3f} | {baseline_cell['prediction_count']} | "
            f"{baseline_cell['ground_truth_count']} |"
        ),
        (
            f"| RT-DETR-L wired | {hybrid_cell['precision']:.3f} | "
            f"{hybrid_cell['recall']:.3f} | {hybrid_cell['f1']:.3f} | "
            f"{(hybrid_cell['ap'] or 0):.3f} | {hybrid_cell['prediction_count']} | "
            f"{hybrid_cell['ground_truth_count']} |"
        ),
        "",
        "## Reading order",
        "",
        (
            "Pairwise order accuracy for IoU-0.50 matched baseline regions: "
            + ("not measurable" if order["pairwise_accuracy"] is None else f"{order['pairwise_accuracy']:.3f}")
            + "."
        ),
        "",
        "The error overlays show only false negatives (magenta) and false positives (orange-red).",
        "",
        "This is an operational IoU-threshold evaluation of already-filtered predictions. "
        "It is not the same as the training-time COCO AP@[0.50:0.95] metric.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failure_analysis(report: dict[str, Any], output_path: Path) -> None:
    hybrid = report["results"]["hybrid"]["iou_0.50"]
    baseline = report["results"]["baseline"]["iou_0.50"]
    rows = [row for row in hybrid["per_class"] if row["ground_truth_count"] > 0]
    weak = sorted(rows, key=lambda row: (-row["false_negatives"], row["f1"]))
    false_positive_heavy = sorted(
        [row for row in rows if row["false_positives"] > 0],
        key=lambda row: row["false_positives"],
        reverse=True,
    )
    strong = sorted(rows, key=lambda row: (row["f1"], row["recall"]), reverse=True)
    baseline_cell = next(row for row in baseline["per_class"] if row["class_name"] == "table_cell")
    hybrid_cell = next(row for row in hybrid["per_class"] if row["class_name"] == "table_cell")
    order_accuracy = report["reading_order"]["pairwise_accuracy"]
    order_text = "not measurable" if order_accuracy is None else f"{order_accuracy:.3f}"

    lines = [
        "# Failure analysis and next-data priorities",
        "",
        "## Largest sources of missed ground truth",
        "",
        "| Class | Ground truth | Detected | Missed | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in weak[:7]:
        lines.append(
            f"| {row['class_name']} | {row['ground_truth_count']} | "
            f"{row['true_positives']} | {row['false_negatives']} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Largest sources of false detections",
            "",
            "| Class | Predictions | False positives | Precision | Recall |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in false_positive_heavy[:6]:
        lines.append(
            f"| {row['class_name']} | {row['prediction_count']} | "
            f"{row['false_positives']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Strongest current classes",
            "",
            "| Class | Precision | Recall | F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in strong[:5]:
        lines.append(
            f"| {row['class_name']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                f"- The layout model detected {baseline_cell['true_positives']} of "
                f"{baseline_cell['ground_truth_count']} table cells. The specialized "
                f"wired detector detected {hybrid_cell['true_positives']} with "
                f"precision {hybrid_cell['precision']:.3f} and recall {hybrid_cell['recall']:.3f}."
            ),
            "- `table_header` remains a semantic-layout problem. Cell detection finds geometry but does not decide which row is a header; OCR plus table-structure/VLM logic should assign that role.",
            "- Checkbox misses require more real checkbox examples and annotation review. Radio buttons have high recall but low precision, so checkbox/radio hard negatives are a priority.",
            "- Section headers show both misses and false detections, indicating confusion with form titles and printed field labels.",
            "- Field labels and input lines are already comparatively strong and should be preserved when adding new data.",
            f"- Matched-region reading order pairwise accuracy is {order_text}.",
            "",
            "## Recommended next-data order",
            "",
            "1. Real checkbox and radio-button examples, including difficult negatives.",
            "2. Table headers and complete table regions with consistent semantics.",
            "3. Section-header versus form-title boundary cases.",
            "4. Text-input boxes and signature areas with varied sizes and scan quality.",
            "5. Re-run the same report on at least 20–30 real pages from unseen form designs.",
            "",
            "This report covers only two HICF-001 v2 pages. It diagnoses this form accurately but is not yet a general performance estimate.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    pipeline_path = args.pipeline_output.resolve()
    if not pipeline_path.is_file():
        raise FileNotFoundError(pipeline_path)
    pipeline = load_json(pipeline_path)
    thresholds = parse_thresholds(args.iou_thresholds)
    coco_path, page_map = resolve_registered_ground_truth(
        pipeline, args.mapping_config.resolve()
    )
    ground_truth, selected_images, categories = load_ground_truth(
        coco_path, page_map, pipeline["pages"]
    )
    class_names = [categories[key] for key in sorted(categories)]
    modes = {
        "baseline": baseline_predictions(pipeline["pages"]),
        "hybrid": hybrid_predictions(pipeline["pages"]),
    }
    results: dict[str, dict[str, Any]] = {}
    for mode, predictions in modes.items():
        results[mode] = {}
        for threshold in thresholds:
            results[mode][f"iou_{threshold:.2f}"] = evaluate_mode(
                predictions, ground_truth, class_names, threshold
            )

    baseline_iou50 = results["baseline"].get("iou_0.50")
    if baseline_iou50 is None:
        baseline_iou50 = results["baseline"][next(iter(results["baseline"]))]
    report = {
        "schema_version": "1.0.0",
        "document_id": pipeline["document_id"],
        "pipeline_output": str(pipeline_path),
        "ground_truth": {
            "annotation_file": str(coco_path),
            "pages": selected_images,
            "annotation_count": len(ground_truth),
        },
        "results": results,
        "reading_order": reading_order_accuracy(baseline_iou50["matches"]),
    }

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else pipeline_path.parent / "evaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(report, output_dir / "metrics_by_class.csv")
    write_markdown(report, output_dir / "SUMMARY.md")
    write_failure_analysis(report, output_dir / "FAILURE_ANALYSIS.md")
    hybrid_iou50 = results["hybrid"].get("iou_0.50")
    if hybrid_iou50 is not None:
        draw_error_overlays(
            pipeline_path, pipeline["pages"], hybrid_iou50, output_dir
        )

    print("Evaluation output:", output_dir)
    for mode in ("baseline", "hybrid"):
        summary = results[mode]["iou_0.50"]["summary"]
        print(
            f"{mode}: mAP50={summary['mean_ap']:.3f}, "
            f"precision={summary['micro_precision']:.3f}, "
            f"recall={summary['micro_recall']:.3f}, "
            f"F1={summary['micro_f1']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
