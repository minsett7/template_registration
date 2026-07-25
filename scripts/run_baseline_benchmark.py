#!/usr/bin/env python3
"""Run the frozen-ground-truth template-registration benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from evaluation_core import (
    COUNT_METRICS,
    RATE_METRICS,
    aggregate_by_family,
    aggregate_results,
    draw_diagnostic_overlays,
    evaluate_templates,
    read_json,
    validate_manifest,
    validate_template,
    verify_checksum,
    write_json,
    normalize_split,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--iou-threshold", type=float)
    parser.add_argument("--skip-generation", action="store_true", help="Evaluate existing prediction paths from the manifest.")
    parser.add_argument("--predictions-only", action="store_true", help="Generate and validate all predictions without evaluation reports.")
    parser.add_argument("--tesseract-cmd", type=Path)
    parser.add_argument(
        "--split",
        choices=("all", "development", "validation", "held_out", "held-out"),
        default="all",
        help="Evaluate forms selected from the manifest split (default: all).",
    )
    parser.add_argument(
        "--form-id",
        action="append",
        default=[],
        help="Evaluate one manifest form ID; repeat to select multiple forms.",
    )
    parser.add_argument("--candidate-diagnostics", action="store_true")
    return parser.parse_args()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative_display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def validate_run_name(run_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError("run_name may contain only letters, numbers, dot, underscore, and hyphen.")


def filter_forms(forms: list[dict[str, Any]], split: str = "all", form_ids: Iterable[str] = ()) -> list[dict[str, Any]]:
    valid_splits = {"all", "development", "validation", "held_out", "held-out"}
    if split not in valid_splits:
        raise ValueError(
            f"Unknown split {split!r}; expected one of: all, development, validation, held_out, held-out."
        )
    canonical_split = "all" if split == "all" else normalize_split(split)
    requested = list(dict.fromkeys(form_ids))
    known_ids = {form["form_id"] for form in forms}
    unknown = sorted(set(requested) - known_ids)
    if unknown:
        raise ValueError(f"Unknown form ID(s): {', '.join(unknown)}")
    selected = [
        form
        for form in forms
        if (canonical_split == "all" or normalize_split(form["split"]) == canonical_split)
        and (not requested or form["form_id"] in requested)
    ]
    if not selected:
        raise ValueError("The requested split/form-id filters selected no forms.")
    return selected


def required_paths(root: Path, form: dict[str, Any]) -> list[tuple[str, Path]]:
    values = [
        ("annotation_source", resolve(root, form["annotation_source"])),
        ("ground_truth_template", resolve(root, form["ground_truth_template"])),
    ]
    values.extend((f"page_images[{index}]", resolve(root, value)) for index, value in enumerate(form["page_images"]))
    return values


def verify_required_files(root: Path, forms: list[dict[str, Any]]) -> None:
    missing: list[str] = []
    for form in forms:
        for label, path in required_paths(root, form):
            if not path.is_file():
                missing.append(f"{form['form_id']}.{label}: {path}")
    if missing:
        raise FileNotFoundError("Benchmark input files are missing:\n" + "\n".join(missing))


def verify_output_isolation(root: Path, forms: list[dict[str, Any]]) -> None:
    truth_paths = {resolve(root, form["ground_truth_template"]).resolve() for form in forms}
    prediction_paths: set[Path] = set()
    for form in forms:
        prediction = resolve(root, form["predicted_template_output"]).resolve()
        if prediction in truth_paths:
            raise ValueError(f"Prediction output overlaps frozen ground truth: {prediction}")
        if prediction in prediction_paths:
            raise ValueError(f"Multiple forms use the same prediction output: {prediction}")
        prediction_paths.add(prediction)


def verify_ground_truth(
    root: Path,
    forms: list[dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, str]:
    verified: dict[str, str] = {}
    for form in forms:
        path = resolve(root, form["ground_truth_template"])
        digest = verify_checksum(path, form["ground_truth_sha256"])
        template = read_json(path)
        validate_template(template, schema, f"ground truth {form['form_id']}")
        if len(template["pages"]) != len(form["page_images"]):
            raise ValueError(
                f"Ground truth page count for {form['form_id']} does not match manifest page_images."
            )
        verified[form["form_id"]] = digest
    return verified


def generator_command(
    root: Path,
    manifest: dict[str, Any],
    form: dict[str, Any],
    output_path: Path,
    artifacts_path: Path,
    tesseract_cmd: Path | None,
    candidate_diagnostics: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(resolve(root, manifest["generator_script"])),
        *[str(resolve(root, value)) for value in form["page_images"]],
        "--template-name",
        form["template_name"],
        "--template-code",
        form["template_code"],
        "--document-class",
        form["document_class"],
        "--output",
        str(output_path),
        "--artifacts",
        str(artifacts_path),
        "--schema",
        str(resolve(root, manifest["template_schema"])),
    ]
    if tesseract_cmd:
        command.extend(["--tesseract-cmd", str(tesseract_cmd)])
    if candidate_diagnostics:
        command.append("--candidate-diagnostics")
    return command


def run_prediction(
    root: Path,
    manifest: dict[str, Any],
    form: dict[str, Any],
    report_dir: Path,
    schema: dict[str, Any],
    tesseract_cmd: Path | None,
    candidate_diagnostics: bool = False,
) -> Path:
    output_path = resolve(root, form["predicted_template_output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    form_report_dir = report_dir / "forms" / form["form_id"]
    artifacts_path = form_report_dir / "generator_artifacts"
    command = generator_command(
        root,
        manifest,
        form,
        output_path,
        artifacts_path,
        tesseract_cmd,
        candidate_diagnostics,
    )
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    form_report_dir.mkdir(parents=True, exist_ok=True)
    (form_report_dir / "generator.log").write_text(
        "$ " + subprocess.list2cmdline(command) + "\n\nSTDOUT\n" + result.stdout + "\nSTDERR\n" + result.stderr,
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(f"Prediction generation failed for {form['form_id']} with exit code {result.returncode}. See {form_report_dir / 'generator.log'}")
    if not output_path.is_file():
        raise FileNotFoundError(f"Generator did not create prediction for {form['form_id']}: {output_path}")
    prediction = read_json(output_path)
    validate_template(prediction, schema, f"prediction {form['form_id']}")
    if len(prediction["pages"]) != len(form["page_images"]):
        raise ValueError(f"Prediction page count for {form['form_id']} does not match manifest page_images.")
    frozen_copy = report_dir / "predictions" / f"{form['form_id']}.json"
    frozen_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output_path, frozen_copy)
    return output_path


def validate_existing_prediction(root: Path, form: dict[str, Any], schema: dict[str, Any], report_dir: Path) -> Path:
    output_path = resolve(root, form["predicted_template_output"])
    if not output_path.is_file():
        raise FileNotFoundError(f"Prediction is missing for {form['form_id']}: {output_path}")
    prediction = read_json(output_path)
    validate_template(prediction, schema, f"prediction {form['form_id']}")
    if len(prediction["pages"]) != len(form["page_images"]):
        raise ValueError(f"Prediction page count for {form['form_id']} does not match manifest page_images.")
    frozen_copy = report_dir / "predictions" / f"{form['form_id']}.json"
    frozen_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output_path, frozen_copy)
    return output_path


def evaluate_form(
    root: Path,
    form: dict[str, Any],
    prediction_path: Path,
    threshold: float,
    report_dir: Path,
) -> dict[str, Any]:
    truth_path = resolve(root, form["ground_truth_template"])
    prediction = read_json(prediction_path)
    truth = read_json(truth_path)
    evaluation = evaluate_templates(prediction, truth, threshold)
    form_report_dir = report_dir / "forms" / form["form_id"]
    write_json(
        form_report_dir / "evaluation.json",
        {
            "form_id": form["form_id"],
            "form_family": form["form_family"],
            "split": form["split"],
            "prediction": relative_display(prediction_path, root),
            "ground_truth": form["ground_truth_template"],
            **evaluation,
        },
    )
    page_images = [resolve(root, value) for value in form["page_images"]]
    draw_diagnostic_overlays(prediction, truth, evaluation, page_images, form_report_dir / "overlays")
    return {
        "form_id": form["form_id"],
        "form_family": form["form_family"],
        "split": form["split"],
        "prediction": relative_display(prediction_path, root),
        "ground_truth": form["ground_truth_template"],
        "evaluation": evaluation,
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def common(form_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "form_id": form_result["form_id"],
        "form_family": form_result["form_family"],
        "split": form_result["split"],
    }


def flatten_bbox(box: list[float], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_x1": box[0], f"{prefix}_y1": box[1], f"{prefix}_x2": box[2], f"{prefix}_y2": box[3]}


def report_rows(form_results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    per_form: list[dict[str, Any]] = []
    per_field: list[dict[str, Any]] = []
    unmatched_truth: list[dict[str, Any]] = []
    false_predictions: list[dict[str, Any]] = []
    relationship_errors: list[dict[str, Any]] = []
    key_errors: list[dict[str, Any]] = []
    for form_result in form_results:
        prefix = common(form_result)
        evaluation = form_result["evaluation"]
        per_form.append({**prefix, **evaluation["metrics"]})
        for match in evaluation["matches"]:
            row = {
                **prefix,
                "status": "matched",
                "page_number": match["page_number"],
                "iou": match["iou"],
                "truth_field_id": match["expected_field_id"],
                "truth_region_id": match["expected_region_id"],
                "truth_key": match["expected_key"],
                "truth_label": match["expected_label"],
                "truth_field_type": match["expected_field_type"],
                "truth_region_type": match["expected_region_type"],
                "truth_relationship": match["expected_relationship"],
                "prediction_field_id": match["predicted_field_id"],
                "prediction_region_id": match["predicted_region_id"],
                "prediction_key": match["predicted_key"],
                "prediction_label": match["predicted_label"],
                "prediction_field_type": match["predicted_field_type"],
                "prediction_region_type": match["predicted_region_type"],
                "prediction_relationship": match["predicted_relationship"],
                "region_type_correct": match["agreements"]["region_type"],
                "relationship_correct": match["agreements"]["relationship"],
                "field_type_correct": match["agreements"]["field_type"],
                "key_correct": match["agreements"]["key"],
                "semantic_class_correct": match["agreements"]["semantic_class"],
                "label_text_correct": match["agreements"]["label_text"],
                **flatten_bbox(match["expected_bbox"], "truth"),
                **flatten_bbox(match["predicted_bbox"], "prediction"),
            }
            per_field.append(row)
            if not match["agreements"]["relationship"]:
                relationship_errors.append(row)
            if not match["agreements"]["key"]:
                key_errors.append(row)
        for item in evaluation["missed_ground_truth"]:
            row = {
                **prefix,
                "status": "false_negative",
                "page_number": item["page_number"],
                "truth_field_id": item["field_id"],
                "truth_region_id": item["region_id"],
                "truth_key": item["key"],
                "truth_label": item["label"],
                "truth_field_type": item["field_type"],
                "truth_region_type": item["region_type"],
                "truth_relationship": item["relationship"],
                **flatten_bbox(item["bbox"], "truth"),
            }
            per_field.append(row)
            unmatched_truth.append(row)
        for item in evaluation["unmatched_predictions"]:
            row = {
                **prefix,
                "status": "false_positive",
                "page_number": item["page_number"],
                "prediction_field_id": item["field_id"],
                "prediction_region_id": item["region_id"],
                "prediction_key": item["key"],
                "prediction_label": item["label"],
                "prediction_field_type": item["field_type"],
                "prediction_region_type": item["region_type"],
                "prediction_relationship": item["relationship"],
                **flatten_bbox(item["bbox"], "prediction"),
            }
            per_field.append(row)
            false_predictions.append(row)
    return {
        "per_form": per_form,
        "per_field": per_field,
        "unmatched_truth": unmatched_truth,
        "false_predictions": false_predictions,
        "relationship_errors": relationship_errors,
        "key_errors": key_errors,
    }


FIELD_COLUMNS = [
    "form_id", "form_family", "split", "status", "page_number", "iou",
    "truth_field_id", "truth_region_id", "truth_key", "truth_label", "truth_field_type", "truth_region_type", "truth_relationship",
    "prediction_field_id", "prediction_region_id", "prediction_key", "prediction_label", "prediction_field_type", "prediction_region_type", "prediction_relationship",
    "region_type_correct", "relationship_correct", "field_type_correct", "key_correct", "semantic_class_correct", "label_text_correct",
    "truth_x1", "truth_y1", "truth_x2", "truth_y2", "prediction_x1", "prediction_y1", "prediction_x2", "prediction_y2",
]


def make_summary(
    run_name: str,
    manifest_path: Path,
    threshold: float,
    form_results: list[dict[str, Any]],
    checksums: dict[str, str],
    root: Path,
    selected_split: str = "all",
) -> dict[str, Any]:
    aggregate = aggregate_results([item["evaluation"] for item in form_results])
    by_family = aggregate_by_family(form_results)
    by_split: dict[str, Any] = {}
    for split in ("development", "validation", "held_out"):
        selected = [
            item["evaluation"] for item in form_results
            if normalize_split(item["split"]) == split
        ]
        by_split[split] = aggregate_results(selected)
    return {
        "schema_version": "1.0.0",
        "run_name": run_name,
        "manifest": relative_display(manifest_path, root),
        "selection": {
            "split": selected_split,
            "form_ids": [item["form_id"] for item in form_results],
        },
        "iou_threshold": threshold,
        "ground_truth_integrity": {"algorithm": "sha256", "verified": True, "checksums": checksums},
        "overall": aggregate,
        "by_form_family": by_family,
        "by_split": by_split,
        "forms": [
            {
                **common(item),
                "prediction": item["prediction"],
                "ground_truth": item["ground_truth"],
                "metrics": item["evaluation"]["metrics"],
            }
            for item in form_results
        ],
    }


def percentage(value: float) -> str:
    return f"{value:.2%}"


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    micro = summary["overall"]["micro"]
    macro = summary["overall"]["macro"]
    lines = [
        f"# Baseline benchmark: {summary['run_name']}",
        "",
        f"IoU threshold: `{summary['iou_threshold']}`",
        "",
        f"Selected split: `{summary['selection']['split']}`",
        "",
        "Evaluated forms: " + ", ".join(f"`{item}`" for item in summary["selection"]["form_ids"]),
        "",
        "Ground-truth SHA-256 verification: **passed**",
        "",
        "## Per-form results",
        "",
        "| Form | Family | Split | Predicted | Truth | Matched | Precision | Recall | F1 | Mean IoU |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for form in summary["forms"]:
        metrics = form["metrics"]
        lines.append(
            f"| `{form['form_id']}` | `{form['form_family']}` | `{form['split']}` | "
            f"{metrics['predicted_field_count']} | {metrics['ground_truth_field_count']} | {metrics['matched_field_count']} | "
            f"{percentage(metrics['region_precision'])} | {percentage(metrics['region_recall'])} | "
            f"{percentage(metrics['region_f1'])} | {metrics['mean_matched_iou']:.4f} |"
        )
    lines.extend([
        "",
        "## Overall metrics",
        "",
        "| Metric | Micro | Macro |",
        "|---|---:|---:|",
    ])
    for key in RATE_METRICS:
        micro_value = micro[key]
        macro_value = macro[key]
        if key == "mean_matched_iou":
            lines.append(f"| `{key}` | {micro_value:.4f} | {macro_value:.4f} |")
        else:
            lines.append(f"| `{key}` | {percentage(micro_value)} | {percentage(macro_value)} |")
    lines.extend([
        "",
        "## Metrics by form family",
        "",
        "| Family | Forms | Micro F1 | Macro F1 | Micro mean IoU |",
        "|---|---:|---:|---:|---:|",
    ])
    for family, aggregate in summary["by_form_family"].items():
        lines.append(
            f"| `{family}` | {aggregate['form_count']} | {percentage(aggregate['micro']['region_f1'])} | "
            f"{percentage(aggregate['macro']['region_f1'])} | {aggregate['micro']['mean_matched_iou']:.4f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(report_dir: Path, summary: dict[str, Any], form_results: list[dict[str, Any]]) -> None:
    rows = report_rows(form_results)
    write_json(report_dir / "summary.json", summary)
    write_summary_markdown(report_dir / "summary.md", summary)
    write_csv(report_dir / "per_form.csv", ["form_id", "form_family", "split", *COUNT_METRICS, *RATE_METRICS], rows["per_form"])
    write_csv(report_dir / "per_field.csv", FIELD_COLUMNS, rows["per_field"])
    write_csv(report_dir / "unmatched_truth.csv", FIELD_COLUMNS, rows["unmatched_truth"])
    write_csv(report_dir / "false_positive_predictions.csv", FIELD_COLUMNS, rows["false_predictions"])
    write_csv(report_dir / "relationship_errors.csv", FIELD_COLUMNS, rows["relationship_errors"])
    write_csv(report_dir / "key_errors.csv", FIELD_COLUMNS, rows["key_errors"])


def benchmark(args: argparse.Namespace) -> int:
    validate_run_name(args.run_name)
    manifest_path = args.manifest.resolve()
    manifest = read_json(manifest_path)
    all_forms = validate_manifest(manifest)
    forms = filter_forms(all_forms, args.split, args.form_id)
    root = ROOT
    schema_path = resolve(root, manifest["template_schema"])
    if not schema_path.is_file():
        raise FileNotFoundError(f"Template schema is missing: {schema_path}")
    schema = read_json(schema_path)
    verify_required_files(root, forms)
    verify_output_isolation(root, forms)
    initial_checksums = verify_ground_truth(root, forms, schema)
    threshold = args.iou_threshold if args.iou_threshold is not None else float(manifest.get("default_iou_threshold", 0.5))
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be greater than 0 and at most 1.")
    report_dir = args.reports_dir.resolve() / args.run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    prediction_paths: dict[str, Path] = {}
    for form in forms:
        verify_checksum(resolve(root, form["ground_truth_template"]), initial_checksums[form["form_id"]])
        if args.skip_generation:
            prediction_path = validate_existing_prediction(root, form, schema, report_dir)
        else:
            prediction_path = run_prediction(
                root,
                manifest,
                form,
                report_dir,
                schema,
                args.tesseract_cmd,
                args.candidate_diagnostics,
            )
        verify_checksum(resolve(root, form["ground_truth_template"]), initial_checksums[form["form_id"]])
        prediction_paths[form["form_id"]] = prediction_path
        print(f"Prediction ready: {form['form_id']} -> {relative_display(prediction_path, root)}")

    if args.predictions_only:
        print("All predictions generated and schema validated. Evaluation skipped by --predictions-only.")
        return 0

    form_results: list[dict[str, Any]] = []
    for form in forms:
        verify_checksum(resolve(root, form["ground_truth_template"]), initial_checksums[form["form_id"]])
        result = evaluate_form(root, form, prediction_paths[form["form_id"]], threshold, report_dir)
        verify_checksum(resolve(root, form["ground_truth_template"]), initial_checksums[form["form_id"]])
        form_results.append(result)
        metrics = result["evaluation"]["metrics"]
        print(f"Evaluated {form['form_id']}: {metrics['matched_field_count']}/{metrics['ground_truth_field_count']} matched, F1={metrics['region_f1']:.3f}")

    final_checksums = verify_ground_truth(root, forms, schema)
    if final_checksums != initial_checksums:
        raise RuntimeError("Ground-truth checksum set changed during the benchmark.")
    summary = make_summary(
        args.run_name,
        manifest_path,
        threshold,
        form_results,
        final_checksums,
        root,
        "all" if args.split == "all" else normalize_split(args.split),
    )
    write_reports(report_dir, summary, form_results)
    print(f"Benchmark report: {report_dir}")
    return 0


def main() -> int:
    args = parse_args()
    if args.skip_generation and args.predictions_only:
        print("ERROR: --skip-generation and --predictions-only cannot be used together.", file=sys.stderr)
        return 2
    try:
        return benchmark(args)
    except Exception as error:  # CLI boundary: convert every processing failure to non-zero.
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
