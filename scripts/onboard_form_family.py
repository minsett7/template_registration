#!/usr/bin/env python3
"""Validate, convert, freeze, and register a new form-family configuration."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from audit_label_studio_annotations import audit_task, infer_page_number
from convert_label_studio_ground_truth import build_template, validate_template as validate_converted_template
from dataset_management import (
    assert_no_safety_errors,
    manifest_entry,
    manifest_safety_findings,
    normalized_coordinate_errors,
    resolve,
    validate_onboarding_config,
    write_stable_json,
)
from evaluation_core import read_json, sha256_file, validate_manifest, validate_template, verify_checksum


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--profiles", type=Path, default=ROOT / "configs" / "ground_truth_profiles.json")
    parser.add_argument("--schema", type=Path, default=ROOT / "schemas" / "template.schema.json")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "onboarding")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--convert-ground-truth", action="store_true")
    parser.add_argument("--freeze-checksum", action="store_true")
    parser.add_argument("--register-manifest", action="store_true")
    parser.add_argument("--run-baseline", action="store_true", help="Explicitly run unchanged inference after registration.")
    parser.add_argument("--candidate-diagnostics", action="store_true")
    return parser.parse_args()


def audit_annotation(path: Path) -> dict[str, Any]:
    tasks = read_json(path)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Annotation source is not a non-empty Label Studio task list: {path}")
    records = []
    severities: Counter[str] = Counter()
    for index, task in enumerate(tasks, start=1):
        record, _, _ = audit_task(task, index, infer_page_number(task, index))
        records.append(record)
        severities.update(item["severity"] for item in record.get("findings", []))
    return {"task_count": len(tasks), "severity_counts": dict(sorted(severities.items())), "tasks": records}


def select_profile(config: dict[str, Any], profiles_path: Path) -> tuple[str, dict[str, Any]]:
    configured = config["annotation_profile"]
    if isinstance(configured, dict):
        profile_name, profile = config["form_id"], dict(configured)
    else:
        profiles = read_json(profiles_path)
        if configured not in profiles:
            raise ValueError(f"Unknown annotation_profile {configured!r} in {profiles_path}.")
        profile_name, profile = str(configured), dict(profiles[configured])
    if Path(profile["input"]).as_posix().casefold() != Path(config["annotation_source"]).as_posix().casefold():
        raise ValueError("annotation_profile input does not match onboarding annotation_source.")
    if Path(profile["output"]).as_posix().casefold() != Path(config["ground_truth_template"]).as_posix().casefold():
        raise ValueError("annotation_profile output does not match onboarding ground_truth_template.")
    return profile_name, profile


def ensure_source_files(root: Path, config: dict[str, Any]) -> None:
    for value in config["page_images"]:
        path = resolve(root, value)
        if not path.is_file():
            raise FileNotFoundError(f"Missing page image: {path}")
    annotation = resolve(root, config["annotation_source"])
    if not annotation.is_file():
        raise FileNotFoundError(f"Missing annotation source: {annotation}")


def frozen_entry(manifest: dict[str, Any], config: dict[str, Any]) -> dict[str, Any] | None:
    return next((item for item in manifest["forms"] if item["form_id"] == config["form_id"]), None)


def build_and_validate_ground_truth(
    root: Path, config: dict[str, Any], profile_name: str, profile: dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    template = build_template(profile_name, profile, root)
    validate_converted_template(template, schema)
    coordinate_errors = normalized_coordinate_errors(template)
    if coordinate_errors:
        raise ValueError("Converted ground truth has invalid normalized coordinates:\n" + "\n".join(coordinate_errors))
    if len(template["pages"]) != config["number_of_pages"]:
        raise ValueError("Converted ground-truth page count does not match number_of_pages.")
    return template


def register_entry(manifest: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    updated = dict(manifest)
    forms = [dict(item) for item in manifest["forms"]]
    matches = [index for index, item in enumerate(forms) if item["form_id"] == entry["form_id"]]
    if matches:
        existing = forms[matches[0]]
        if existing["ground_truth_sha256"] != entry["ground_truth_sha256"]:
            raise ValueError("Frozen ground truth cannot be overwritten; create an explicit new form version.")
        forms[matches[0]] = entry
    else:
        forms.append(entry)
    updated["forms"] = sorted(forms, key=lambda item: item["form_id"])
    validate_manifest(updated)
    return updated


def onboard(args: argparse.Namespace) -> int:
    root = ROOT
    config = validate_onboarding_config(read_json(args.config.resolve()))
    manifest_path = args.manifest.resolve()
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    schema = read_json(args.schema.resolve())
    ensure_source_files(root, config)
    audit = audit_annotation(resolve(root, config["annotation_source"]))
    profile_name, profile = select_profile(config, args.profiles.resolve())
    existing = frozen_entry(manifest, config)
    truth_path = resolve(root, config["ground_truth_template"])
    template: dict[str, Any] | None = None

    if args.convert_ground_truth:
        template = build_and_validate_ground_truth(root, config, profile_name, profile, schema)
        proposed = json.dumps(template, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        if truth_path.is_file() and truth_path.read_bytes() != proposed:
            raise ValueError("Existing ground truth will not be overwritten; create an explicit new form version.")
        if not truth_path.is_file():
            truth_path.parent.mkdir(parents=True, exist_ok=True)
            truth_path.write_bytes(proposed)

    checksum = None
    if truth_path.is_file():
        loaded_truth = read_json(truth_path)
        validate_template(loaded_truth, schema, f"ground truth {config['form_id']}")
        coordinate_errors = normalized_coordinate_errors(loaded_truth)
        if coordinate_errors:
            raise ValueError("Ground truth has invalid normalized coordinates:\n" + "\n".join(coordinate_errors))
        checksum = sha256_file(truth_path)
    if existing:
        verify_checksum(truth_path, existing["ground_truth_sha256"])
    if (args.freeze_checksum or args.register_manifest or args.run_baseline) and checksum is None:
        raise FileNotFoundError("Ground truth must exist before freezing, registration, or inference.")

    candidate_manifest = manifest
    if args.register_manifest:
        if not args.freeze_checksum and not existing:
            raise ValueError("A new form must use --freeze-checksum before --register-manifest.")
        candidate_manifest = register_entry(manifest, manifest_entry(config, checksum or ""))
        findings = manifest_safety_findings(candidate_manifest, root, require_files=True)
        assert_no_safety_errors(findings)
        write_stable_json(manifest_path, candidate_manifest)
    else:
        provisional = register_entry(manifest, manifest_entry(config, checksum or ("0" * 64)))
        findings = manifest_safety_findings(provisional, root, require_files=False)

    report = {
        "schema_version": "1.0.0",
        "form_id": config["form_id"],
        "status": "validated",
        "actions": {
            "converted_ground_truth": bool(args.convert_ground_truth),
            "checksum_frozen": bool(args.freeze_checksum),
            "manifest_registered": bool(args.register_manifest),
            "baseline_requested": bool(args.run_baseline),
        },
        "checksum": checksum,
        "annotation_audit": audit,
        "safety_findings": findings,
    }
    report_path = args.reports_dir.resolve() / config["form_id"] / "onboarding_report.json"
    write_stable_json(report_path, report)

    if args.run_baseline:
        command = [
            sys.executable, str(ROOT / "scripts" / "run_baseline_benchmark.py"),
            "--manifest", str(manifest_path), "--run-name", f"{config['form_id']}_baseline",
            "--form-id", config["form_id"], "--split", config["split"],
        ]
        if args.candidate_diagnostics:
            command.append("--candidate-diagnostics")
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            raise RuntimeError(f"Baseline inference failed with exit code {result.returncode}.")

    print(f"Onboarding report: {report_path}")
    print(f"Form {config['form_id']}: validation passed; audit={audit['severity_counts']}")
    return 0


def main() -> int:
    args = parse_args()
    try:
        return onboard(args)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
