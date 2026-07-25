#!/usr/bin/env python3
"""Shared validation and deterministic reporting for dataset onboarding."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2

from evaluation_core import ManifestValidationError, normalize_split, sha256_file, validate_manifest


ONBOARDING_REQUIRED = {
    "form_id", "form_family", "version", "split", "display_name", "page_images",
    "annotation_source", "ground_truth_template", "predicted_template_output",
    "number_of_pages", "languages", "annotation_profile", "checksum_status", "notes",
}


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def stable_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_stable_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(stable_json_bytes(value))


def validate_onboarding_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("Onboarding configuration root must be an object.")
    missing = sorted(ONBOARDING_REQUIRED - set(config))
    if missing:
        raise ValueError(f"Onboarding configuration is missing: {missing}")
    if not isinstance(config["form_id"], str) or not re.fullmatch(r"[a-z][a-z0-9_]*", config["form_id"]):
        raise ValueError("form_id must be lowercase snake_case.")
    if not isinstance(config["form_family"], str) or not re.fullmatch(r"[a-z][a-z0-9_]*", config["form_family"]):
        raise ValueError("form_family must be lowercase snake_case.")
    if not isinstance(config["version"], str) or not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", config["version"]):
        raise ValueError("version must be a semantic numeric version such as 1.0.")
    canonical = normalize_split(config["split"])
    pages = config["page_images"]
    if not isinstance(pages, list) or not pages or not all(isinstance(item, str) and item for item in pages):
        raise ValueError("page_images must be a non-empty string array.")
    if config["number_of_pages"] != len(pages):
        raise ValueError("number_of_pages must equal the length of page_images.")
    languages = config["languages"]
    if not isinstance(languages, list) or not languages or len(languages) != len(set(languages)):
        raise ValueError("languages must be a non-empty unique array.")
    if config["checksum_status"] not in {"unfrozen", "frozen"}:
        raise ValueError("checksum_status must be 'unfrozen' or 'frozen'.")
    for key in ("display_name", "annotation_source", "ground_truth_template", "predicted_template_output"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string.")
    result = dict(config)
    result["split"] = canonical
    return result


def page_hashes(root: Path, form: dict[str, Any], require_files: bool = True) -> list[dict[str, Any]]:
    records = []
    for index, value in enumerate(form["page_images"], start=1):
        path = resolve(root, value)
        if not path.is_file():
            if require_files:
                raise FileNotFoundError(f"Missing page image: {path}")
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        perceptual = None
        if image is not None:
            resized = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA)
            perceptual = "".join("1" if value >= resized.mean() else "0" for value in resized.flat)
        records.append({
            "form_id": form["form_id"], "page_number": index, "path": str(value),
            "sha256": sha256_file(path), "perceptual_hash": perceptual,
        })
    return records


def hamming_similarity(first: str | None, second: str | None) -> float:
    if not first or not second or len(first) != len(second):
        return 0.0
    return 1.0 - sum(a != b for a, b in zip(first, second)) / len(first)


def manifest_safety_findings(
    manifest: dict[str, Any], root: Path, *, require_files: bool = False
) -> list[dict[str, Any]]:
    forms = validate_manifest(manifest)
    findings: list[dict[str, Any]] = []

    def add(severity: str, code: str, message: str, **details: Any) -> None:
        findings.append({"severity": severity, "code": code, "message": message, "details": details})

    family_splits: dict[str, set[str]] = defaultdict(set)
    annotation_owners: dict[str, list[str]] = defaultdict(list)
    for form in forms:
        family_splits[form["form_family"]].add(normalize_split(form["split"]))
        annotation_owners[str(resolve(root, form["annotation_source"]).resolve()).casefold()].append(form["form_id"])
    for family, splits in sorted(family_splits.items()):
        if len(splits) > 1:
            severity = "error" if {"development", "held_out"}.issubset(splits) else "warning"
            add(severity, "family_split_leakage", f"Family {family!r} appears in multiple splits.", family=family, splits=sorted(splits))
    for _, owners in sorted(annotation_owners.items()):
        if len(owners) > 1:
            add("error", "annotation_reused", "An annotation source is registered by multiple forms.", form_ids=sorted(owners))

    all_pages: list[dict[str, Any]] = []
    for form in forms:
        try:
            all_pages.extend(page_hashes(root, form, require_files=require_files))
        except FileNotFoundError as error:
            add("error", "missing_page", str(error), form_id=form["form_id"])
    all_pages.sort(key=lambda item: (item["form_id"], item["page_number"], item["path"]))
    for index, first in enumerate(all_pages):
        for second in all_pages[index + 1:]:
            if first["form_id"] == second["form_id"]:
                continue
            details = {"first": first["path"], "second": second["path"], "forms": sorted([first["form_id"], second["form_id"]])}
            if first["sha256"] == second["sha256"]:
                add("error", "duplicate_page_hash", "Two forms contain a byte-identical page.", **details)
            else:
                similarity = hamming_similarity(first["perceptual_hash"], second["perceptual_hash"])
                if similarity >= 0.97:
                    add("warning", "near_duplicate_page", "Two forms have highly similar page images.", similarity=round(similarity, 6), **details)

    signatures: list[tuple[str, dict[str, int]]] = []
    for form in forms:
        truth_path = resolve(root, form["ground_truth_template"])
        if truth_path.is_file():
            try:
                signatures.append((form["form_id"], structural_signature(json.loads(truth_path.read_text(encoding="utf-8-sig")))))
            except (OSError, ValueError):
                pass
    signatures.sort(key=lambda item: item[0])
    for index, (first_id, first) in enumerate(signatures):
        for second_id, second in signatures[index + 1:]:
            keys = set(first) | set(second)
            dot = sum(first.get(key, 0) * second.get(key, 0) for key in keys)
            norm_first = math.sqrt(sum(value * value for value in first.values()))
            norm_second = math.sqrt(sum(value * value for value in second.values()))
            similarity = dot / (norm_first * norm_second) if norm_first and norm_second else 0.0
            if similarity >= 0.97:
                add(
                    "warning", "high_structural_similarity",
                    "Two forms have highly similar ground-truth region-type distributions.",
                    forms=sorted([first_id, second_id]), similarity=round(similarity, 6),
                )

    held_forms = [form for form in forms if normalize_split(form["split"]) == "held_out"]
    held_families = {form["form_family"] for form in held_forms}
    untouched = [form for form in held_forms if not form.get("inspected", False) and not form.get("used_for_tuning", False)]
    if not untouched:
        add("warning", "no_untouched_held_out_family", "No untouched held-out form family remains.")
    if held_forms and len(held_families) == 1:
        add("warning", "single_held_out_family", "All held-out forms belong to one family.", families=sorted(held_families))
    if len({form["form_family"] for form in forms}) >= 4 and len(held_families) < 2:
        add("warning", "insufficient_held_out_families", "Fewer than two held-out families are registered.", count=len(held_families))
    for form in held_forms:
        if form.get("inspected"):
            add("warning", "held_out_already_inspected", "Held-out form has already been inspected.", form_id=form["form_id"])
        if form.get("used_for_tuning"):
            add("error", "held_out_used_for_tuning", "Held-out form is marked as used for tuning.", form_id=form["form_id"])
    return sorted(findings, key=lambda item: (item["severity"], item["code"], json.dumps(item["details"], sort_keys=True)))


def assert_no_safety_errors(findings: Iterable[dict[str, Any]]) -> None:
    errors = [item for item in findings if item["severity"] == "error"]
    if errors:
        rendered = "\n".join(f"{item['code']}: {item['message']}" for item in errors)
        raise ManifestValidationError("Dataset safety validation failed:\n" + rendered)


def normalized_coordinate_errors(template: dict[str, Any]) -> list[str]:
    errors = []
    for page in template.get("pages", []):
        for field in page.get("fields", []):
            bbox = field.get("input_region", {}).get("bbox", [])
            if len(bbox) != 4 or any(not isinstance(value, (int, float)) or value < 0 or value > 1 for value in bbox):
                errors.append(f"{field.get('field_id', '<unknown>')}: invalid normalized bbox {bbox}")
            elif not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
                errors.append(f"{field.get('field_id', '<unknown>')}: non-positive bbox {bbox}")
    return errors


def structural_signature(template: dict[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for page in template.get("pages", []):
        for field in page.get("fields", []):
            counts[field.get("input_region", {}).get("region_type", "UNKNOWN")] += 1
    return dict(sorted(counts.items()))


def manifest_entry(config: dict[str, Any], checksum: str) -> dict[str, Any]:
    entry = {
        "form_id": config["form_id"],
        "form_family": config["form_family"],
        "version": config["version"],
        "split": normalize_split(config["split"]),
        "display_name": config["display_name"],
        "page_images": config["page_images"],
        "annotation_source": config["annotation_source"],
        "ground_truth_template": config["ground_truth_template"],
        "ground_truth_sha256": checksum,
        "predicted_template_output": config["predicted_template_output"],
        "number_of_pages": config["number_of_pages"],
        "languages": config["languages"],
        "annotation_profile": config["annotation_profile"],
        "checksum_status": "frozen",
        "notes": config["notes"],
        "template_name": config.get("template_name", config["display_name"]),
        "template_code": config.get("template_code", config["form_id"]),
        "document_class": config.get("document_class", config["form_family"]),
        "inspected": bool(config.get("inspected", False)),
        "used_for_tuning": bool(config.get("used_for_tuning", False)),
    }
    for key in ("frozen_evaluation_date", "evaluation_run_name"):
        if key in config:
            entry[key] = config[key]
    return entry
