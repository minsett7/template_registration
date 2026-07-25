#!/usr/bin/env python3
"""Generate deterministic inventory reports from the evaluation manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from dataset_management import manifest_safety_findings, resolve
from evaluation_core import normalize_split, read_json, validate_manifest, validate_template, verify_checksum


ROOT = Path(__file__).resolve().parents[1]
FEATURES = (
    "INPUT_LINE", "TEXT_INPUT_BOX", "MULTILINE_BOX", "CHECKBOX",
    "RADIO_GROUP", "TABLE", "SIGNATURE_AREA",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs" / "evaluation_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "dataset_inventory")
    return parser.parse_args()


def write_csv(path: Path, columns: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def form_features(template: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for page in template["pages"]:
        for field in page["fields"]:
            counts[field["input_region"]["region_type"]] += 1
    return counts


def build_inventory(manifest: dict[str, Any], root: Path, schema: dict[str, Any]) -> dict[str, Any]:
    forms = validate_manifest(manifest)
    form_rows = []
    coverage_rows = []
    family_data: dict[str, dict[str, Any]] = defaultdict(lambda: {"forms": [], "splits": set(), "pages": 0})
    split_data: dict[str, dict[str, Any]] = defaultdict(lambda: {"forms": 0, "families": set(), "pages": 0})
    all_languages: set[str] = set()
    for form in sorted(forms, key=lambda item: item["form_id"]):
        truth_path = resolve(root, form["ground_truth_template"])
        verify_checksum(truth_path, form["ground_truth_sha256"])
        template = read_json(truth_path)
        validate_template(template, schema, f"ground truth {form['form_id']}")
        counts = form_features(template)
        split = normalize_split(form["split"])
        languages = form.get("languages", template.get("languages", []))
        all_languages.update(languages)
        bordered = counts["TEXT_INPUT_BOX"] + counts["MULTILINE_BOX"]
        unbordered = counts["INPUT_LINE"]
        form_rows.append({
            "form_id": form["form_id"], "form_family": form["form_family"],
            "version": form.get("version", ""), "split": split,
            "display_name": form.get("display_name", form["template_name"]),
            "pages": len(form["page_images"]), "languages": ";".join(sorted(languages)),
            "inspected": bool(form.get("inspected", False)),
            "used_for_tuning": bool(form.get("used_for_tuning", False)),
            "bordered_fields": bordered, "unbordered_fields": unbordered,
        })
        coverage_rows.append({
            "form_id": form["form_id"], **{feature: counts[feature] for feature in FEATURES},
            "bordered_fields": bordered, "unbordered_fields": unbordered,
        })
        family = family_data[form["form_family"]]
        family["forms"].append(form["form_id"])
        family["splits"].add(split)
        family["pages"] += len(form["page_images"])
        split_record = split_data[split]
        split_record["forms"] += 1
        split_record["families"].add(form["form_family"])
        split_record["pages"] += len(form["page_images"])
    family_rows = [
        {"form_family": family, "form_count": len(value["forms"]), "pages": value["pages"],
         "splits": ";".join(sorted(value["splits"])), "form_ids": ";".join(sorted(value["forms"]))}
        for family, value in sorted(family_data.items())
    ]
    split_rows = [
        {"split": split, "form_count": value["forms"], "family_count": len(value["families"]), "pages": value["pages"]}
        for split, value in sorted(split_data.items())
    ]
    duplicate_rows = [item for item in manifest_safety_findings(manifest, root, require_files=True) if "duplicate" in item["code"] or "similar" in item["code"]]
    flattened_duplicates = [
        {"severity": item["severity"], "code": item["code"], "message": item["message"],
         "details": json.dumps(item["details"], ensure_ascii=False, sort_keys=True)}
        for item in duplicate_rows
    ]
    return {
        "summary": {
            "form_count": len(form_rows), "family_count": len(family_rows),
            "page_count": sum(item["pages"] for item in form_rows),
            "languages": sorted(all_languages),
        },
        "forms": form_rows, "families": family_rows, "splits": split_rows,
        "coverage": coverage_rows, "duplicates": flattened_duplicates,
    }


def write_inventory(output: Path, inventory: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "forms.csv", ["form_id", "form_family", "version", "split", "display_name", "pages", "languages", "inspected", "used_for_tuning", "bordered_fields", "unbordered_fields"], inventory["forms"])
    write_csv(output / "families.csv", ["form_family", "form_count", "pages", "splits", "form_ids"], inventory["families"])
    write_csv(output / "split_summary.csv", ["split", "form_count", "family_count", "pages"], inventory["splits"])
    write_csv(output / "feature_coverage.csv", ["form_id", *FEATURES, "bordered_fields", "unbordered_fields"], inventory["coverage"])
    write_csv(output / "duplicate_checks.csv", ["severity", "code", "message", "details"], inventory["duplicates"])
    summary = inventory["summary"]
    lines = [
        "# Dataset inventory", "",
        f"- Forms: {summary['form_count']}",
        f"- Unique families: {summary['family_count']}",
        f"- Pages: {summary['page_count']}",
        f"- Languages: {', '.join(summary['languages'])}", "",
        "## Split summary", "", "| Split | Forms | Families | Pages |", "|---|---:|---:|---:|",
    ]
    lines.extend(f"| `{row['split']}` | {row['form_count']} | {row['family_count']} | {row['pages']} |" for row in inventory["splits"])
    lines.extend(["", "## Feature coverage", "", "| Form | " + " | ".join(FEATURES) + " | Bordered | Unbordered |", "|---|" + "---:|" * (len(FEATURES) + 2)])
    lines.extend(
        "| `" + row["form_id"] + "` | " + " | ".join(str(row[item]) for item in FEATURES) + f" | {row['bordered_fields']} | {row['unbordered_fields']} |"
        for row in inventory["coverage"]
    )
    lines.extend(["", f"Duplicate/near-duplicate warnings: {len(inventory['duplicates'])}", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        manifest = read_json(args.manifest.resolve())
        schema = read_json(resolve(ROOT, manifest["template_schema"]))
        inventory = build_inventory(manifest, ROOT, schema)
        write_inventory(args.output_dir.resolve(), inventory)
        print(f"Dataset inventory: {args.output_dir.resolve()}")
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
