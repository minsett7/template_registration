from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from dataset_management import (  # noqa: E402
    manifest_safety_findings,
    stable_json_bytes,
    validate_onboarding_config,
    write_stable_json,
)
from evaluation_core import (  # noqa: E402
    ChecksumMismatchError,
    ManifestValidationError,
    SchemaValidationError,
    read_json,
    sha256_file,
    validate_manifest,
    validate_template,
    verify_checksum,
)
from onboard_form_family import audit_annotation, ensure_source_files, register_entry  # noqa: E402
from report_dataset_inventory import build_inventory  # noqa: E402
from run_baseline_benchmark import filter_forms  # noqa: E402


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def form(form_id: str, family: str, version: str = "1.0", split: str = "development") -> dict:
    return {
        "form_id": form_id,
        "form_family": family,
        "version": version,
        "split": split,
        "page_images": [f"pages/{form_id}.png"],
        "annotation_source": f"annotations/{form_id}.json",
        "ground_truth_template": f"truth/{form_id}.json",
        "ground_truth_sha256": DIGEST_A,
        "predicted_template_output": f"predictions/{form_id}.json",
        "template_name": form_id,
        "template_code": form_id,
        "document_class": family,
        "number_of_pages": 1,
        "languages": ["en", "my"],
        "annotation_profile": form_id,
        "checksum_status": "frozen",
        "notes": "fixture",
    }


def manifest(forms: list[dict]) -> dict:
    return {
        "schema_version": "1.0.0",
        "checksum_algorithm": "sha256",
        "generator_script": "scripts/generator.py",
        "template_schema": "schemas/template.schema.json",
        "default_iou_threshold": 0.5,
        "forms": forms,
    }


def config() -> dict:
    return {
        "form_id": "new_claim",
        "form_family": "new_claim",
        "version": "1.0",
        "split": "validation",
        "display_name": "New Claim",
        "page_images": ["pages/one.png"],
        "annotation_source": "annotations/new.json",
        "ground_truth_template": "truth/new.json",
        "predicted_template_output": "predictions/new.json",
        "number_of_pages": 1,
        "languages": ["en", "my"],
        "annotation_profile": "new_claim",
        "checksum_status": "unfrozen",
        "notes": "fixture",
    }


class DatasetOnboardingTests(unittest.TestCase):
    def test_valid_new_form_onboarding_config(self) -> None:
        result = validate_onboarding_config(config())
        self.assertEqual(result["split"], "validation")

    def test_missing_page_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "annotations").mkdir()
            (root / "annotations/new.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "Missing page image"):
                ensure_source_files(root, config())

    def test_missing_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pages").mkdir()
            (root / "pages/one.png").write_bytes(b"page")
            with self.assertRaisesRegex(FileNotFoundError, "Missing annotation source"):
                ensure_source_files(root, config())

    def test_schema_invalid_converted_ground_truth(self) -> None:
        schema = read_json(ROOT / "schemas/template.schema.json")
        with self.assertRaises(SchemaValidationError):
            validate_template({}, schema, "converted fixture")

    def test_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truth.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ChecksumMismatchError):
                verify_checksum(path, DIGEST_A)

    def test_duplicate_form_id(self) -> None:
        with self.assertRaisesRegex(ManifestValidationError, "Duplicate form_id"):
            validate_manifest(manifest([form("same", "one"), form("same", "two")]))

    def test_duplicate_family_version(self) -> None:
        with self.assertRaisesRegex(ManifestValidationError, "Duplicate form_family/version"):
            validate_manifest(manifest([form("one", "family"), form("two", "family")]))

    def test_page_level_split_is_not_a_supported_shape(self) -> None:
        candidate = config()
        candidate["page_images"] = [{"path": "one.png", "split": "development"}]
        with self.assertRaisesRegex(ValueError, "page_images"):
            validate_onboarding_config(candidate)

    def test_family_leakage_development_to_held_out(self) -> None:
        candidate = manifest([form("one", "family", "1.0", "development"), form("two", "family", "2.0", "held_out")])
        findings = manifest_safety_findings(candidate, Path("."), require_files=False)
        self.assertTrue(any(item["code"] == "family_split_leakage" and item["severity"] == "error" for item in findings))

    def test_already_inspected_held_out_metadata(self) -> None:
        held = form("held", "held_family", split="held_out")
        held["inspected"] = True
        findings = manifest_safety_findings(manifest([held]), Path("."), require_files=False)
        self.assertTrue(any(item["code"] == "held_out_already_inspected" for item in findings))

    def test_frozen_ground_truth_cannot_be_overwritten(self) -> None:
        current = manifest([form("one", "family")])
        replacement = copy.deepcopy(current["forms"][0])
        replacement["ground_truth_sha256"] = DIGEST_B
        with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
            register_entry(current, replacement)

    def test_duplicate_page_hash_detection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pages").mkdir()
            image = np.full((20, 20, 3), 255, dtype=np.uint8)
            cv2.imwrite(str(root / "pages/shared.png"), image)
            first = form("one", "one")
            second = form("two", "two")
            first["page_images"] = ["pages/shared.png"]
            second["page_images"] = ["pages/shared.png"]
            findings = manifest_safety_findings(manifest([first, second]), root, require_files=True)
            self.assertTrue(any(item["code"] == "duplicate_page_hash" for item in findings))

    def test_validation_split_filtering_and_legacy_alias(self) -> None:
        forms = [form("dev", "dev"), form("valid", "valid", split="validation"), form("held", "held", split="held_out")]
        self.assertEqual([item["form_id"] for item in filter_forms(forms, "validation")], ["valid"])
        self.assertEqual([item["form_id"] for item in filter_forms(forms, "held-out")], ["held"])
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            filter_forms(forms, "mystery")

    def inventory_fixture(self, root: Path, form_ids: list[str]) -> tuple[dict, dict]:
        schema = read_json(ROOT / "schemas/template.schema.json")
        source_truth = ROOT / "examples/death_claim_template.json"
        truth_dir = root / "truth"
        pages_dir = root / "pages"
        annotations_dir = root / "annotations"
        truth_dir.mkdir(); pages_dir.mkdir(); annotations_dir.mkdir()
        forms = []
        for index, form_id in enumerate(form_ids):
            truth_path = truth_dir / f"{form_id}.json"
            shutil.copyfile(source_truth, truth_path)
            images = []
            for page in range(2):
                image_path = pages_dir / f"{form_id}_{page}.png"
                cv2.imwrite(str(image_path), np.full((20, 20, 3), 40 + index * 70 + page * 20, dtype=np.uint8))
                images.append(f"pages/{image_path.name}")
            entry = form(form_id, f"{form_id}_family")
            entry.update({
                "page_images": images, "number_of_pages": 2,
                "annotation_source": f"annotations/{form_id}.json",
                "ground_truth_template": f"truth/{form_id}.json",
                "ground_truth_sha256": sha256_file(truth_path),
            })
            (annotations_dir / f"{form_id}.json").write_text("[]", encoding="utf-8")
            forms.append(entry)
        return manifest(forms), schema

    def test_inventory_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate, schema = self.inventory_fixture(root, ["inventory_form"])
            result = build_inventory(candidate, root, schema)
            self.assertEqual(result["summary"], {"form_count": 1, "family_count": 1, "page_count": 2, "languages": ["en", "my"]})
            self.assertEqual(result["coverage"][0]["CHECKBOX"], 2)

    def test_inventory_ordering_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate, schema = self.inventory_fixture(root, ["zeta", "alpha"])
            first = build_inventory(candidate, root, schema)
            candidate["forms"].reverse()
            second = build_inventory(candidate, root, schema)
            self.assertEqual(stable_json_bytes(first), stable_json_bytes(second))

    def test_repeated_onboarding_validation_reports_are_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "annotation.json"
            annotation.write_text(json.dumps([{"data": {"page_number": 1}, "annotations": [{"result": []}]}]), encoding="utf-8")
            first_report = {"form_id": "fixture", "annotation_audit": audit_annotation(annotation)}
            first_path = root / "first.json"
            second_path = root / "second.json"
            write_stable_json(first_path, first_report)
            write_stable_json(second_path, {"annotation_audit": audit_annotation(annotation), "form_id": "fixture"})
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
