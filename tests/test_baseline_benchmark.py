from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluation_core import (  # noqa: E402
    ChecksumMismatchError,
    ManifestValidationError,
    SchemaValidationError,
    aggregate_by_family,
    aggregate_results,
    evaluate_templates,
    sha256_file,
    validate_manifest,
    validate_template,
    verify_checksum,
)
from run_baseline_benchmark import verify_required_files  # noqa: E402


def valid_manifest() -> dict:
    return {
        "schema_version": "1.0.0",
        "checksum_algorithm": "sha256",
        "generator_script": "scripts/generator.py",
        "template_schema": "schemas/template.schema.json",
        "default_iou_threshold": 0.5,
        "forms": [
            {
                "form_id": "sample_form",
                "form_family": "sample_family",
                "split": "development",
                "page_images": ["data/page_1.png"],
                "annotation_source": "data/annotation.json",
                "ground_truth_template": "examples/truth.json",
                "ground_truth_sha256": "0" * 64,
                "predicted_template_output": "artifacts/prediction.json",
                "template_name": "Sample",
                "template_code": "sample_form",
                "document_class": "sample_form",
            }
        ],
    }


def fake_evaluation(predicted: int, truth: int, matched: int, iou_sum: float, agreement: int) -> dict:
    denominator = predicted + truth
    metrics = {
        "predicted_field_count": predicted,
        "ground_truth_field_count": truth,
        "matched_field_count": matched,
        "region_precision": round(matched / predicted, 6) if predicted else 0.0,
        "region_recall": round(matched / truth, 6) if truth else 0.0,
        "region_f1": round(2 * matched / denominator, 6) if denominator else 0.0,
        "mean_matched_iou": round(iou_sum / matched, 6) if matched else 0.0,
        "region_type_accuracy": round(agreement / matched, 6) if matched else 0.0,
        "relationship_accuracy": round(agreement / matched, 6) if matched else 0.0,
        "field_type_accuracy": round(agreement / matched, 6) if matched else 0.0,
        "key_exact_accuracy": round(agreement / matched, 6) if matched else 0.0,
        "semantic_class_accuracy": round(agreement / matched, 6) if matched else 0.0,
        "label_text_accuracy_at_0_8": round(agreement / matched, 6) if matched else 0.0,
    }
    return {
        "metrics": metrics,
        "agreement_counts": {
            "region_type": agreement,
            "relationship": agreement,
            "field_type": agreement,
            "key": agreement,
            "semantic_class": agreement,
            "label_text": agreement,
        },
        "matched_iou_sum": iou_sum,
    }


def field(field_id: str, key: str, bbox: list[float]) -> dict:
    return {
        "field_id": field_id,
        "key": key,
        "label": {
            "label_id": f"label_{field_id}",
            "primary_text": key.replace("_", " "),
            "primary_language": "en",
            "semantic_class": "FIELD_LABEL",
            "bbox": bbox,
        },
        "input_region": {"region_id": f"region_{field_id}", "region_type": "INPUT_LINE", "bbox": bbox},
        "relationship": {"relationship_id": f"rel_{field_id}", "type": "BELOW", "confidence": 1.0},
        "field_type": "text",
    }


def template(fields: list[dict]) -> dict:
    return {"pages": [{"page_number": 1, "fields": fields}]}


class ManifestTests(unittest.TestCase):
    def test_manifest_validation(self) -> None:
        forms = validate_manifest(valid_manifest())
        self.assertEqual(forms[0]["form_id"], "sample_form")
        invalid = valid_manifest()
        invalid["forms"][0]["split"] = "test"
        with self.assertRaises(ManifestValidationError):
            validate_manifest(invalid)

    def test_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError) as context:
                verify_required_files(Path(directory), valid_manifest()["forms"])
            self.assertIn("page_images[0]", str(context.exception))


class IntegrityTests(unittest.TestCase):
    def test_schema_invalid_prediction(self) -> None:
        schema = json.loads((ROOT / "schemas" / "template.schema.json").read_text(encoding="utf-8"))
        with self.assertRaises(SchemaValidationError):
            validate_template({}, schema, "prediction fixture")

    def test_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truth.json"
            path.write_text("{}\n", encoding="utf-8")
            digest = sha256_file(path)
            self.assertEqual(verify_checksum(path, digest), digest)
            path.write_text('{"changed": true}\n', encoding="utf-8")
            with self.assertRaises(ChecksumMismatchError):
                verify_checksum(path, digest)


class AggregateTests(unittest.TestCase):
    def test_aggregate_metric_calculations(self) -> None:
        first = fake_evaluation(2, 4, 2, 1.4, 1)
        second = fake_evaluation(3, 2, 1, 0.6, 1)
        result = aggregate_results([first, second])
        self.assertEqual(result["micro"]["predicted_field_count"], 5)
        self.assertEqual(result["micro"]["ground_truth_field_count"], 6)
        self.assertEqual(result["micro"]["matched_field_count"], 3)
        self.assertAlmostEqual(result["micro"]["region_precision"], 0.6, places=6)
        self.assertAlmostEqual(result["micro"]["region_recall"], 0.5, places=6)
        self.assertAlmostEqual(result["micro"]["region_f1"], 6 / 11, places=6)
        self.assertAlmostEqual(result["micro"]["mean_matched_iou"], 2 / 3, places=6)
        self.assertAlmostEqual(result["micro"]["key_exact_accuracy"], 2 / 3, places=6)

    def test_family_grouping(self) -> None:
        health_one = fake_evaluation(2, 2, 1, 0.6, 1)
        health_two = fake_evaluation(3, 3, 2, 1.4, 1)
        fire = fake_evaluation(1, 1, 1, 0.8, 1)
        grouped = aggregate_by_family([
            {"form_family": "health", "evaluation": health_one},
            {"form_family": "health", "evaluation": health_two},
            {"form_family": "fire", "evaluation": fire},
        ])
        self.assertEqual(list(grouped), ["fire", "health"])
        self.assertEqual(grouped["health"]["form_count"], 2)
        self.assertEqual(grouped["health"]["micro"]["matched_field_count"], 3)


class DeterminismTests(unittest.TestCase):
    def test_repeated_evaluation_is_deterministic(self) -> None:
        truth = template([
            field("truth_a", "alpha", [0.1, 0.1, 0.3, 0.2]),
            field("truth_b", "beta", [0.5, 0.5, 0.8, 0.7]),
        ])
        prediction = template([
            field("prediction_a", "alpha", [0.1, 0.1, 0.3, 0.2]),
            field("prediction_b", "wrong_key", [0.52, 0.5, 0.8, 0.7]),
        ])
        first = evaluate_templates(copy.deepcopy(prediction), copy.deepcopy(truth), 0.5)
        second = evaluate_templates(copy.deepcopy(prediction), copy.deepcopy(truth), 0.5)
        self.assertEqual(
            json.dumps(first, sort_keys=True, ensure_ascii=False),
            json.dumps(second, sort_keys=True, ensure_ascii=False),
        )


if __name__ == "__main__":
    unittest.main()
