from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from analyze_held_out_health import (  # noqa: E402
    GENERALIZATION_STATUSES,
    GEOMETRY_CATEGORIES,
    classify_generalization,
    isolated_non_geometry_errors,
    metric_gap,
)
from analyze_residual_geometry import load_page_stages  # noqa: E402
from evaluation_core import sha256_file  # noqa: E402


RUN = ROOT / "reports" / "life_checkbox_recovery_v1_held_out"
ANALYSIS = ROOT / "reports" / "held_out_health_analysis_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class HeldOutHealthAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not ANALYSIS.is_dir():
            raise AssertionError(f"Generate the held-out analysis first: {ANALYSIS}")
        cls.summary = json.loads((ANALYSIS / "summary.json").read_text(encoding="utf-8"))
        cls.false_negatives = read_csv(ANALYSIS / "false_negatives.csv")
        cls.false_positives = read_csv(ANALYSIS / "false_positives.csv")

    def test_all_held_out_false_negatives_are_included(self) -> None:
        source = read_csv(RUN / "unmatched_truth.csv")
        self.assertEqual(len(self.false_negatives), len(source))
        self.assertEqual(
            {(row["form_id"], row["ground_truth_field_id"]) for row in self.false_negatives},
            {(row["form_id"], row["truth_field_id"]) for row in source},
        )

    def test_all_held_out_false_positives_are_included(self) -> None:
        source = read_csv(RUN / "false_positive_predictions.csv")
        self.assertEqual(len(self.false_positives), len(source))
        self.assertEqual(
            {(row["form_id"], row["prediction_field_id"]) for row in self.false_positives},
            {(row["form_id"], row["prediction_field_id"]) for row in source},
        )

    def test_geometry_and_semantic_only_errors_are_separate(self) -> None:
        self.assertTrue(all(row["failure_category"] in GEOMETRY_CATEGORIES for row in self.false_negatives))
        matched = [row for row in read_csv(RUN / "per_field.csv") if row["status"] == "matched"]
        non_geometry = isolated_non_geometry_errors(matched)
        self.assertGreater(len(non_geometry.get("SEMANTIC_ONLY_ERROR", [])), 0)
        self.assertEqual(self.summary["non_geometry_only_errors"]["SEMANTIC_ONLY_ERROR"], len(non_geometry["SEMANTIC_ONLY_ERROR"]))

    def test_candidate_stage_disappearance_is_classified(self) -> None:
        self.assertTrue(all(row["failure_stage"] for row in self.false_negatives))
        self.assertTrue(all(row["failure_category"] for row in self.false_negatives))
        self.assertTrue(any(row["failure_stage"] == "candidate_filtering" for row in self.false_negatives))
        self.assertTrue(any(row["failure_stage"] == "evaluator_matching" for row in self.false_negatives))

    def test_health_version_metrics_are_compared_correctly(self) -> None:
        comparison = {row["form_id"]: row for row in read_csv(ANALYSIS / "health_version_comparison.csv")}
        self.assertAlmostEqual(float(comparison["health_insurance_claim"]["recall"]), 0.816327, places=6)
        self.assertAlmostEqual(float(comparison["health_insurance_claim_v2"]["recall"]), 0.4, places=6)
        self.assertEqual(int(comparison["health_insurance_claim_v2"]["input_line_fn"]), 20)
        self.assertEqual(int(comparison["health_insurance_claim"]["input_line_fn"]), 0)

    def test_development_to_held_out_gap(self) -> None:
        self.assertEqual(metric_gap(0.8849, 0.6346), 0.2503)
        self.assertAlmostEqual(self.summary["development_to_held_out_gap"], 0.2509 - 0.0006, places=4)

    def test_generalization_status_is_deterministic(self) -> None:
        known = {("INPUT_LINE", "DETECTED_BUT_REJECTED"): ["dev_field"]}
        first = classify_generalization("INPUT_LINE", "DETECTED_BUT_REJECTED", ("line_too_short",), known)
        second = classify_generalization("INPUT_LINE", "DETECTED_BUT_REJECTED", ("line_too_short",), known)
        self.assertEqual(first, second)
        self.assertIn(first[0], GENERALIZATION_STATUSES)

    def test_missing_held_out_diagnostics_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Required candidate diagnostic file is missing"):
                load_page_stages(Path(directory), 100, 100, {"pages": []}, 1)

    def test_output_ordering_is_deterministic(self) -> None:
        fn_keys = [(row["form_id"], int(row["page_number"]), row["ground_truth_field_id"]) for row in self.false_negatives]
        fp_keys = [(row["form_id"], int(row["page_number"]), row["prediction_field_id"]) for row in self.false_positives]
        self.assertEqual(fn_keys, sorted(fn_keys))
        self.assertEqual(fp_keys, sorted(fp_keys))

    def test_repeated_analysis_outputs_are_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "analysis"
            command = [
                sys.executable, str(SCRIPTS / "analyze_held_out_health.py"),
                "--run-dir", str(RUN),
                "--development-run", str(ROOT / "reports" / "life_checkbox_recovery_v1_dev"),
                "--output-dir", str(output),
            ]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            first = {
                path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in output.rglob("*") if path.is_file() and path.suffix in {".json", ".csv"}
            }
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            second = {
                path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in output.rglob("*") if path.is_file() and path.suffix in {".json", ".csv"}
            }
            self.assertEqual(first, second)

    def test_ground_truth_checksums_remain_unchanged(self) -> None:
        manifest = json.loads((ROOT / "configs" / "evaluation_manifest.json").read_text(encoding="utf-8"))
        held_out = [form for form in manifest["forms"] if form["form_id"] in {"health_insurance_claim", "health_insurance_claim_v2"}]
        for form in held_out:
            self.assertEqual(sha256_file(ROOT / form["ground_truth_template"]), form["ground_truth_sha256"])

    def test_production_prediction_files_remain_unchanged(self) -> None:
        for relative, expected in self.summary["prediction_integrity"]["checksums"].items():
            self.assertEqual(sha256_file(ROOT / relative), expected)


if __name__ == "__main__":
    unittest.main()
