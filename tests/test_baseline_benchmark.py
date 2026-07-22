from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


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
from candidate_detection import (  # noqa: E402
    Candidate,
    REJECTION_DIVIDER,
    REJECTION_DUPLICATE,
    REJECTION_TABLE_GRID,
    REJECTION_TEXT_UNDERLINE,
    analyze_contours,
    analyze_horizontal_lines,
    filter_emitted_input_lines,
    merge_line_segments,
)
from run_baseline_benchmark import filter_forms, verify_required_files  # noqa: E402
from automatic_template_registration import detect_radio_circles  # noqa: E402
from checkbox_detection import (  # noqa: E402
    REJECTION_CHARACTER,
    REJECTION_OCR,
    REJECTION_TABLE,
    arbitrate_control_shape,
    calculate_control_shape_features,
    detect_checkboxes,
)
from analyze_residual_geometry import (  # noqa: E402
    Candidate as GeometryCandidate,
    analysis_sort_key,
    classify_failure,
    is_geometry_failure,
    load_page_stages,
    stable_id,
    write_reports,
)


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

    def test_filter_by_split_and_form_id(self) -> None:
        forms = [
            {"form_id": "dev", "split": "development"},
            {"form_id": "health_a", "split": "held_out"},
            {"form_id": "health_b", "split": "held_out"},
        ]
        self.assertEqual([item["form_id"] for item in filter_forms(forms, "development")], ["dev"])
        self.assertEqual(
            [item["form_id"] for item in filter_forms(forms, "held-out")],
            ["health_a", "health_b"],
        )
        self.assertEqual(
            [item["form_id"] for item in filter_forms(forms, "all", ["health_b"])],
            ["health_b"],
        )

    def test_unknown_filters_fail(self) -> None:
        forms = [{"form_id": "dev", "split": "development"}]
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            filter_forms(forms, "training")
        with self.assertRaisesRegex(ValueError, "Unknown form ID"):
            filter_forms(forms, "all", ["missing"])
        with self.assertRaisesRegex(ValueError, "selected no forms"):
            filter_forms(forms, "held-out", ["dev"])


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


class CandidateDetectionTests(unittest.TestCase):
    def test_adjacent_column_lines_do_not_merge(self) -> None:
        segments = [(80, 100, 190, 100), (210, 100, 320, 100)]
        boundaries = [(200, 60, 200, 150)]
        self.assertEqual(len(merge_line_segments(segments, 400, boundaries)), 2)

    def test_broken_fragments_of_one_line_merge(self) -> None:
        segments = [(50, 100, 145, 100), (153, 101, 260, 101)]
        self.assertEqual(merge_line_segments(segments, 400), [(50, 100, 260, 100)])

    def test_nested_fields_suppress_large_parent(self) -> None:
        image = np.full((500, 800, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (80, 80), (720, 360), (0, 0, 0), 2)
        cv2.rectangle(image, (120, 130), (330, 190), (0, 0, 0), 2)
        cv2.rectangle(image, (430, 230), (650, 290), (0, 0, 0), 2)
        analysis = analyze_contours(image)
        parents = [item for item in analysis["rejected"] if "contains_multiple_plausible_child_fields" in item.rejection_reasons]
        self.assertTrue(parents)
        self.assertTrue(all(item.predicted_region_type == "SECTION_CONTAINER" for item in parents))

    def test_section_container_not_emitted_as_field(self) -> None:
        image = np.full((400, 800, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (25, 100), (775, 190), (0, 0, 0), 2)
        analysis = analyze_contours(image)
        self.assertTrue(any(item.predicted_region_type == "SECTION_CONTAINER" for item in analysis["rejected"]))
        self.assertFalse(any(item.normalized_width > 0.74 for item in analysis["filtered"]))

    def test_grid_like_region_becomes_possible_table(self) -> None:
        image = np.full((500, 800, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (80, 80), (720, 400), (0, 0, 0), 2)
        for x in (240, 400, 560):
            cv2.line(image, (x, 80), (x, 400), (0, 0, 0), 2)
        for y in (160, 240, 320):
            cv2.line(image, (80, y), (720, y), (0, 0, 0), 2)
        analysis = analyze_contours(image)
        self.assertTrue(any(item.predicted_region_type == "POSSIBLE_TABLE" for item in analysis["rejected"]))

    def test_full_width_divider_is_not_input_line(self) -> None:
        image = np.full((300, 800, 3), 255, dtype=np.uint8)
        cv2.line(image, (30, 150), (770, 150), (0, 0, 0), 2)
        analysis = analyze_horizontal_lines(image)
        self.assertTrue(any(REJECTION_DIVIDER in item.rejection_reasons for item in analysis["rejected"]))
        self.assertFalse(any(item.normalized_width >= 0.72 for item in analysis["filtered"]))

    def test_line_inside_possible_table_is_rejected(self) -> None:
        image = np.full((400, 800, 3), 255, dtype=np.uint8)
        cv2.line(image, (180, 200), (620, 200), (0, 0, 0), 2)
        table = Candidate("table_1", "fixture", (100, 100, 700, 300), 800, 400, "POSSIBLE_TABLE", accepted=False)
        analysis = analyze_horizontal_lines(image, structural_candidates=[table])
        self.assertTrue(any(REJECTION_TABLE_GRID in item.rejection_reasons for item in analysis["rejected"]))

    def test_table_row_with_vertical_intersections_is_rejected(self) -> None:
        image = np.full((400, 800, 3), 255, dtype=np.uint8)
        cv2.line(image, (100, 200), (700, 200), (0, 0, 0), 2)
        for x in (220, 360, 500, 640):
            cv2.line(image, (x, 120), (x, 280), (0, 0, 0), 2)
        analysis = analyze_horizontal_lines(image)
        self.assertTrue(any(item.predicted_region_type == "POSSIBLE_TABLE" for item in analysis["rejected"]))

    def test_decorative_underline_overlapping_ocr_is_rejected(self) -> None:
        image = np.full((300, 600, 3), 255, dtype=np.uint8)
        cv2.line(image, (180, 150), (360, 150), (0, 0, 0), 2)
        analysis = analyze_horizontal_lines(image, text_boxes=[(180, 135, 360, 153)])
        self.assertTrue(any(REJECTION_TEXT_UNDERLINE in item.rejection_reasons for item in analysis["rejected"]))

    def test_valid_input_line_beside_label_remains_accepted(self) -> None:
        image = np.full((300, 600, 3), 255, dtype=np.uint8)
        cv2.line(image, (260, 150), (500, 150), (0, 0, 0), 2)
        analysis = analyze_horizontal_lines(image, text_boxes=[(100, 135, 235, 155)])
        self.assertTrue(any(item.accepted and item.predicted_region_type == "INPUT_LINE" for item in analysis["filtered"]))

    def test_duplicate_emitted_lines_keep_one(self) -> None:
        def emitted(field_id: str) -> dict:
            return {
                "field_id": field_id,
                "input_region": {"region_type": "INPUT_LINE", "bbox": [0.2, 0.4, 0.7, 0.45]},
            }

        kept, removed = filter_emitted_input_lines(
            [emitted("a"), emitted("b")],
            1000,
            1000,
            [],
            [],
            [],
        )
        self.assertEqual([item["field_id"] for item in kept], ["a"])
        self.assertEqual(removed[0]["rejection_reasons"], [REJECTION_DUPLICATE])

    def test_candidate_output_is_deterministic(self) -> None:
        image = np.full((300, 600, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (100, 80), (300, 135), (0, 0, 0), 2)
        cv2.line(image, (100, 210), (280, 210), (0, 0, 0), 2)
        first = analyze_contours(image)
        second = analyze_contours(image)
        first_json = json.dumps([item.to_dict() for item in first["merged"]], sort_keys=True)
        second_json = json.dumps([item.to_dict() for item in second["merged"]], sort_keys=True)
        self.assertEqual(first_json, second_json)


class ResidualGeometryAnalysisTests(unittest.TestCase):
    truth_bbox = (0.2, 0.2, 0.4, 0.4)

    @staticmethod
    def candidate(candidate_id: str, stage: str, bbox: tuple[float, float, float, float], region_type: str, reasons: tuple[str, ...] = ()) -> GeometryCandidate:
        return GeometryCandidate(candidate_id, stage, bbox, region_type, reasons)

    def classify(self, truth_type: str = "INPUT_LINE", **stages):
        empty = {key: [] for key in ("raw", "merged", "filtered", "rejected", "structural", "emitted")}
        empty.update(stages)
        return classify_failure(truth_type, self.truth_bbox, **empty)

    def test_no_nearby_candidate_is_not_detected(self) -> None:
        _, category, _, _ = self.classify(raw=[self.candidate("raw_1", "raw", (0.8, 0.8, 0.9, 0.9), "INPUT_LINE")])
        self.assertEqual(category, "NOT_DETECTED")

    def test_rejected_candidate_is_detected_but_rejected(self) -> None:
        rejected = self.candidate("line_1", "rejected", self.truth_bbox, "INPUT_LINE", ("TEXT_UNDERLINE",))
        _, category, evidence, _ = self.classify(rejected=[rejected])
        self.assertEqual(category, "DETECTED_BUT_REJECTED")
        self.assertEqual(evidence.rejection_reasons, ("TEXT_UNDERLINE",))

    def test_emitted_other_type_is_wrong_region_type(self) -> None:
        emitted = self.candidate("region_1", "emitted", self.truth_bbox, "TEXT_INPUT_BOX")
        _, category, _, _ = self.classify(emitted=[emitted])
        self.assertEqual(category, "WRONG_REGION_TYPE")

    def test_low_iou_filtered_candidate_is_bbox_failure(self) -> None:
        filtered = self.candidate("line_1", "filtered", (0.25, 0.2, 0.45, 0.4), "INPUT_LINE")
        _, category, _, _ = self.classify(filtered=[filtered])
        self.assertEqual(category, "BOUNDING_BOX_IOU_TOO_LOW")

    def test_section_suppression_category(self) -> None:
        section = self.candidate("box_1", "rejected", (0.1, 0.1, 0.5, 0.5), "SECTION_CONTAINER", ("contains_printed_text",))
        _, category, _, _ = self.classify("MULTILINE_BOX", rejected=[section])
        self.assertEqual(category, "SUPPRESSED_AS_SECTION_CONTAINER")

    def test_table_suppression_category(self) -> None:
        table = self.candidate("box_1", "rejected", (0.1, 0.1, 0.5, 0.5), "POSSIBLE_TABLE", ("grid_like_structure",))
        _, category, _, _ = self.classify("TABLE", rejected=[table])
        self.assertEqual(category, "SUPPRESSED_AS_POSSIBLE_TABLE")

    def test_relationship_only_record_is_not_geometry_false_negative(self) -> None:
        self.assertFalse(is_geometry_failure({"status": "matched", "relationship_correct": "False", "truth_region_type": "INPUT_LINE"}))
        emitted = self.candidate("line_1", "emitted", self.truth_bbox, "INPUT_LINE")
        _, category, _, _ = self.classify(emitted=[emitted])
        self.assertEqual(category, "RELATIONSHIP_ONLY_ERROR")

    def test_missing_diagnostic_files_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Required candidate diagnostic file is missing"):
                load_page_stages(Path(directory), 100, 100, {"pages": []}, 1)

    def test_report_ids_and_order_are_deterministic(self) -> None:
        self.assertEqual(stable_id("form", 1, "field"), stable_id("form", 1, "field"))
        self.assertNotEqual(stable_id("form", 1, "field"), stable_id("form", 2, "field"))
        rows = [
            {"form_id": "z", "page_number": 1, "ground_truth_field_id": "b"},
            {"form_id": "a", "page_number": 2, "ground_truth_field_id": "a"},
            {"form_id": "a", "page_number": 1, "ground_truth_field_id": "z"},
        ]
        self.assertEqual(
            [item["ground_truth_field_id"] for item in sorted(rows, key=analysis_sort_key)],
            ["z", "a", "b"],
        )

    def test_repeated_reports_are_byte_identical(self) -> None:
        row = {
            "analysis_id": stable_id("form", 1, "field"), "form_id": "form", "form_family": "family", "page_number": 1,
            "ground_truth_field_id": "field", "ground_truth_region_type": "INPUT_LINE", "ground_truth_bbox": "[0.2,0.2,0.4,0.4]",
            "nearest_raw_candidate_id": "", "nearest_raw_candidate_bbox": "", "nearest_raw_iou": "",
            "nearest_filtered_candidate_id": "", "nearest_filtered_candidate_bbox": "", "nearest_filtered_iou": "",
            "nearest_emitted_candidate_id": "", "nearest_emitted_candidate_bbox": "", "nearest_emitted_iou": "",
            "nearest_candidate_type": "", "failure_stage": "raw_detection", "failure_category": "NOT_DETECTED", "rejection_reasons": "",
            "inside_possible_table": False, "inside_section_container": False, "column_id": "", "nearby_ocr_text": "", "nearby_ocr_distance": "",
            "recommended_fix_group": "LIFE_INPUT_LINE_RECOVERY", "diagnostic_notes": "No candidate.",
        }
        detail = {"analysis_id": row["analysis_id"], "form_id": "form", "page_number": 1, "ground_truth_field_id": "field", "stage": "raw"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "analysis"
            output.mkdir()
            write_reports(output, [copy.deepcopy(row)], [copy.deepcopy(detail)], {"form": "abc"})
            first = {path.name: path.read_bytes() for path in output.iterdir() if path.suffix in {".json", ".csv"}}
            write_reports(output, [copy.deepcopy(row)], [copy.deepcopy(detail)], {"form": "abc"})
            second = {path.name: path.read_bytes() for path in output.iterdir() if path.suffix in {".json", ".csv"}}
            self.assertEqual(first, second)

    def test_development_ground_truth_checksums_match_manifest(self) -> None:
        manifest = json.loads((ROOT / "configs" / "evaluation_manifest.json").read_text(encoding="utf-8"))
        development = [item for item in manifest["forms"] if item["split"] == "development"]
        self.assertEqual(len(development), 3)
        for form in development:
            self.assertEqual(sha256_file(ROOT / form["ground_truth_template"]), form["ground_truth_sha256"])


class CheckboxDetectionTests(unittest.TestCase):
    @staticmethod
    def canvas() -> np.ndarray:
        return np.full((1000, 1000, 3), 255, dtype=np.uint8)

    def test_clean_empty_square_is_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (142, 182), (0, 0, 0), 2)
        result = detect_checkboxes(image)
        self.assertEqual(len(result["filtered"]), 1)

    def test_loose_ocr_box_does_not_reject_square_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (142, 182), (0, 0, 0), 2)
        result = detect_checkboxes(image, ocr_items=[("option", (116, 156, 205, 187))])
        self.assertEqual(len(result["filtered"]), 1)
        self.assertTrue(result["filtered"][0].features["ocr_likely_adjacent_option_text"])

    def test_ocr_touching_border_is_not_hard_rejection(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (142, 182), (0, 0, 0), 2)
        result = detect_checkboxes(image, ocr_items=[("edge", (116, 158, 123, 184))])
        self.assertEqual(len(result["filtered"]), 1)
        self.assertTrue(result["filtered"][0].features["ocr_border_only_overlap"])

    def test_adjacent_option_ocr_may_slightly_overlap_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (142, 182), (0, 0, 0), 2)
        result = detect_checkboxes(image, ocr_items=[("Home", (139, 158, 205, 185))])
        self.assertEqual(len(result["filtered"]), 1)
        self.assertTrue(result["filtered"][0].features["ocr_likely_adjacent_option_text"])

    def test_ocr_centered_inside_ink_rejects_text_glyph(self) -> None:
        image = self.canvas()
        cv2.putText(image, "O", (120, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        result = detect_checkboxes(image, ocr_items=[("O", (118, 160, 142, 188))])
        self.assertEqual(result["filtered"], [])
        self.assertTrue(any(REJECTION_OCR in item.rejection_reasons for item in result["rejected"]))

    @staticmethod
    def shape_for(image: np.ndarray) -> dict[str, float | int]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        x, y, width, height = cv2.boundingRect(contour)
        return calculate_control_shape_features(contour, (x, y, x + width, y + height))

    def test_square_scores_higher_as_checkbox_than_radio(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (144, 184), (0, 0, 0), 2)
        result = arbitrate_control_shape(self.shape_for(image), 1.0, 1.0, 1.0, 1.0, True)
        self.assertGreater(result["checkbox_score"], result["radio_score"])
        self.assertEqual(result["selected_control_type"], "CHECKBOX")

    def test_circle_scores_higher_as_radio_than_checkbox(self) -> None:
        image = self.canvas()
        cv2.circle(image, (132, 172), 12, (0, 0, 0), 2)
        result = arbitrate_control_shape(self.shape_for(image), 1.0, 1.0, 1.0, 1.0, True)
        self.assertGreater(result["radio_score"], result["checkbox_score"])
        self.assertEqual(result["selected_control_type"], "RADIO_CONTROL_CANDIDATE")

    def test_ambiguous_control_arbitration_is_deterministic(self) -> None:
        image = self.canvas()
        cv2.ellipse(image, (132, 172), (12, 10), 0, 0, 360, (0, 0, 0), 2)
        shape = self.shape_for(image)
        first = arbitrate_control_shape(shape, 0.9, 0.8, 1.0, 0.9, False)
        second = arbitrate_control_shape(shape, 0.9, 0.8, 1.0, 0.9, False)
        self.assertEqual(first, second)

    def test_rectangular_text_field_is_not_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (100, 160), (360, 205), (0, 0, 0), 2)
        self.assertEqual(detect_checkboxes(image)["filtered"], [])

    def test_table_cell_is_not_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (142, 182), (0, 0, 0), 2)
        result = detect_checkboxes(image, possible_tables=[(80, 100, 500, 500)])
        self.assertEqual(result["filtered"], [])
        self.assertTrue(any(REJECTION_TABLE in item.rejection_reasons for item in result["rejected"]))

    def test_character_box_group_is_rejected(self) -> None:
        image = self.canvas()
        for x in (100, 130, 160, 190):
            cv2.rectangle(image, (x, 160), (x + 20, 180), (0, 0, 0), 2)
        result = detect_checkboxes(image)
        self.assertEqual(result["filtered"], [])
        self.assertTrue(any(REJECTION_CHARACTER in item.rejection_reasons for item in result["rejected"]))

    def test_small_broken_border_is_detected(self) -> None:
        image = self.canvas()
        cv2.line(image, (120, 160), (130, 160), (0, 0, 0), 2)
        cv2.line(image, (134, 160), (142, 160), (0, 0, 0), 2)
        cv2.line(image, (120, 160), (120, 182), (0, 0, 0), 2)
        cv2.line(image, (142, 160), (142, 182), (0, 0, 0), 2)
        cv2.line(image, (120, 182), (142, 182), (0, 0, 0), 2)
        self.assertTrue(detect_checkboxes(image)["filtered"])

    def test_printed_o_glyph_is_rejected(self) -> None:
        image = self.canvas()
        cv2.putText(image, "O", (120, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        result = detect_checkboxes(image, ocr_items=[("O", (118, 160, 142, 188))])
        self.assertEqual(result["filtered"], [])
        self.assertTrue(any(REJECTION_OCR in item.rejection_reasons for item in result["rejected"]))

    def test_inner_outer_contours_produce_one_checkbox(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (120, 160), (144, 184), (0, 0, 0), 3)
        result = detect_checkboxes(image)
        self.assertEqual(len(result["filtered"]), 1)

    def test_checkbox_without_ocr_label_remains_accepted(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (220, 260), (242, 282), (0, 0, 0), 2)
        result = detect_checkboxes(image, ocr_items=[])
        self.assertEqual(len(result["filtered"]), 1)

    def test_similar_nearby_controls_are_grouped(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (100, 200), (122, 222), (0, 0, 0), 2)
        cv2.rectangle(image, (260, 200), (282, 222), (0, 0, 0), 2)
        result = detect_checkboxes(image)
        self.assertEqual(len(result["filtered"]), 2)
        self.assertEqual(len(result["groups"]), 1)

    def test_vehicle_checkbox_fixture_remains_detected(self) -> None:
        source = cv2.imread(str(ROOT / "data" / "Vehicle Damage Claim Form - Page(2).png"))
        self.assertIsNotNone(source)
        fixture = np.full_like(source, 255)
        fixture[920:965, 610:665] = source[920:965, 610:665]
        result = detect_checkboxes(fixture)
        self.assertTrue(any(item.bbox[0] <= 624 <= item.bbox[2] and item.bbox[1] <= 930 <= item.bbox[3] for item in result["filtered"]))

    def assert_development_checkbox_matches(self, image_path: Path, truth_path: Path, page_number: int, expected: int) -> None:
        image = cv2.imread(str(image_path))
        self.assertIsNotNone(image)
        result = detect_checkboxes(image, radio_circles=detect_radio_circles(image))
        height, width = image.shape[:2]
        predicted = [
            (item.bbox[0] / width, item.bbox[1] / height, item.bbox[2] / width, item.bbox[3] / height)
            for item in result["filtered"]
        ]
        template = json.loads(truth_path.read_text(encoding="utf-8"))
        page = next(item for item in template["pages"] if item["page_number"] == page_number)
        truth = [tuple(field["input_region"]["bbox"]) for field in page["fields"] if field["input_region"]["region_type"] == "CHECKBOX"]
        matched = sum(any(self.normalized_iou(expected_box, actual_box) >= 0.4 for actual_box in predicted) for expected_box in truth)
        self.assertEqual((len(truth), matched), (expected, expected))

    @staticmethod
    def normalized_iou(first, second) -> float:
        overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
        first_area = (first[2] - first[0]) * (first[3] - first[1])
        second_area = (second[2] - second[0]) * (second[3] - second[1])
        return overlap / max(1e-12, first_area + second_area - overlap)

    def test_vehicle_seven_checkbox_regions_remain_detectable(self) -> None:
        self.assert_development_checkbox_matches(
            ROOT / "data" / "Vehicle Damage Claim Form - Page(2).png",
            ROOT / "examples" / "vehicle_damage_claim_template.json",
            2,
            7,
        )

    def test_fire_eleven_checkbox_regions_remain_detectable(self) -> None:
        self.assert_development_checkbox_matches(
            ROOT / "data" / "evaluation_pages" / "fire_insurance_claim_page_1.png",
            ROOT / "examples" / "fire_insurance_claim_template.json",
            1,
            11,
        )

    def test_checkbox_results_are_deterministic(self) -> None:
        image = self.canvas()
        cv2.rectangle(image, (100, 200), (122, 222), (0, 0, 0), 2)
        cv2.rectangle(image, (260, 200), (282, 222), (0, 0, 0), 2)
        first = detect_checkboxes(image)
        second = detect_checkboxes(image)
        serialize = lambda result: json.dumps(
            {
                "raw": [item.to_dict() for item in result["raw"]],
                "groups": result["groups"],
            },
            sort_keys=True,
        )
        self.assertEqual(serialize(first), serialize(second))


if __name__ == "__main__":
    unittest.main()
