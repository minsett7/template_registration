import tempfile
import unittest
from pathlib import Path

from PIL import Image

from inference.predict_layout import (
    build_layout_regions,
    convert_boxes,
    prepare_pages,
    sanitize_document_id,
)


class CpuLayoutInferenceTest(unittest.TestCase):
    def test_sanitize_document_id(self):
        self.assertEqual(
            sanitize_document_id("Health claim (new)"),
            "Health_claim_new",
        )

    def test_convert_boxes_preserves_semantic_and_fillable_classes(self):
        boxes = [
            {
                "cls_id": 0,
                "label": "form_title",
                "score": 0.8,
                "coordinate": [10, 10, 200, 50],
                "polygon_points": [
                    [10, 10],
                    [200, 10],
                    [200, 50],
                    [10, 50],
                ],
                "order": 0,
            },
            {
                "cls_id": 5,
                "label": "text_input_box",
                "score": 0.9,
                "coordinate": [20, 60, 300, 100],
                "order": None,
            },
        ]
        detections = convert_boxes(
            boxes,
            "page_001",
            400,
            200,
            {index: index + 1 for index in range(13)},
        )
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["class_name"], "form_title")
        self.assertEqual(detections[1]["class_name"], "text_input_box")
        self.assertEqual(
            detections[1]["bbox_normalized"],
            [0.05, 0.3, 0.75, 0.5],
        )
        self.assertEqual(detections[1]["read_order"], 1)

        regions = build_layout_regions(detections, "page_001")
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["region_type"], "TEXT_INPUT_BOX")

    def test_table_cell_gets_parent_table(self):
        detections = [
            {
                "class_name": "table",
                "bbox_px": [10, 10, 300, 300],
                "polygon_px": [
                    [10, 10],
                    [300, 10],
                    [300, 300],
                    [10, 300],
                ],
                "confidence": 0.9,
                "read_order": 1,
            },
            {
                "class_name": "table_cell",
                "bbox_px": [20, 20, 100, 80],
                "polygon_px": [
                    [20, 20],
                    [100, 20],
                    [100, 80],
                    [20, 80],
                ],
                "confidence": 0.85,
                "read_order": 2,
            },
        ]
        regions = build_layout_regions(detections, "page_001")
        self.assertEqual(
            regions[1]["parent_region_id"],
            regions[0]["region_id"],
        )

    def test_prepare_single_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.jpg"
            pages = root / "pages"
            Image.new("RGB", (320, 240), "white").save(source)

            input_type, rendered = prepare_pages(source, pages, 144)

            self.assertEqual(input_type, "image")
            self.assertEqual(len(rendered), 1)
            self.assertEqual(rendered[0].name, "page_001.png")
            with Image.open(rendered[0]) as image:
                self.assertEqual(image.size, (320, 240))


if __name__ == "__main__":
    unittest.main()
