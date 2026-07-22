"""Deterministic OpenCV candidate extraction for template registration.

This module intentionally stops at visual candidate geometry.  It does not
assign business keys, semantic classes, or final field relationships.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np


BBox = tuple[int, int, int, int]

DETECTOR_V2_PARAMETERS = {
    "contour_field_min_width_px": 145,
    "contour_field_min_height_px": 35,
    "contour_field_max_normalized_height": 0.065,
    "multiline_min_normalized_height": 0.042,
    "nested_parent_min_children": 2,
    "cross_column_min_normalized_width": 0.34,
    "oversized_min_normalized_width": 0.74,
    "oversized_min_normalized_area": 0.055,
    "line_collinear_y_tolerance_px": 3,
    "line_merge_max_normalized_gap": 0.018,
    "full_width_divider_min_normalized_length": 0.72,
}


@dataclass
class Candidate:
    candidate_id: str
    source_detector: str
    bbox: BBox
    page_width: int
    page_height: int
    predicted_region_type: str
    accepted: bool = True
    rejection_reasons: list[str] = field(default_factory=list)
    parent_candidate_ids: list[str] = field(default_factory=list)
    child_candidate_ids: list[str] = field(default_factory=list)
    thickness: int = 1

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def normalized_width(self) -> float:
        return self.width / max(1, self.page_width)

    @property
    def normalized_height(self) -> float:
        return self.height / max(1, self.page_height)

    @property
    def normalized_area(self) -> float:
        return self.normalized_width * self.normalized_height

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(1, self.height)

    @property
    def normalized_bbox(self) -> list[float]:
        x1, y1, x2, y2 = self.bbox
        return [
            round(max(0, min(self.page_width, x1)) / max(1, self.page_width), 6),
            round(max(0, min(self.page_height, y1)) / max(1, self.page_height), 6),
            round(max(0, min(self.page_width, x2)) / max(1, self.page_width), 6),
            round(max(0, min(self.page_height, y2)) / max(1, self.page_height), 6),
        ]

    def reject(self, reason: str, region_type: str | None = None) -> None:
        self.accepted = False
        if reason not in self.rejection_reasons:
            self.rejection_reasons.append(reason)
            self.rejection_reasons.sort()
        if region_type:
            self.predicted_region_type = region_type

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "source_detector": self.source_detector,
            "pixel_bbox": list(self.bbox),
            "normalized_bbox": self.normalized_bbox,
            "width": self.width,
            "height": self.height,
            "normalized_width": round(self.normalized_width, 6),
            "normalized_height": round(self.normalized_height, 6),
            "normalized_area": round(self.normalized_area, 6),
            "aspect_ratio": round(self.aspect_ratio, 6),
            "thickness": self.thickness,
            "predicted_region_type": self.predicted_region_type,
            "accepted": self.accepted,
            "rejection_reasons": sorted(self.rejection_reasons),
            "parent_candidate_ids": sorted(self.parent_candidate_ids),
            "child_candidate_ids": sorted(self.child_candidate_ids),
        }


def containment_ratio(inner: BBox, outer: BBox) -> float:
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    intersection = max(0, min(ix2, ox2) - max(ix1, ox1)) * max(0, min(iy2, oy2) - max(iy1, oy1))
    inner_area = max(1, (ix2 - ix1) * (iy2 - iy1))
    return intersection / inner_area


def _overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> int:
    return max(0, min(first_end, second_end) - max(first_start, second_start))


def _vertical_segments(binary: np.ndarray) -> list[BBox]:
    height, width = binary.shape[:2]
    kernel_height = max(18, height // 45)
    mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((kernel_height, 1), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: list[BBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h >= kernel_height and w <= max(8, width // 100):
            segments.append((x + w // 2, y, x + w // 2, y + h))
    return sorted(segments, key=lambda item: (item[0], item[1], item[3]))


def _horizontal_segments(binary: np.ndarray) -> list[BBox]:
    height, width = binary.shape[:2]
    kernel_width = max(35, width // 35)
    mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, kernel_width), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: list[BBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= kernel_width and h <= max(8, height // 100):
            segments.append((x, y + h // 2, x + w, y + h // 2))
    return sorted(segments, key=lambda item: (item[1], item[0], item[2]))


def detect_column_boundaries(image: np.ndarray) -> list[BBox]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)[1]
    return _vertical_segments(binary)


def _crossing_boundaries(bbox: BBox, boundaries: Sequence[BBox]) -> list[BBox]:
    x1, y1, x2, y2 = bbox
    result = []
    for boundary in boundaries:
        x, by1, _, by2 = boundary
        if x1 + 12 < x < x2 - 12 and _overlap(y1, y2, by1, by2) >= max(10, (y2 - y1) * 0.55):
            result.append(boundary)
    return result


def _grid_counts(bbox: BBox, horizontal: Sequence[BBox], vertical: Sequence[BBox]) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    h_count = sum(1 for hx1, hy, hx2, _ in horizontal if y1 - 3 <= hy <= y2 + 3 and _overlap(x1, x2, hx1, hx2) >= (x2 - x1) * 0.55)
    v_count = sum(1 for vx, vy1, _, vy2 in vertical if x1 - 3 <= vx <= x2 + 3 and _overlap(y1, y2, vy1, vy2) >= (y2 - y1) * 0.55)
    return h_count, v_count


def _word_overlap_count(bbox: BBox, word_boxes: Sequence[BBox]) -> int:
    x1, y1, x2, y2 = bbox
    return sum(
        1
        for wx1, wy1, wx2, wy2 in word_boxes
        if x1 + 3 <= (wx1 + wx2) / 2 <= x2 - 3 and y1 + 3 <= (wy1 + wy2) / 2 <= y2 - 3
    )


def analyze_contours(image: np.ndarray, word_boxes: Sequence[BBox] = ()) -> dict[str, list[Candidate]]:
    """Extract, classify, nest, and filter rectangular candidates."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 120)
    binary = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)[1]
    horizontal = _horizontal_segments(binary)
    vertical = _vertical_segments(binary)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[BBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 55 or h < 18 or w > width * 0.98 or h > height * 0.8:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if not 4 <= len(polygon) <= 16:
            continue
        raw_boxes.append((x, y, x + w, y + h))
    # Canny often exposes only the individual cells of a grid. Add the outer
    # connected grid envelope as a structural candidate for diagnostics.
    grid_mask = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, max(35, width // 35)), np.uint8)),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((max(18, height // 45), 1), np.uint8)),
    )
    grid_contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in grid_contours:
        x, y, w, h = cv2.boundingRect(contour)
        bbox = (x, y, x + w, y + h)
        h_count, v_count = _grid_counts(bbox, horizontal, vertical)
        if w / max(1, width) >= 0.35 and h / max(1, height) >= 0.08 and h_count >= 3 and v_count >= 3:
            raw_boxes.append(bbox)
    # Exact ordering makes IDs and rejection output repeatable across runs.
    raw_boxes.sort(key=lambda box: (box[1], box[0], box[3], box[2]))
    raw = [Candidate(f"contour_{index:04d}", "opencv_contour", box, width, height, "UNCLASSIFIED") for index, box in enumerate(raw_boxes, 1)]

    # Collapse the double edges generated by Canny but keep genuinely nested fields.
    merged: list[Candidate] = []
    for item in raw:
        duplicate = next(
            (
                current
                for current in merged
                if (
                    abs(item.bbox[0] - current.bbox[0]) <= 3
                    and abs(item.bbox[1] - current.bbox[1]) <= 3
                    and abs(item.bbox[2] - current.bbox[2]) <= 3
                    and abs(item.bbox[3] - current.bbox[3]) <= 3
                )
                or (
                    containment_ratio(item.bbox, current.bbox) >= 0.88
                    and containment_ratio(current.bbox, item.bbox) >= 0.88
                )
            ),
            None,
        )
        if duplicate is None:
            merged.append(Candidate(f"box_{len(merged) + 1:04d}", "opencv_contour", item.bbox, width, height, "UNCLASSIFIED"))

    for parent in merged:
        for child in merged:
            if parent is child or child.width * child.height >= parent.width * parent.height * 0.72:
                continue
            if containment_ratio(child.bbox, parent.bbox) >= 0.94:
                parent.child_candidate_ids.append(child.candidate_id)
                child.parent_candidate_ids.append(parent.candidate_id)

    for item in merged:
        norm_w, norm_h = item.normalized_width, item.normalized_height
        interior = gray[item.bbox[1] + 4:item.bbox[3] - 4, item.bbox[0] + 4:item.bbox[2] - 4]
        if interior.size == 0 or float(np.mean(interior)) < 188:
            item.reject("dark_or_nonblank_interior")
            continue
        h_count, v_count = _grid_counts(item.bbox, horizontal, vertical)
        crossing = _crossing_boundaries(item.bbox, vertical)
        word_count = _word_overlap_count(item.bbox, word_boxes)
        if h_count >= 3 and v_count >= 3 and norm_w >= 0.35:
            item.reject("grid_like_structure", "POSSIBLE_TABLE")
        else:
            structural_reasons = []
            if len(item.child_candidate_ids) >= 2:
                structural_reasons.append("contains_multiple_plausible_child_fields")
            if crossing and norm_w >= 0.34:
                structural_reasons.append("crosses_column_boundary")
            if word_count and norm_w >= 0.16:
                structural_reasons.append("contains_printed_text")
            if norm_w >= 0.74 or item.normalized_area >= 0.055:
                structural_reasons.append("oversized_non_field_container")
            for reason in structural_reasons:
                item.reject(reason, "SECTION_CONTAINER")
        if item.accepted and (item.width < 145 or not (35 <= item.height <= max(110, round(height * 0.065)))):
            item.reject("outside_field_dimensions")
        elif item.accepted and item.aspect_ratio < 2.0:
            item.reject("field_aspect_ratio_too_small")
        elif item.accepted:
            # Normalized height avoids treating the same form differently at a
            # different render DPI. Thin closed cells remain text boxes.
            item.predicted_region_type = "MULTILINE_BOX" if norm_h >= 0.042 else "TEXT_INPUT_BOX"
    return {
        "raw": raw,
        "merged": merged,
        "filtered": [item for item in merged if item.accepted],
        "rejected": [item for item in merged if not item.accepted],
        "column_boundaries": [Candidate(f"vertical_{i:04d}", "opencv_vertical_morphology", box, width, height, "COLUMN_BOUNDARY") for i, box in enumerate(vertical, 1)],
    }


def _boundary_between(first: BBox, second: BBox, boundaries: Sequence[BBox]) -> bool:
    left, right = sorted((first, second), key=lambda item: item[0])
    gap_start, gap_end = left[2], right[0]
    y1, y2 = min(left[1], right[1]) - 5, max(left[3], right[3]) + 5
    return any(gap_start <= x <= gap_end and _overlap(y1, y2, by1, by2) >= 8 for x, by1, _, by2 in boundaries)


def can_merge_line_segments(
    first: BBox,
    second: BBox,
    page_width: int,
    boundaries: Sequence[BBox] = (),
    text_boxes: Sequence[BBox] = (),
) -> bool:
    left, right = sorted((first, second), key=lambda item: item[0])
    if abs(left[1] - right[1]) > 3:
        return False
    gap = right[0] - left[2]
    if gap > max(18, round(page_width * 0.018)):
        return False
    if _boundary_between(left, right, boundaries):
        return False
    if gap > 0:
        gap_box = (left[2], min(left[1], right[1]) - 8, right[0], max(left[3], right[3]) + 8)
        if any(containment_ratio(word, gap_box) > 0.25 for word in text_boxes):
            return False
    return True


def merge_line_segments(
    segments: Iterable[BBox],
    page_width: int,
    boundaries: Sequence[BBox] = (),
    text_boxes: Sequence[BBox] = (),
) -> list[BBox]:
    merged: list[BBox] = []
    for segment in sorted(segments, key=lambda item: (item[1], item[0], item[2])):
        match = next((i for i, current in enumerate(merged) if can_merge_line_segments(current, segment, page_width, boundaries, text_boxes)), None)
        if match is None:
            merged.append(segment)
        else:
            current = merged[match]
            merged[match] = (min(current[0], segment[0]), round((current[1] + segment[1]) / 2), max(current[2], segment[2]), round((current[3] + segment[3]) / 2))
    return sorted(merged, key=lambda item: (item[1], item[0], item[2]))


def analyze_horizontal_lines(
    image: np.ndarray,
    box_edges: Sequence[BBox] = (),
    text_boxes: Sequence[BBox] = (),
) -> dict[str, list[Candidate]]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 120)
    boundaries = detect_column_boundaries(image)
    raw_hough = cv2.HoughLinesP(edges, 1, np.pi / 180, 28, minLineLength=max(45, round(width * 0.04)), maxLineGap=8)
    raw_boxes: list[BBox] = []
    if raw_hough is not None:
        for raw_line in raw_hough[:, 0]:
            x1, y1, x2, y2 = map(int, raw_line)
            if abs(y2 - y1) > 2:
                continue
            if x2 < x1:
                x1, x2 = x2, x1
            y = round((y1 + y2) / 2)
            raw_boxes.append((x1, y, x2, y))
    raw_boxes.sort(key=lambda item: (item[1], item[0], item[2]))
    raw = [Candidate(f"raw_line_{i:04d}", "opencv_hough_line", box, width, height, "INPUT_LINE") for i, box in enumerate(raw_boxes, 1)]
    merged_boxes = merge_line_segments(raw_boxes, width, boundaries, text_boxes)
    merged = [Candidate(f"line_{i:04d}", "opencv_hough_line", box, width, height, "INPUT_LINE") for i, box in enumerate(merged_boxes, 1)]
    vertical = boundaries
    for item in merged:
        norm_length = item.normalized_width
        is_box_edge = any(
            (abs(item.bbox[1] - box[1]) <= 4 or abs(item.bbox[1] - box[3]) <= 4)
            and _overlap(item.bbox[0], item.bbox[2], box[0], box[2]) >= item.width * 0.7
            for box in box_edges
        )
        crossings = sum(1 for x, y1, _, y2 in vertical if item.bbox[0] < x < item.bbox[2] and y1 - 4 <= item.bbox[1] <= y2 + 4)
        if is_box_edge:
            item.reject("closed_box_edge")
        elif norm_length >= 0.72:
            item.reject("full_width_divider")
        elif crossings >= 2 and norm_length >= 0.3:
            item.reject("table_row_line", "POSSIBLE_TABLE")
        elif norm_length < 0.045:
            item.reject("line_too_short")
    return {
        "raw": raw,
        "merged": merged,
        "filtered": [item for item in merged if item.accepted],
        "rejected": [item for item in merged if not item.accepted],
        "column_boundaries": [Candidate(f"vertical_{i:04d}", "opencv_vertical_morphology", box, width, height, "COLUMN_BOUNDARY") for i, box in enumerate(boundaries, 1)],
    }


def rejection_counts(candidates: Iterable[Candidate]) -> dict[str, int]:
    counts = Counter(reason for item in candidates for reason in item.rejection_reasons)
    return dict(sorted(counts.items()))


def draw_candidate_overlay(image: np.ndarray, candidates: Sequence[Candidate]) -> np.ndarray:
    overlay = image.copy()
    colors = {
        "INPUT_LINE": (20, 180, 20),
        "TEXT_INPUT_BOX": (255, 150, 0),
        "MULTILINE_BOX": (0, 120, 255),
        "POSSIBLE_TABLE": (190, 40, 190),
        "SECTION_CONTAINER": (80, 80, 230),
        "COLUMN_BOUNDARY": (220, 220, 20),
    }
    for item in candidates:
        color = colors.get(item.predicted_region_type, (150, 150, 150))
        thickness = 2 if item.accepted else 1
        x1, y1, x2, y2 = item.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(overlay, item.candidate_id, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
    return overlay
