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
    "contour_field_max_height_px": 110,
    "multiline_min_normalized_height": 0.042,
    "nested_parent_min_children": 2,
    "cross_column_min_normalized_width": 0.34,
    "oversized_min_normalized_width": 0.74,
    "oversized_min_normalized_area": 0.055,
    "line_collinear_y_tolerance_px": 3,
    "line_merge_max_normalized_gap": 0.018,
    "full_width_divider_min_normalized_length": 0.72,
    "input_line_min_normalized_length": 0.045,
    "table_row_min_normalized_length": 0.3,
    "table_line_min_vertical_intersections": 2,
    "parallel_line_min_overlap_ratio": 0.55,
    "table_grid_min_rows": 4,
    "table_grid_min_columns": 5,
    "structural_containment_min_ratio": 0.9,
    "text_underline_min_overlap_ratio": 0.3,
    "parallel_neighbor_max_normalized_distance": 0.08,
    "regular_spacing_tolerance_normalized": 0.012,
    "plausible_label_max_normalized_distance": 0.28,
    "duplicate_line_min_overlap_ratio": 0.9,
    "table_header_extension_normalized": 0.08,
    "ocr_word_containment_min_ratio": 0.55,
    "label_vertical_tolerance_px": 12,
    "label_above_max_normalized_distance": 0.06,
}

REJECTION_CLOSED_BOX_EDGE = "CLOSED_BOX_EDGE"
REJECTION_COLUMN_CROSSING = "CROSSES_COLUMN_BOUNDARY"
REJECTION_DECORATIVE = "DECORATIVE_LINE"
REJECTION_DIVIDER = "FULL_WIDTH_DIVIDER"
REJECTION_DUPLICATE = "DUPLICATE_INPUT_LINE"
REJECTION_MALFORMED = "MALFORMED_INPUT_LINE"
REJECTION_TABLE_GRID = "TABLE_GRID_LINE"
REJECTION_TABLE_ROW = "TABLE_ROW_LINE"
REJECTION_TEXT_UNDERLINE = "TEXT_UNDERLINE"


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
    features: dict[str, object] = field(default_factory=dict)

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
        result = {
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
        result.update({key: self.features[key] for key in sorted(self.features)})
        return result


def containment_ratio(inner: BBox, outer: BBox) -> float:
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    ix2, iy2 = max(ix2, ix1 + 1), max(iy2, iy1 + 1)
    ox2, oy2 = max(ox2, ox1 + 1), max(oy2, oy1 + 1)
    intersection = max(0, min(ix2, ox2) - max(ix1, ox1)) * max(0, min(iy2, oy2) - max(iy1, oy1))
    inner_area = max(1, (ix2 - ix1) * (iy2 - iy1))
    return intersection / inner_area


def _overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> int:
    return max(0, min(first_end, second_end) - max(first_start, second_start))


def _cluster_positions(values: Iterable[int], tolerance: int = 8) -> list[int]:
    clusters: list[list[int]] = []
    for value in sorted(values):
        target = next((items for items in clusters if abs(round(sum(items) / len(items)) - value) <= tolerance), None)
        if target is None:
            clusters.append([value])
        else:
            target.append(value)
    return [round(sum(items) / len(items)) for items in clusters]


def _line_word_overlap_ratio(bbox: BBox, word_boxes: Sequence[BBox]) -> float:
    x1, y1, x2, _ = bbox
    intervals = []
    for wx1, wy1, wx2, wy2 in word_boxes:
        if wy1 - 3 <= y1 <= wy2 + 4:
            start, end = max(x1, wx1), min(x2, wx2)
            if end > start:
                intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    merged: list[list[int]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged) / max(1, x2 - x1)


def _bbox_distance(first: BBox, second: BBox) -> float:
    first_center = ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2)
    second_center = ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2)
    return float(np.hypot(first_center[0] - second_center[0], first_center[1] - second_center[1]))


def _structural_containment_bbox(candidate: Candidate, page_height: int) -> BBox:
    if candidate.predicted_region_type == "POSSIBLE_TABLE" and bool(candidate.features.get("repeated_table_pattern")):
        extension = round(page_height * DETECTOR_V2_PARAMETERS["table_header_extension_normalized"])
        return (candidate.bbox[0], max(0, candidate.bbox[1] - extension), candidate.bbox[2], candidate.bbox[3])
    return candidate.bbox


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

    by_id = {item.candidate_id: item for item in merged}

    for item in merged:
        norm_w, norm_h = item.normalized_width, item.normalized_height
        interior = gray[item.bbox[1] + 4:item.bbox[3] - 4, item.bbox[0] + 4:item.bbox[2] - 4]
        if interior.size == 0 or float(np.mean(interior)) < 188:
            item.reject("dark_or_nonblank_interior")
            continue
        h_count, v_count = _grid_counts(item.bbox, horizontal, vertical)
        crossing = _crossing_boundaries(item.bbox, vertical)
        word_count = _word_overlap_count(item.bbox, word_boxes)
        children = [by_id[child_id] for child_id in item.child_candidate_ids]
        grid_rows = _cluster_positions(child.bbox[1] for child in children)
        grid_columns = _cluster_positions(child.bbox[0] for child in children)
        repeated_child_grid = (
            len(grid_rows) >= DETECTOR_V2_PARAMETERS["table_grid_min_rows"]
            and len(grid_columns) >= DETECTOR_V2_PARAMETERS["table_grid_min_columns"]
        )
        item.features.update({
            "vertical_intersection_count": v_count,
            "horizontal_intersection_count": h_count,
            "grid_row_count": len(grid_rows),
            "grid_column_count": len(grid_columns),
            "repeated_table_pattern": repeated_child_grid,
            "ocr_word_inside_count": word_count,
            "crosses_column_boundary": bool(crossing),
        })
        if (h_count >= 3 and v_count >= 3 and norm_w >= 0.35) or repeated_child_grid:
            item.reject("grid_like_structure", "POSSIBLE_TABLE")
        else:
            structural_reasons = []
            if len(item.child_candidate_ids) >= 2:
                structural_reasons.append("contains_multiple_plausible_child_fields")
            if crossing and norm_w >= DETECTOR_V2_PARAMETERS["cross_column_min_normalized_width"]:
                structural_reasons.append(REJECTION_COLUMN_CROSSING)
            if word_count and norm_w >= 0.16:
                structural_reasons.append("contains_printed_text")
            if norm_w >= DETECTOR_V2_PARAMETERS["oversized_min_normalized_width"] or item.normalized_area >= DETECTOR_V2_PARAMETERS["oversized_min_normalized_area"]:
                structural_reasons.append("oversized_non_field_container")
            for reason in structural_reasons:
                item.reject(reason, "SECTION_CONTAINER")
        if item.accepted and (
            item.width < DETECTOR_V2_PARAMETERS["contour_field_min_width_px"]
            or not (
                DETECTOR_V2_PARAMETERS["contour_field_min_height_px"]
                <= item.height
                <= max(
                    DETECTOR_V2_PARAMETERS["contour_field_max_height_px"],
                    round(height * DETECTOR_V2_PARAMETERS["contour_field_max_normalized_height"]),
                )
            )
        ):
            item.reject("outside_field_dimensions")
        elif item.accepted and item.aspect_ratio < 2.0:
            item.reject("field_aspect_ratio_too_small")
        elif item.accepted:
            # Normalized height avoids treating the same form differently at a
            # different render DPI. Thin closed cells remain text boxes.
            item.predicted_region_type = "MULTILINE_BOX" if norm_h >= DETECTOR_V2_PARAMETERS["multiline_min_normalized_height"] else "TEXT_INPUT_BOX"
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
    if abs(left[1] - right[1]) > DETECTOR_V2_PARAMETERS["line_collinear_y_tolerance_px"]:
        return False
    gap = right[0] - left[2]
    if gap > max(18, round(page_width * DETECTOR_V2_PARAMETERS["line_merge_max_normalized_gap"])):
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
    structural_candidates: Sequence[Candidate] = (),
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
        parallel = [
            other
            for other in merged
            if other is not item
            and abs(other.bbox[1] - item.bbox[1]) / max(1, height)
            <= DETECTOR_V2_PARAMETERS["parallel_neighbor_max_normalized_distance"]
            and _overlap(item.bbox[0], item.bbox[2], other.bbox[0], other.bbox[2])
            >= min(item.width, other.width) * DETECTOR_V2_PARAMETERS["parallel_line_min_overlap_ratio"]
        ]
        distances = sorted(abs(other.bbox[1] - item.bbox[1]) for other in parallel if other.bbox[1] != item.bbox[1])
        regular_spacing = any(
            abs(distances[index] - distances[index - 1]) / max(1, height)
            <= DETECTOR_V2_PARAMETERS["regular_spacing_tolerance_normalized"]
            for index in range(1, len(distances))
        )
        possible_tables = [candidate for candidate in structural_candidates if candidate.predicted_region_type == "POSSIBLE_TABLE"]
        section_containers = [candidate for candidate in structural_candidates if candidate.predicted_region_type == "SECTION_CONTAINER"]
        inside_table = any(
            containment_ratio(item.bbox, _structural_containment_bbox(candidate, height))
            >= DETECTOR_V2_PARAMETERS["structural_containment_min_ratio"]
            for candidate in possible_tables
        )
        inside_section = any(
            containment_ratio(item.bbox, candidate.bbox)
            >= DETECTOR_V2_PARAMETERS["structural_containment_min_ratio"]
            for candidate in section_containers
        )
        text_overlap = _line_word_overlap_ratio(item.bbox, text_boxes)
        nearest_distance_px = min((_bbox_distance(item.bbox, word) for word in text_boxes), default=float(max(width, height)))
        x1, y, x2, _ = item.bbox
        plausible_label = any(
            (
                word[2] <= x1
                and 0 <= x1 - word[2] <= width * DETECTOR_V2_PARAMETERS["plausible_label_max_normalized_distance"]
                and word[1] - DETECTOR_V2_PARAMETERS["label_vertical_tolerance_px"] <= y <= word[3] + DETECTOR_V2_PARAMETERS["label_vertical_tolerance_px"]
            )
            or (
                word[3] <= y
                and 0 <= y - word[3] <= height * DETECTOR_V2_PARAMETERS["label_above_max_normalized_distance"]
                and _overlap(x1, x2, word[0], word[2]) > 0
            )
            for word in text_boxes
        )
        column_id = sum(1 for boundary_x, _, _, _ in vertical if boundary_x < (x1 + x2) / 2)
        item.features.update({
            "normalized_line_length": round(norm_length, 6),
            "normalized_line_thickness": round(item.thickness / max(1, height), 6),
            "vertical_intersection_count": crossings,
            "horizontal_intersection_count": len(parallel),
            "nearby_parallel_line_count": len(parallel),
            "regular_spacing_grid_evidence": regular_spacing,
            "inside_possible_table": inside_table,
            "inside_section_container": inside_section,
            "overlap_with_another_accepted_input_line": False,
            "overlap_with_ocr_text": round(text_overlap, 6),
            "nearest_ocr_distance": round(nearest_distance_px / max(1, np.hypot(width, height)), 6),
            "plausible_label_context": plausible_label,
            "crosses_column_boundary": crossings > 0,
            "spans_most_of_page": norm_length >= DETECTOR_V2_PARAMETERS["full_width_divider_min_normalized_length"],
            "repeated_table_pattern": regular_spacing and crossings >= DETECTOR_V2_PARAMETERS["table_line_min_vertical_intersections"],
            "column_id": column_id,
            "duplicate_of_candidate_id": None,
        })
        if is_box_edge:
            item.reject(REJECTION_CLOSED_BOX_EDGE)
        elif inside_table or (crossings >= DETECTOR_V2_PARAMETERS["table_line_min_vertical_intersections"] and regular_spacing):
            item.reject(REJECTION_TABLE_GRID, "POSSIBLE_TABLE")
        elif crossings >= DETECTOR_V2_PARAMETERS["table_line_min_vertical_intersections"] and norm_length >= DETECTOR_V2_PARAMETERS["table_row_min_normalized_length"]:
            item.reject(REJECTION_TABLE_ROW, "POSSIBLE_TABLE")
        elif text_overlap >= DETECTOR_V2_PARAMETERS["text_underline_min_overlap_ratio"] and not plausible_label:
            item.reject(REJECTION_TEXT_UNDERLINE)
        elif norm_length >= DETECTOR_V2_PARAMETERS["full_width_divider_min_normalized_length"] and not plausible_label:
            item.reject(REJECTION_DIVIDER)
        elif crossings and not inside_table and not plausible_label:
            item.reject(REJECTION_COLUMN_CROSSING)
        elif norm_length < DETECTOR_V2_PARAMETERS["input_line_min_normalized_length"]:
            item.reject("line_too_short")
    return {
        "raw": raw,
        "merged": merged,
        "filtered": [item for item in merged if item.accepted],
        "rejected": [item for item in merged if not item.accepted],
        "column_boundaries": [Candidate(f"vertical_{i:04d}", "opencv_vertical_morphology", box, width, height, "COLUMN_BOUNDARY") for i, box in enumerate(boundaries, 1)],
    }


def _pixel_iou(first: BBox, second: BBox) -> float:
    intersection = _overlap(first[0], first[2], second[0], second[2]) * _overlap(first[1], first[3], second[1], second[3])
    first_area = max(1, (first[2] - first[0]) * (first[3] - first[1]))
    second_area = max(1, (second[2] - second[0]) * (second[3] - second[1]))
    return intersection / max(1, first_area + second_area - intersection)


def emitted_input_line_features(
    bbox: BBox,
    page_width: int,
    page_height: int,
    candidates: Sequence[Candidate],
    ocr_items: Sequence[tuple[str, BBox]],
    column_boundaries: Sequence[BBox],
) -> dict[str, object]:
    """Describe an emitted INPUT_LINE using the same candidate evidence."""
    normalized = Candidate("emitted", "field_output", bbox, page_width, page_height, "INPUT_LINE")
    nearest = min(
        candidates,
        key=lambda item: (
            sum(abs(item.bbox[index] - bbox[index]) for index in range(4)),
            item.candidate_id,
        ),
        default=None,
    )
    structural = [
        item
        for item in candidates
        if item.source_detector != "opencv_hough_line"
        and item.predicted_region_type in {"POSSIBLE_TABLE", "SECTION_CONTAINER"}
    ]
    inside_tables = [
        item
        for item in structural
        if item.predicted_region_type == "POSSIBLE_TABLE"
        and containment_ratio(bbox, _structural_containment_bbox(item, page_height)) >= DETECTOR_V2_PARAMETERS["structural_containment_min_ratio"]
    ]
    inside_sections = [
        item
        for item in structural
        if item.predicted_region_type == "SECTION_CONTAINER"
        and containment_ratio(bbox, item.bbox) >= DETECTOR_V2_PARAMETERS["structural_containment_min_ratio"]
    ]
    word_boxes = [item[1] for item in ocr_items]
    words_inside = [item for item in ocr_items if containment_ratio(item[1], bbox) >= DETECTOR_V2_PARAMETERS["ocr_word_containment_min_ratio"]]
    nearest_ocr = min(ocr_items, key=lambda item: (_bbox_distance(bbox, item[1]), item[0]), default=None)
    nearest_distance = _bbox_distance(bbox, nearest_ocr[1]) if nearest_ocr else float(max(page_width, page_height))
    crossings = _crossing_boundaries(bbox, column_boundaries)
    parallel = [
        item
        for item in candidates
        if item.predicted_region_type in {"INPUT_LINE", "POSSIBLE_TABLE"}
        and abs(item.bbox[1] - bbox[1]) / max(1, page_height)
        <= DETECTOR_V2_PARAMETERS["parallel_neighbor_max_normalized_distance"]
        and _overlap(item.bbox[0], item.bbox[2], bbox[0], bbox[2]) >= min(item.width, normalized.width) * DETECTOR_V2_PARAMETERS["parallel_line_min_overlap_ratio"]
    ]
    x1, y1, x2, y2 = bbox
    plausible_label = any(
        (
            word[2] <= x1
            and 0 <= x1 - word[2] <= page_width * DETECTOR_V2_PARAMETERS["plausible_label_max_normalized_distance"]
            and word[1] - DETECTOR_V2_PARAMETERS["label_vertical_tolerance_px"] <= (y1 + y2) / 2 <= word[3] + DETECTOR_V2_PARAMETERS["label_vertical_tolerance_px"]
        )
        or (
            word[3] <= y1
            and 0 <= y1 - word[3] <= page_height * DETECTOR_V2_PARAMETERS["label_above_max_normalized_distance"]
            and _overlap(x1, x2, word[0], word[2]) > 0
        )
        for word in word_boxes
    )
    return {
        "candidate_id": nearest.candidate_id if nearest else None,
        "source_detector": nearest.source_detector if nearest else "field_output",
        "pixel_bbox": list(bbox),
        "normalized_bbox": normalized.normalized_bbox,
        "normalized_width": round(normalized.normalized_width, 6),
        "normalized_height": round(normalized.normalized_height, 6),
        "normalized_line_length": round(normalized.normalized_width, 6),
        "normalized_line_thickness": round(abs(y2 - y1) / max(1, page_height), 6),
        "line_thickness": abs(y2 - y1),
        "vertical_intersection_count": len(crossings),
        "horizontal_intersection_count": len(parallel),
        "nearby_parallel_line_count": len(parallel),
        "regular_spacing_grid_evidence": bool(inside_tables) or any(bool(item.features.get("regular_spacing_grid_evidence")) for item in parallel),
        "inside_possible_table": bool(inside_tables),
        "possible_table_candidate_ids": sorted(item.candidate_id for item in inside_tables),
        "inside_section_container": bool(inside_sections),
        "section_container_candidate_ids": sorted(item.candidate_id for item in inside_sections),
        "overlap_with_another_accepted_input_line": False,
        "overlap_with_ocr_text": bool(words_inside),
        "ocr_word_inside_count": len(words_inside),
        "nearest_ocr_text": nearest_ocr[0] if nearest_ocr else "",
        "nearest_ocr_distance": round(nearest_distance / max(1, np.hypot(page_width, page_height)), 6),
        "plausible_label_context": plausible_label,
        "crosses_column_boundary": bool(crossings),
        "spans_most_of_page": normalized.normalized_width >= DETECTOR_V2_PARAMETERS["full_width_divider_min_normalized_length"],
        "repeated_table_pattern": bool(inside_tables),
        "column_id": sum(1 for boundary_x, _, _, _ in column_boundaries if boundary_x < (x1 + x2) / 2),
        "duplicate_of_candidate_id": None,
    }


def filter_emitted_input_lines(
    fields: Sequence[dict],
    page_width: int,
    page_height: int,
    candidates: Sequence[Candidate],
    ocr_items: Sequence[tuple[str, BBox]],
    column_boundaries: Sequence[BBox],
) -> tuple[list[dict], list[dict[str, object]]]:
    """Remove only geometrically confirmed INPUT_LINE false-positive causes."""
    records: list[tuple[dict, dict[str, object], BBox]] = []
    for field_item in fields:
        if field_item["input_region"]["region_type"] != "INPUT_LINE":
            continue
        normalized_bbox_value = field_item["input_region"]["bbox"]
        bbox = (
            round(normalized_bbox_value[0] * page_width),
            round(normalized_bbox_value[1] * page_height),
            round(normalized_bbox_value[2] * page_width),
            round(normalized_bbox_value[3] * page_height),
        )
        records.append((field_item, emitted_input_line_features(bbox, page_width, page_height, candidates, ocr_items, column_boundaries), bbox))

    rejected_ids: set[str] = set()
    removals: list[dict[str, object]] = []
    accepted_records: list[tuple[dict, dict[str, object], BBox]] = []
    for field_item, features, bbox in sorted(records, key=lambda item: item[0]["field_id"]):
        reasons: list[str] = []
        cause = "UNKNOWN"
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            reasons.append(REJECTION_MALFORMED)
            cause = "INCORRECT_BOUNDING_BOX"
        elif bool(features["inside_possible_table"]):
            reasons.append(REJECTION_TABLE_GRID)
            cause = "TABLE_CELL_BORDER" if features["source_detector"] == "opencv_contour" else "TABLE_ROW"
        elif bool(features["overlap_with_ocr_text"]):
            reasons.append(REJECTION_TEXT_UNDERLINE)
            cause = "TEXT_BASELINE"
        elif bool(features["spans_most_of_page"]) and not bool(features["plausible_label_context"]):
            reasons.append(REJECTION_DIVIDER)
            cause = "SECTION_DIVIDER"
        elif bool(features["crosses_column_boundary"]) and not bool(features["plausible_label_context"]):
            reasons.append(REJECTION_COLUMN_CROSSING)
            cause = "CROSSES_COLUMN_BOUNDARY"

        duplicate = next(
            (
                previous
                for previous in accepted_records
                if _pixel_iou(bbox, previous[2]) >= DETECTOR_V2_PARAMETERS["duplicate_line_min_overlap_ratio"]
            ),
            None,
        )
        if not reasons and duplicate:
            reasons.append(REJECTION_DUPLICATE)
            cause = "DUPLICATE_LINE"
            features["overlap_with_another_accepted_input_line"] = True
            features["duplicate_of_candidate_id"] = duplicate[1]["candidate_id"]

        if reasons:
            rejected_ids.add(field_item["field_id"])
            removals.append({
                "field_id": field_item["field_id"],
                "predicted_region_type": "INPUT_LINE",
                "assigned_cause": cause,
                "rejection_reasons": sorted(reasons),
                "previous_detector_v2_status": "accepted",
                "new_detector_status": "rejected",
                **features,
            })
        else:
            accepted_records.append((field_item, features, bbox))
    kept = [field_item for field_item in fields if field_item["field_id"] not in rejected_ids]
    return kept, sorted(removals, key=lambda item: (item["field_id"], str(item["candidate_id"])))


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
