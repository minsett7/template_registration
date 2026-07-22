"""Dedicated deterministic checkbox detection for blank form templates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np


BBox = tuple[int, int, int, int]

CHECKBOX_PARAMETERS = {
    "binary_threshold": 245,
    "canny_low_threshold": 35,
    "canny_high_threshold": 120,
    "raw_min_side_px": 5,
    "raw_prefilter_size_multiplier": 1.7,
    "min_width_px": 10,
    "min_height_px": 10,
    "min_normalized_width": 0.008,
    "max_normalized_width": 0.035,
    "min_normalized_height": 0.006,
    "max_normalized_height": 0.03,
    "min_aspect_ratio": 0.8,
    "max_aspect_ratio": 1.25,
    "border_band_ratio": 0.16,
    "min_border_density": 0.2,
    "max_interior_ink_density": 0.18,
    "min_side_occupancy": 0.18,
    "min_closed_sides": 3,
    "max_ocr_overlap_ratio": 0.97,
    "ocr_border_only_min_fraction": 0.6,
    "ocr_border_only_max_interior_ink": 0.08,
    "ocr_adjacent_min_token_width_ratio": 1.35,
    "ocr_glyph_min_checkbox_overlap": 0.75,
    "ocr_glyph_min_token_overlap": 0.65,
    "ocr_glyph_min_interior_ink": 0.18,
    "ocr_glyph_min_size_ratio": 0.6,
    "ocr_glyph_max_size_ratio": 1.5,
    "ocr_penalty_weight": 0.16,
    "ocr_border_only_penalty_multiplier": 0.15,
    "ocr_adjacent_penalty_multiplier": 0.25,
    "ocr_control_misread_penalty_multiplier": 0.2,
    "ocr_hard_rejection_penalty": 0.1,
    "table_containment_ratio": 0.9,
    "duplicate_min_iou": 0.62,
    "duplicate_min_containment": 0.86,
    "duplicate_max_center_distance_ratio": 0.28,
    "duplicate_max_size_difference_ratio": 0.3,
    "min_checkbox_score": 0.52,
    "character_pattern_min_count": 3,
    "character_pattern_max_gap_ratio": 1.8,
    "character_pattern_row_tolerance_ratio": 0.45,
    "character_pattern_distinct_center_ratio": 0.6,
    "neighbor_size_tolerance": 0.28,
    "neighbor_alignment_normalized": 0.018,
    "neighbor_max_distance_normalized": 0.25,
    "group_min_members": 2,
    "group_max_size_difference_ratio": 0.25,
    "group_alignment_normalized": 0.018,
    "group_max_gap_normalized": 0.18,
    "nearby_ocr_max_distance_normalized": 0.12,
    "radio_exclusion_distance_ratio": 1.2,
    "shape_approximation_epsilon_ratio": 0.035,
    "corner_score_tolerance": 4.0,
    "radial_cv_tolerance": 0.28,
    "min_checkbox_shape_score": 0.58,
    "min_radio_shape_score": 0.58,
    "control_arbitration_margin": 0.08,
    "radio_hough_bonus": 0.08,
    "checkbox_weight_rectangularity": 0.2,
    "checkbox_weight_corners": 0.2,
    "checkbox_weight_straight_edges": 0.1,
    "checkbox_weight_aspect": 0.1,
    "checkbox_weight_border": 0.15,
    "checkbox_weight_blank_interior": 0.15,
    "checkbox_weight_solidity": 0.1,
    "radio_weight_circularity": 0.35,
    "radio_weight_ellipse_fit": 0.25,
    "radio_weight_radial_distribution": 0.2,
    "radio_weight_lack_of_corners": 0.2,
    "aspect_score_tolerance": 0.5,
    "border_score_target_multiplier": 2.0,
    "score_weight_aspect": 0.25,
    "score_weight_border": 0.25,
    "score_weight_interior": 0.2,
    "score_weight_closed_sides": 0.15,
    "score_weight_solidity": 0.1,
    "score_weight_ocr_clearance": 0.05,
    # Contours normally trace the inside edge of a printed checkbox border.
    # Expand only the emitted template region; diagnostics retain raw geometry.
    "output_padding_px": 2,
}

REJECTION_TOO_SMALL = "CHECKBOX_TOO_SMALL"
REJECTION_TOO_LARGE = "CHECKBOX_TOO_LARGE"
REJECTION_ASPECT = "ASPECT_RATIO_OUT_OF_RANGE"
REJECTION_BORDER = "LOW_BORDER_DENSITY"
REJECTION_INTERIOR = "HIGH_INTERIOR_INK"
REJECTION_OCR = "OVERLAPS_OCR_TEXT"
REJECTION_TABLE = "INSIDE_TABLE_GRID"
REJECTION_CHARACTER = "CHARACTER_BOX_PATTERN"
REJECTION_DUPLICATE = "DUPLICATE_CHECKBOX"
REJECTION_OPEN = "OPEN_BORDER"
REJECTION_SCORE = "LOW_CHECKBOX_SCORE"
REJECTION_RADIO = "RADIO_CONTROL_CANDIDATE"


def _area(bbox: BBox) -> int:
    return max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1])


def _intersection(first: BBox, second: BBox) -> int:
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))


def _iou(first: BBox, second: BBox) -> float:
    intersection = _intersection(first, second)
    return intersection / max(1, _area(first) + _area(second) - intersection)


def _containment(inner: BBox, outer: BBox) -> float:
    return _intersection(inner, outer) / _area(inner)


def _center(bbox: BBox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def _center_distance(first: BBox, second: BBox) -> float:
    a, b = _center(first), _center(second)
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _bbox_distance(first: BBox, second: BBox) -> float:
    return _center_distance(first, second)


@dataclass
class CheckboxCandidate:
    candidate_id: str
    bbox: BBox
    page_width: int
    page_height: int
    source_detector: str = "opencv_checkbox_contour"
    accepted: bool = True
    confidence: float = 0.0
    rejection_reasons: list[str] = field(default_factory=list)
    parent_candidate_ids: list[str] = field(default_factory=list)
    child_candidate_ids: list[str] = field(default_factory=list)
    group_id: str | None = None
    features: dict[str, object] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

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
        return [
            round(self.bbox[0] / max(1, self.page_width), 6),
            round(self.bbox[1] / max(1, self.page_height), 6),
            round(self.bbox[2] / max(1, self.page_width), 6),
            round(self.bbox[3] / max(1, self.page_height), 6),
        ]

    def reject(self, reason: str) -> None:
        self.accepted = False
        if reason not in self.rejection_reasons:
            self.rejection_reasons.append(reason)
            self.rejection_reasons.sort()

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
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
            "accepted": self.accepted,
            "confidence": round(self.confidence, 6),
            "rejection_reasons": sorted(self.rejection_reasons),
            "parent_candidate_ids": sorted(self.parent_candidate_ids),
            "child_candidate_ids": sorted(self.child_candidate_ids),
            "group_id": self.group_id,
        }
        result.update({key: self.features[key] for key in sorted(self.features)})
        return result


def _border_features(binary_roi: np.ndarray) -> tuple[float, float, int, bool]:
    height, width = binary_roi.shape[:2]
    band = max(1, round(min(width, height) * CHECKBOX_PARAMETERS["border_band_ratio"]))
    border_mask = np.zeros_like(binary_roi, dtype=bool)
    border_mask[:band, :] = True
    border_mask[-band:, :] = True
    border_mask[:, :band] = True
    border_mask[:, -band:] = True
    border_density = float(np.mean(binary_roi[border_mask] > 0)) if np.any(border_mask) else 0.0
    interior = binary_roi[band:height - band, band:width - band]
    interior_density = float(np.mean(interior > 0)) if interior.size else 1.0
    side_values = (
        float(np.mean(binary_roi[:band, :] > 0)),
        float(np.mean(binary_roi[-band:, :] > 0)),
        float(np.mean(binary_roi[:, :band] > 0)),
        float(np.mean(binary_roi[:, -band:] > 0)),
    )
    closed_sides = sum(value >= CHECKBOX_PARAMETERS["min_side_occupancy"] for value in side_values)
    return border_density, interior_density, closed_sides, closed_sides >= CHECKBOX_PARAMETERS["min_closed_sides"]


def _nearest_ocr(bbox: BBox, ocr_items: Sequence[tuple[str, BBox]], diagonal: float) -> tuple[str, float, float]:
    if not ocr_items:
        return "", 1.0, 0.0
    text, text_bbox = min(ocr_items, key=lambda item: (_bbox_distance(bbox, item[1]), item[0]))
    return text, _bbox_distance(bbox, text_bbox) / max(1.0, diagonal), _intersection(bbox, text_bbox) / _area(bbox)


def calculate_ocr_overlap_features(
    bbox: BBox,
    ocr_items: Sequence[tuple[str, BBox]],
    interior_ink_density: float,
) -> dict[str, object]:
    """Describe OCR/control overlap without assuming every overlap is text."""
    checkbox_area = _area(bbox)
    cx, cy = _center(bbox)
    width, height = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    band = max(1, round(min(width, height) * CHECKBOX_PARAMETERS["border_band_ratio"]))
    interior_bbox = (bbox[0] + band, bbox[1] + band, bbox[2] - band, bbox[3] - band)
    overlaps = []
    for text, token_bbox in ocr_items:
        overlap = _intersection(bbox, token_bbox)
        if overlap <= 0:
            continue
        token_area = _area(token_bbox)
        token_center = _center(token_bbox)
        interior_overlap = _intersection(interior_bbox, token_bbox)
        overlaps.append({
            "text": text,
            "bbox": token_bbox,
            "intersection": overlap,
            "over_checkbox": overlap / checkbox_area,
            "over_token": overlap / token_area,
            "center_inside": bbox[0] <= token_center[0] <= bbox[2] and bbox[1] <= token_center[1] <= bbox[3],
            "border_fraction": max(0.0, overlap - interior_overlap) / overlap,
            "width_ratio": (token_bbox[2] - token_bbox[0]) / width,
            "height_ratio": (token_bbox[3] - token_bbox[1]) / height,
            "center_distance": float(np.hypot(cx - token_center[0], cy - token_center[1])) / max(1.0, float(np.hypot(width, height))),
        })
    best = max(overlaps, key=lambda item: (item["intersection"], item["over_checkbox"], item["text"]), default=None)
    if best is None:
        return {
            "checkbox_area": checkbox_area,
            "ocr_intersection_area": 0, "ocr_over_checkbox_ratio": 0.0,
            "ocr_over_token_ratio": 0.0, "ocr_center_inside_control": False,
            "ocr_interior_ink_overlap": 0.0, "ocr_border_only_overlap": False,
            "ocr_token_width_ratio": 0.0, "ocr_token_height_ratio": 0.0,
            "ocr_center_distance_ratio": 1.0, "ocr_likely_adjacent_option_text": False,
            "ocr_overlapping_box_count": 0, "ocr_genuine_content_inside": False,
            "ocr_control_misread_as_glyph": False,
            "final_ocr_penalty": 0.0,
        }
    border_only = (
        best["border_fraction"] >= CHECKBOX_PARAMETERS["ocr_border_only_min_fraction"]
        and interior_ink_density <= CHECKBOX_PARAMETERS["ocr_border_only_max_interior_ink"]
    )
    adjacent = (
        not best["center_inside"]
        or best["width_ratio"] >= CHECKBOX_PARAMETERS["ocr_adjacent_min_token_width_ratio"]
    ) and interior_ink_density <= CHECKBOX_PARAMETERS["ocr_glyph_min_interior_ink"]
    comparable_size = (
        CHECKBOX_PARAMETERS["ocr_glyph_min_size_ratio"] <= best["width_ratio"] <= CHECKBOX_PARAMETERS["ocr_glyph_max_size_ratio"]
        and CHECKBOX_PARAMETERS["ocr_glyph_min_size_ratio"] <= best["height_ratio"] <= CHECKBOX_PARAMETERS["ocr_glyph_max_size_ratio"]
    )
    genuine_inside = (
        best["center_inside"]
        and comparable_size
        and best["over_checkbox"] >= CHECKBOX_PARAMETERS["ocr_glyph_min_checkbox_overlap"]
        and best["over_token"] >= CHECKBOX_PARAMETERS["ocr_glyph_min_token_overlap"]
        and interior_ink_density >= CHECKBOX_PARAMETERS["ocr_glyph_min_interior_ink"]
    )
    control_misread = (
        best["center_inside"]
        and comparable_size
        and best["over_checkbox"] >= CHECKBOX_PARAMETERS["ocr_glyph_min_checkbox_overlap"]
        and interior_ink_density <= CHECKBOX_PARAMETERS["ocr_border_only_max_interior_ink"]
    )
    penalty_multiplier = 1.0
    if border_only:
        penalty_multiplier *= CHECKBOX_PARAMETERS["ocr_border_only_penalty_multiplier"]
    if adjacent:
        penalty_multiplier *= CHECKBOX_PARAMETERS["ocr_adjacent_penalty_multiplier"]
    if control_misread:
        penalty_multiplier *= CHECKBOX_PARAMETERS["ocr_control_misread_penalty_multiplier"]
    penalty = best["over_checkbox"] * CHECKBOX_PARAMETERS["ocr_penalty_weight"] * penalty_multiplier
    return {
        "checkbox_area": checkbox_area,
        "ocr_intersection_area": int(best["intersection"]),
        "ocr_over_checkbox_ratio": round(float(best["over_checkbox"]), 6),
        "ocr_over_token_ratio": round(float(best["over_token"]), 6),
        "ocr_center_inside_control": bool(best["center_inside"]),
        "ocr_interior_ink_overlap": round(float(interior_ink_density if best["over_checkbox"] else 0.0), 6),
        "ocr_border_only_overlap": bool(border_only),
        "ocr_token_width_ratio": round(float(best["width_ratio"]), 6),
        "ocr_token_height_ratio": round(float(best["height_ratio"]), 6),
        "ocr_center_distance_ratio": round(float(best["center_distance"]), 6),
        "ocr_likely_adjacent_option_text": bool(adjacent),
        "ocr_overlapping_box_count": len(overlaps),
        "ocr_genuine_content_inside": bool(genuine_inside),
        "ocr_control_misread_as_glyph": bool(control_misread),
        "final_ocr_penalty": round(float(penalty), 6),
    }


def calculate_control_shape_features(contour: np.ndarray, bbox: BBox) -> dict[str, float | int]:
    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    width, height = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    rectangularity = min(1.0, contour_area / max(1.0, width * height))
    circularity = min(1.0, 4.0 * np.pi * contour_area / max(1.0, perimeter * perimeter))
    polygon = cv2.approxPolyDP(contour, CHECKBOX_PARAMETERS["shape_approximation_epsilon_ratio"] * perimeter, True)
    corner_count = len(polygon)
    corner_score = max(0.0, 1.0 - abs(corner_count - 4) / CHECKBOX_PARAMETERS["corner_score_tolerance"])
    points = contour.reshape(-1, 2).astype(np.float32)
    center = np.mean(points, axis=0) if len(points) else np.array([0.0, 0.0])
    distances = np.linalg.norm(points - center, axis=1) if len(points) else np.array([0.0])
    radial_cv = float(np.std(distances) / max(0.001, np.mean(distances)))
    radial_distribution = max(0.0, 1.0 - radial_cv / CHECKBOX_PARAMETERS["radial_cv_tolerance"])
    ellipse_fit_quality = 0.0
    if len(contour) >= 5:
        _, axes, _ = cv2.fitEllipse(contour)
        ellipse_area = np.pi * axes[0] * axes[1] / 4.0
        ellipse_fit_quality = max(0.0, 1.0 - abs(contour_area - ellipse_area) / max(1.0, contour_area, ellipse_area))
    return {
        "rectangularity": round(rectangularity, 6),
        "circularity": round(circularity, 6),
        "corner_count": corner_count,
        "corner_score": round(corner_score, 6),
        "straight_edge_evidence": round(corner_score, 6),
        "rectangle_fit_quality": round(rectangularity, 6),
        "rectangle_fit_error": round(1.0 - rectangularity, 6),
        "ellipse_fit_quality": round(ellipse_fit_quality, 6),
        "circle_fit_error": round(1.0 - radial_distribution, 6),
        "radial_border_distribution": round(radial_distribution, 6),
        "rounded_contour_evidence": round(radial_distribution * (1.0 - corner_score), 6),
    }


def arbitrate_control_shape(
    shape: dict[str, float | int],
    aspect_score: float,
    border_score: float,
    blank_interior_score: float,
    solidity: float,
    overlaps_hough_circle: bool,
) -> dict[str, object]:
    # Some thin/broken rectangular borders have near-zero signed contour area
    # even though their four border bands are strong. Combine contour fit with
    # border/aspect evidence so those controls are not treated as absent.
    rectangularity_evidence = max(float(shape["rectangularity"]), border_score * aspect_score)
    straight_edge_evidence = max(float(shape["straight_edge_evidence"]), border_score * aspect_score)
    checkbox_score = (
        CHECKBOX_PARAMETERS["checkbox_weight_rectangularity"] * rectangularity_evidence
        + CHECKBOX_PARAMETERS["checkbox_weight_corners"] * float(shape["corner_score"])
        + CHECKBOX_PARAMETERS["checkbox_weight_straight_edges"] * straight_edge_evidence
        + CHECKBOX_PARAMETERS["checkbox_weight_aspect"] * aspect_score
        + CHECKBOX_PARAMETERS["checkbox_weight_border"] * border_score
        + CHECKBOX_PARAMETERS["checkbox_weight_blank_interior"] * blank_interior_score
        + CHECKBOX_PARAMETERS["checkbox_weight_solidity"] * min(1.0, solidity)
    )
    radio_score = (
        CHECKBOX_PARAMETERS["radio_weight_circularity"] * float(shape["circularity"])
        + CHECKBOX_PARAMETERS["radio_weight_ellipse_fit"] * float(shape["ellipse_fit_quality"])
        + CHECKBOX_PARAMETERS["radio_weight_radial_distribution"] * float(shape["radial_border_distribution"])
        + CHECKBOX_PARAMETERS["radio_weight_lack_of_corners"] * (1.0 - float(shape["corner_score"]))
        + (CHECKBOX_PARAMETERS["radio_hough_bonus"] if overlaps_hough_circle else 0.0)
    )
    checkbox_score, radio_score = min(1.0, checkbox_score), min(1.0, radio_score)
    margin = CHECKBOX_PARAMETERS["control_arbitration_margin"]
    reasons = []
    if checkbox_score >= CHECKBOX_PARAMETERS["min_checkbox_shape_score"] and checkbox_score - radio_score >= margin:
        selected = "CHECKBOX"
        reasons.append("CHECKBOX_GEOMETRY_STRONGER")
    elif radio_score >= CHECKBOX_PARAMETERS["min_radio_shape_score"] and radio_score - checkbox_score >= margin:
        selected = "RADIO_CONTROL_CANDIDATE"
        reasons.append("RADIO_GEOMETRY_STRONGER")
    elif max(checkbox_score, radio_score) >= min(CHECKBOX_PARAMETERS["min_checkbox_shape_score"], CHECKBOX_PARAMETERS["min_radio_shape_score"]):
        selected = "CHECKBOX" if checkbox_score >= radio_score else "RADIO_CONTROL_CANDIDATE"
        reasons.append("AMBIGUOUS_CONTROL_SHAPE")
    else:
        selected = "NEITHER"
        reasons.append("INSUFFICIENT_CONTROL_SHAPE_EVIDENCE")
    if overlaps_hough_circle:
        reasons.append("HOUGH_CIRCLE_OVERLAP")
    return {
        "checkbox_score": round(float(checkbox_score), 6),
        "radio_score": round(float(radio_score), 6),
        "selected_control_type": selected,
        "arbitration_confidence": round(abs(float(checkbox_score) - float(radio_score)), 6),
        "arbitration_reasons": reasons,
        "arbitration_review_required": "AMBIGUOUS_CONTROL_SHAPE" in reasons,
        "rectangularity_evidence": round(float(rectangularity_evidence), 6),
        "straight_edge_arbitration_evidence": round(float(straight_edge_evidence), 6),
    }


def _similar_neighbors(candidate: CheckboxCandidate, candidates: Sequence[CheckboxCandidate]) -> tuple[int, int, int]:
    row, column, total = 0, 0, 0
    cx, cy = _center(candidate.bbox)
    for other in candidates:
        if other is candidate:
            continue
        size_difference = max(
            abs(candidate.width - other.width) / max(1, candidate.width),
            abs(candidate.height - other.height) / max(1, candidate.height),
        )
        if size_difference > CHECKBOX_PARAMETERS["neighbor_size_tolerance"]:
            continue
        ox, oy = _center(other.bbox)
        if np.hypot(cx - ox, cy - oy) / max(1, np.hypot(candidate.page_width, candidate.page_height)) > CHECKBOX_PARAMETERS["neighbor_max_distance_normalized"]:
            continue
        total += 1
        if abs(cy - oy) / max(1, candidate.page_height) <= CHECKBOX_PARAMETERS["neighbor_alignment_normalized"]:
            row += 1
        if abs(cx - ox) / max(1, candidate.page_width) <= CHECKBOX_PARAMETERS["neighbor_alignment_normalized"]:
            column += 1
    return total, row, column


def _is_character_pattern(candidate: CheckboxCandidate, candidates: Sequence[CheckboxCandidate]) -> bool:
    same_row = []
    cx, cy = _center(candidate.bbox)
    for other in candidates:
        ox, oy = _center(other.bbox)
        if abs(cy - oy) > max(candidate.height, other.height) * CHECKBOX_PARAMETERS["character_pattern_row_tolerance_ratio"]:
            continue
        size_difference = max(abs(candidate.width - other.width), abs(candidate.height - other.height)) / max(1, max(candidate.width, candidate.height))
        if size_difference <= CHECKBOX_PARAMETERS["neighbor_size_tolerance"]:
            same_row.append((ox, other))
    same_row.sort(key=lambda item: item[0])
    unique_centers: list[float] = []
    for center_x, _ in same_row:
        if not unique_centers or abs(center_x - unique_centers[-1]) >= candidate.width * CHECKBOX_PARAMETERS["character_pattern_distinct_center_ratio"]:
            unique_centers.append(center_x)
    if len(unique_centers) < CHECKBOX_PARAMETERS["character_pattern_min_count"]:
        return False
    gaps = [unique_centers[index] - unique_centers[index - 1] for index in range(1, len(unique_centers))]
    return bool(gaps) and min(gaps) >= candidate.width * CHECKBOX_PARAMETERS["character_pattern_distinct_center_ratio"] and max(gaps) <= max(candidate.width, candidate.height) * CHECKBOX_PARAMETERS["character_pattern_max_gap_ratio"]


def _duplicates(first: CheckboxCandidate, second: CheckboxCandidate) -> bool:
    size_difference = max(abs(first.width - second.width), abs(first.height - second.height)) / max(1, max(first.width, first.height, second.width, second.height))
    return (
        _iou(first.bbox, second.bbox) >= CHECKBOX_PARAMETERS["duplicate_min_iou"]
        or _containment(first.bbox, second.bbox) >= CHECKBOX_PARAMETERS["duplicate_min_containment"]
        or _containment(second.bbox, first.bbox) >= CHECKBOX_PARAMETERS["duplicate_min_containment"]
        or (
            size_difference <= CHECKBOX_PARAMETERS["duplicate_max_size_difference_ratio"]
            and _center_distance(first.bbox, second.bbox)
            <= max(first.width, first.height, second.width, second.height) * CHECKBOX_PARAMETERS["duplicate_max_center_distance_ratio"]
        )
    )


def _duplicate_priority(candidate: CheckboxCandidate) -> tuple[float | int | str, ...]:
    """Prefer inner rectangular evidence when Hough falsely overlaps a square."""
    arbitrated_hough_checkbox = (
        bool(candidate.features.get("overlaps_radio_candidate"))
        and candidate.features.get("selected_control_type") == "CHECKBOX"
    )
    return (
        0 if arbitrated_hough_checkbox else 1,
        _area(candidate.bbox) if arbitrated_hough_checkbox else -_area(candidate.bbox),
        -candidate.confidence,
        candidate.bbox[1],
        candidate.bbox[0],
        candidate.candidate_id,
    )


def detect_checkboxes(
    image: np.ndarray,
    ocr_items: Sequence[tuple[str, BBox]] = (),
    possible_tables: Sequence[BBox] = (),
    section_containers: Sequence[BBox] = (),
    radio_circles: Sequence[tuple[int, int, int]] = (),
) -> dict[str, object]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    binary = cv2.threshold(gray, CHECKBOX_PARAMETERS["binary_threshold"], 255, cv2.THRESH_BINARY_INV)[1]
    edges = cv2.Canny(gray, CHECKBOX_PARAMETERS["canny_low_threshold"], CHECKBOX_PARAMETERS["canny_high_threshold"])
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    raw_items: list[tuple[BBox, np.ndarray, int]] = []
    for index, contour in enumerate(contours):
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        normalized_width = candidate_width / max(1, width)
        normalized_height = candidate_height / max(1, height)
        if candidate_width < CHECKBOX_PARAMETERS["raw_min_side_px"] or candidate_height < CHECKBOX_PARAMETERS["raw_min_side_px"]:
            continue
        if normalized_width > CHECKBOX_PARAMETERS["max_normalized_width"] * CHECKBOX_PARAMETERS["raw_prefilter_size_multiplier"] or normalized_height > CHECKBOX_PARAMETERS["max_normalized_height"] * CHECKBOX_PARAMETERS["raw_prefilter_size_multiplier"]:
            continue
        raw_items.append(((x, y, x + candidate_width, y + candidate_height), contour, index))
    raw_items.sort(key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][2]))
    candidates = [CheckboxCandidate(f"checkbox_{item_index:04d}", bbox, width, height) for item_index, (bbox, _, _) in enumerate(raw_items, 1)]
    contour_by_id = {candidate.candidate_id: raw_items[index][1] for index, candidate in enumerate(candidates)}
    hierarchy_by_id = {candidate.candidate_id: raw_items[index][2] for index, candidate in enumerate(candidates)}
    candidate_by_contour_index = {raw_items[index][2]: candidate for index, candidate in enumerate(candidates)}
    if hierarchy is not None:
        for child in candidates:
            parent_index = int(hierarchy[0][hierarchy_by_id[child.candidate_id]][3])
            parent = candidate_by_contour_index.get(parent_index)
            if parent is not None:
                parent.child_candidate_ids.append(child.candidate_id)
                child.parent_candidate_ids.append(parent.candidate_id)

    diagonal = float(np.hypot(width, height))
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        roi = binary[y1:y2, x1:x2]
        border_density, interior_density, closed_sides, closed_contour = _border_features(roi)
        contour = contour_by_id[candidate.candidate_id]
        contour_area = float(cv2.contourArea(contour))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = contour_area / hull_area if hull_area else 0.0
        edge_density = float(np.mean(edges[y1:y2, x1:x2] > 0)) if roi.size else 0.0
        nearby_text, nearby_distance, ocr_overlap = _nearest_ocr(candidate.bbox, ocr_items, diagonal)
        inside_table = any(_containment(candidate.bbox, table) >= CHECKBOX_PARAMETERS["table_containment_ratio"] for table in possible_tables)
        inside_section = any(_containment(candidate.bbox, section) >= CHECKBOX_PARAMETERS["table_containment_ratio"] for section in section_containers)
        neighbor_count, row_count, column_count = _similar_neighbors(candidate, candidates)
        character_pattern = _is_character_pattern(candidate, candidates)
        cx, cy = _center(candidate.bbox)
        overlaps_radio = any(
            np.hypot(cx - circle_x, cy - circle_y)
            <= max(circle_radius, candidate.width, candidate.height) * CHECKBOX_PARAMETERS["radio_exclusion_distance_ratio"]
            for circle_x, circle_y, circle_radius in radio_circles
        )
        hierarchy_index = hierarchy_by_id[candidate.candidate_id]
        nested_contours = 0
        if hierarchy is not None:
            child_index = int(hierarchy[0][hierarchy_index][2])
            while child_index >= 0:
                nested_contours += 1
                child_index = int(hierarchy[0][child_index][0])
        aspect_score = max(0.0, 1.0 - abs(1.0 - candidate.aspect_ratio) / CHECKBOX_PARAMETERS["aspect_score_tolerance"])
        border_score = min(1.0, border_density / max(0.001, CHECKBOX_PARAMETERS["min_border_density"] * CHECKBOX_PARAMETERS["border_score_target_multiplier"]))
        interior_score = max(0.0, 1.0 - interior_density / max(0.001, CHECKBOX_PARAMETERS["max_interior_ink_density"]))
        shape_features = calculate_control_shape_features(contour, candidate.bbox)
        arbitration = arbitrate_control_shape(
            shape_features,
            aspect_score,
            border_score,
            interior_score,
            solidity,
            overlaps_radio,
        )
        ocr_features = calculate_ocr_overlap_features(candidate.bbox, ocr_items, interior_density)
        final_score = max(0.0, float(arbitration["checkbox_score"]) - float(ocr_features["final_ocr_penalty"]))
        candidate.confidence = round(final_score, 6)
        candidate.features.update({
            "border_density": round(border_density, 6),
            "interior_ink_density": round(interior_density, 6),
            "edge_density": round(edge_density, 6),
            "contour_solidity": round(solidity, 6),
            "closed_side_count": closed_sides,
            "closed_contour": closed_contour,
            "nested_contour_count": nested_contours,
            "ocr_text_overlap": round(ocr_overlap, 6),
            "nearby_ocr_text": nearby_text,
            "nearby_ocr_distance": round(nearby_distance, 6),
            "similar_sized_neighbor_count": neighbor_count,
            "row_aligned_neighbor_count": row_count,
            "column_aligned_neighbor_count": column_count,
            "inside_possible_table": inside_table,
            "inside_section_container": inside_section,
            "character_box_pattern": character_pattern,
            "overlaps_radio_candidate": overlaps_radio,
            **shape_features,
            **arbitration,
            **ocr_features,
        })
        # Rejection order is deliberate: impossible dimensions and geometric
        # shape evidence are resolved before control arbitration and OCR.
        if candidate.width < CHECKBOX_PARAMETERS["min_width_px"] or candidate.height < CHECKBOX_PARAMETERS["min_height_px"] or candidate.normalized_width < CHECKBOX_PARAMETERS["min_normalized_width"] or candidate.normalized_height < CHECKBOX_PARAMETERS["min_normalized_height"]:
            candidate.reject(REJECTION_TOO_SMALL)
        if candidate.normalized_width > CHECKBOX_PARAMETERS["max_normalized_width"] or candidate.normalized_height > CHECKBOX_PARAMETERS["max_normalized_height"]:
            candidate.reject(REJECTION_TOO_LARGE)
        if not CHECKBOX_PARAMETERS["min_aspect_ratio"] <= candidate.aspect_ratio <= CHECKBOX_PARAMETERS["max_aspect_ratio"]:
            candidate.reject(REJECTION_ASPECT)
        if border_density < CHECKBOX_PARAMETERS["min_border_density"]:
            candidate.reject(REJECTION_BORDER)
        if interior_density > CHECKBOX_PARAMETERS["max_interior_ink_density"]:
            candidate.reject(REJECTION_INTERIOR)
        if not closed_contour:
            candidate.reject(REJECTION_OPEN)
        if arbitration["selected_control_type"] == "RADIO_CONTROL_CANDIDATE":
            candidate.reject(REJECTION_RADIO)
        if (
            ocr_features["ocr_genuine_content_inside"]
            and float(ocr_features["final_ocr_penalty"]) >= CHECKBOX_PARAMETERS["ocr_hard_rejection_penalty"]
        ):
            candidate.reject(REJECTION_OCR)
        if inside_table:
            candidate.reject(REJECTION_TABLE)
        if character_pattern:
            candidate.reject(REJECTION_CHARACTER)
        if final_score < CHECKBOX_PARAMETERS["min_checkbox_score"]:
            candidate.reject(REJECTION_SCORE)

    accepted: list[CheckboxCandidate] = []
    for candidate in sorted(candidates, key=_duplicate_priority):
        if not candidate.accepted:
            continue
        duplicate = next((item for item in accepted if _duplicates(candidate, item)), None)
        if duplicate is not None:
            candidate.reject(REJECTION_DUPLICATE)
            candidate.parent_candidate_ids.append(duplicate.candidate_id)
            duplicate.child_candidate_ids.append(candidate.candidate_id)
        else:
            accepted.append(candidate)
    accepted.sort(key=lambda item: (item.bbox[1], item.bbox[0], item.candidate_id))
    groups = group_checkboxes(accepted)
    return {
        "raw": candidates,
        "filtered": accepted,
        "rejected": sorted([item for item in candidates if not item.accepted], key=lambda item: (item.bbox[1], item.bbox[0], item.candidate_id)),
        "groups": groups,
        "binary": binary,
        "edges": edges,
    }


def group_checkboxes(candidates: Sequence[CheckboxCandidate]) -> list[dict[str, object]]:
    groups: list[list[CheckboxCandidate]] = []
    used: set[str] = set()
    diagonal_by_candidate = {item.candidate_id: max(1.0, float(np.hypot(item.page_width, item.page_height))) for item in candidates}
    for candidate in candidates:
        if candidate.candidate_id in used or bool(candidate.features.get("inside_possible_table")):
            continue
        cx, cy = _center(candidate.bbox)
        compatible = []
        for other in candidates:
            if other.candidate_id == candidate.candidate_id or other.candidate_id in used or bool(other.features.get("inside_possible_table")):
                continue
            ox, oy = _center(other.bbox)
            size_difference = max(abs(candidate.width - other.width), abs(candidate.height - other.height)) / max(1, max(candidate.width, candidate.height))
            aligned = (
                abs(cy - oy) / max(1, candidate.page_height) <= CHECKBOX_PARAMETERS["group_alignment_normalized"]
                or abs(cx - ox) / max(1, candidate.page_width) <= CHECKBOX_PARAMETERS["group_alignment_normalized"]
            )
            close = _center_distance(candidate.bbox, other.bbox) / diagonal_by_candidate[candidate.candidate_id] <= CHECKBOX_PARAMETERS["group_max_gap_normalized"]
            if size_difference <= CHECKBOX_PARAMETERS["group_max_size_difference_ratio"] and aligned and close:
                compatible.append(other)
        members = [candidate, *compatible]
        if len(members) < CHECKBOX_PARAMETERS["group_min_members"]:
            continue
        members.sort(key=lambda item: (item.bbox[1], item.bbox[0], item.candidate_id))
        groups.append(members)
        used.update(item.candidate_id for item in members)
    result = []
    for index, members in enumerate(sorted(groups, key=lambda items: (items[0].bbox[1], items[0].bbox[0])), 1):
        group_id = f"checkbox_group_{index:03d}"
        for item in members:
            item.group_id = group_id
        xs1, ys1, xs2, ys2 = zip(*(item.bbox for item in members))
        centers = [_center(item.bbox) for item in members]
        orientation = "horizontal" if np.ptp([item[0] for item in centers]) >= np.ptp([item[1] for item in centers]) else "vertical"
        result.append({
            "group_id": group_id,
            "orientation": orientation,
            "pixel_bbox": [min(xs1), min(ys1), max(xs2), max(ys2)],
            "normalized_bbox": [
                round(min(xs1) / members[0].page_width, 6),
                round(min(ys1) / members[0].page_height, 6),
                round(max(xs2) / members[0].page_width, 6),
                round(max(ys2) / members[0].page_height, 6),
            ],
            "member_control_ids": [item.candidate_id for item in members],
            "nearby_group_label": "",
            "option_labels": [str(item.features.get("nearby_ocr_text", "")) for item in members],
            "grouping_confidence": round(float(np.mean([item.confidence for item in members])), 6),
        })
    return result


def draw_checkbox_overlay(image: np.ndarray, candidates: Iterable[CheckboxCandidate]) -> np.ndarray:
    overlay = image.copy()
    for candidate in candidates:
        color = (40, 190, 40) if candidate.accepted else (40, 40, 220)
        x1, y1, x2, y2 = candidate.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2 if candidate.accepted else 1)
        cv2.putText(overlay, candidate.candidate_id, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return overlay
