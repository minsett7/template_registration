"""Create deterministic geometry-aware variants of real PP-DocLayoutV3 pages.

Each page receives one homography combining mild rotation, scale, translation,
and perspective. The identical matrix is applied to every annotation polygon.
Photometric scan effects are applied only after geometry is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "data" / "pp_doclayout_v3" / "05_paddlex_exports" / "v1"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data"
    / "pp_doclayout_v3"
    / "03_synthetic"
    / "augmented_real_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copies", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files owned by this augmenter inside --output.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_output(output: Path, overwrite: bool) -> tuple[Path, Path, Path]:
    images = output / "images"
    masks = output / "images_mask"
    annotations = output / "annotations"
    owned = [
        annotations / "instance_augmented_real.json",
        output / "augmentation_manifest.json",
    ]
    existing = [path for path in owned if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Augmentation output already exists. Review it, then use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    if overwrite:
        for directory in (images, masks):
            if directory.is_dir():
                for path in directory.glob("*_aug_*.png"):
                    path.unlink()
        for path in owned:
            if path.is_file():
                path.unlink()
    for directory in (images, masks, annotations):
        directory.mkdir(parents=True, exist_ok=True)
    return images, masks, annotations


def rotate_points(
    points: np.ndarray,
    center_x: float,
    center_y: float,
    angle_degrees: float,
    translation_x: float,
    translation_y: float,
) -> np.ndarray:
    radians = math.radians(angle_degrees)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    result = points.copy()
    dx = points[:, 0] - center_x
    dy = points[:, 1] - center_y
    result[:, 0] = center_x + cosine * dx - sine * dy + translation_x
    result[:, 1] = center_y + sine * dx + cosine * dy + translation_y
    return result


def build_homography(
    width: int, height: int, rng: random.Random
) -> tuple[np.ndarray, dict[str, Any]]:
    source = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    inset_x = rng.uniform(32.0, 54.0)
    inset_y = rng.uniform(28.0, 52.0)
    destination = np.float32(
        [
            [inset_x, inset_y],
            [width - 1 - inset_x, inset_y],
            [width - 1 - inset_x, height - 1 - inset_y],
            [inset_x, height - 1 - inset_y],
        ]
    )
    angle = rng.uniform(-1.5, 1.5)
    translation_x = rng.uniform(-5.0, 5.0)
    translation_y = rng.uniform(-5.0, 5.0)
    destination = rotate_points(
        destination,
        width / 2,
        height / 2,
        angle,
        translation_x,
        translation_y,
    )
    perspective_x = width * 0.006
    perspective_y = height * 0.004
    jitter = np.float32(
        [
            [rng.uniform(-perspective_x, perspective_x), rng.uniform(-perspective_y, perspective_y)]
            for _ in range(4)
        ]
    )
    destination += jitter
    destination[:, 0] = np.clip(destination[:, 0], 2.0, width - 3.0)
    destination[:, 1] = np.clip(destination[:, 1], 2.0, height - 3.0)
    matrix = cv2.getPerspectiveTransform(source, destination.astype(np.float32))
    settings = {
        "rotation_degrees": round(angle, 4),
        "translation_x": round(translation_x, 4),
        "translation_y": round(translation_y, 4),
        "inset_x": round(inset_x, 4),
        "inset_y": round(inset_y, 4),
        "destination_corners": [
            [round(float(x), 4), round(float(y), 4)] for x, y in destination
        ],
        "homography": [
            [round(float(value), 10) for value in row] for row in matrix
        ],
    }
    return matrix, settings


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


def transform_annotation(
    annotation: dict[str, Any],
    matrix: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    polygon = annotation.get("segmentation", [[]])[0]
    if not polygon:
        x, y, box_width, box_height = annotation["bbox"]
        polygon = [
            x,
            y,
            x + box_width,
            y,
            x + box_width,
            y + box_height,
            x,
            y + box_height,
        ]
    source_points = np.float32(polygon).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(source_points, matrix).reshape(-1, 2)
    transformed[:, 0] = np.clip(transformed[:, 0], 0.0, width - 0.001)
    transformed[:, 1] = np.clip(transformed[:, 1], 0.0, height - 0.001)
    minimum = transformed.min(axis=0)
    maximum = transformed.max(axis=0)
    box_width = float(maximum[0] - minimum[0])
    box_height = float(maximum[1] - minimum[1])
    if box_width < 1.0 or box_height < 1.0:
        raise ValueError(f"Transformed annotation collapsed: {annotation['id']}")
    copied = deepcopy(annotation)
    copied["bbox"] = [
        round(float(minimum[0]), 3),
        round(float(minimum[1]), 3),
        round(box_width, 3),
        round(box_height, 3),
    ]
    copied["segmentation"] = [
        [round(float(value), 3) for value in transformed.flatten()]
    ]
    copied["area"] = round(polygon_area(transformed), 3)
    copied["source_annotation_id"] = int(annotation["id"])
    return copied


def warp_image(image: Image.Image, matrix: np.ndarray) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    warped = cv2.warpPerspective(
        rgb,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(warped, mode="RGB")


def add_shadow(image: Image.Image, rng: random.Random) -> Image.Image:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    alpha = rng.randint(8, 28)
    if rng.choice([True, False]):
        edge = rng.randint(width // 5, width // 2)
        draw.polygon([(0, 0), (edge, 0), (0, height)], fill=(0, 0, 0, alpha))
    else:
        edge = rng.randint(width // 2, width * 4 // 5)
        draw.polygon(
            [(width, 0), (width, height), (edge, height)],
            fill=(0, 0, 0, alpha),
        )
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def add_uneven_illumination(
    image: Image.Image, rng: random.Random
) -> tuple[Image.Image, dict[str, float]]:
    array = np.asarray(image, dtype=np.float32)
    height, width = array.shape[:2]
    left = rng.uniform(0.9, 1.04)
    right = rng.uniform(0.9, 1.04)
    vertical = rng.uniform(-0.025, 0.025)
    horizontal_gradient = np.linspace(left, right, width, dtype=np.float32)
    vertical_gradient = np.linspace(1.0 - vertical, 1.0 + vertical, height, dtype=np.float32)
    illumination = vertical_gradient[:, None] * horizontal_gradient[None, :]
    array *= illumination[:, :, None]
    return (
        Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB"),
        {
            "illumination_left": round(left, 4),
            "illumination_right": round(right, 4),
            "illumination_vertical": round(vertical, 4),
        },
    )


def jpeg_round_trip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def apply_photometric_effects(
    image: Image.Image,
    rng: random.Random,
    numpy_rng: np.random.Generator,
) -> tuple[Image.Image, dict[str, Any]]:
    brightness = rng.uniform(0.84, 1.1)
    contrast = rng.uniform(0.84, 1.12)
    result = ImageEnhance.Brightness(image).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)
    result, illumination = add_uneven_illumination(result, rng)
    shadow = rng.random() < 0.55
    if shadow:
        result = add_shadow(result, rng)
    downsample_factor = rng.uniform(0.72, 1.0)
    if downsample_factor < 0.96:
        original_size = result.size
        reduced = (
            max(256, round(result.width * downsample_factor)),
            max(256, round(result.height * downsample_factor)),
        )
        result = result.resize(reduced, Image.Resampling.LANCZOS).resize(
            original_size, Image.Resampling.BICUBIC
        )
    blur_radius = 0.0
    if rng.random() < 0.5:
        blur_radius = rng.uniform(0.1, 0.65)
        result = result.filter(ImageFilter.GaussianBlur(blur_radius))
    noise_sigma = rng.uniform(0.0, 3.2)
    if noise_sigma > 0.25:
        array = np.asarray(result, dtype=np.float32)
        noise = numpy_rng.normal(0.0, noise_sigma, array.shape)
        result = Image.fromarray(
            np.clip(array + noise, 0, 255).astype(np.uint8), mode="RGB"
        )
    jpeg_quality = rng.randint(68, 95)
    result = jpeg_round_trip(result, jpeg_quality)
    settings: dict[str, Any] = {
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "shadow": shadow,
        "downsample_factor": round(downsample_factor, 4),
        "blur_radius": round(blur_radius, 4),
        "noise_sigma": round(noise_sigma, 4),
        "jpeg_quality": jpeg_quality,
    }
    settings.update(illumination)
    return result, settings


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_payload(payload: dict[str, Any], expected_images: int) -> None:
    images = {int(item["id"]): item for item in payload["images"]}
    categories = {int(item["id"]) for item in payload["categories"]}
    if len(images) != expected_images:
        raise ValueError(
            f"Expected {expected_images} images, found {len(images)}."
        )
    annotation_ids: set[int] = set()
    grouped: dict[int, list[int]] = defaultdict(list)
    for annotation in payload["annotations"]:
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise ValueError(f"Duplicate annotation ID: {annotation_id}")
        annotation_ids.add(annotation_id)
        image = images[int(annotation["image_id"])]
        if int(annotation["category_id"]) not in categories:
            raise ValueError("Unknown category ID.")
        x, y, width, height = annotation["bbox"]
        if width <= 0 or height <= 0:
            raise ValueError(f"Non-positive bbox: {annotation_id}")
        if (
            x < 0
            or y < 0
            or x + width > image["width"] + 0.01
            or y + height > image["height"] + 0.01
        ):
            raise ValueError(f"Out-of-bounds bbox: {annotation_id}")
        polygon = annotation.get("segmentation")
        if (
            not isinstance(polygon, list)
            or len(polygon) != 1
            or len(polygon[0]) != 8
        ):
            raise ValueError(f"Invalid quadrilateral: {annotation_id}")
        grouped[int(annotation["image_id"])].append(
            int(annotation["read_order"])
        )
    for image_id, orders in grouped.items():
        if sorted(orders) != list(range(len(orders))):
            raise ValueError(f"Non-consecutive read_order for image {image_id}.")


def main() -> int:
    args = parse_args()
    if args.copies < 1:
        raise ValueError("--copies must be at least 1.")
    source_root = args.source.resolve()
    output = args.output.resolve()
    source = read_json(source_root / "annotations" / "instance_train.json")
    source_images = source_root / "images"
    images_dir, masks_dir, annotations_dir = prepare_output(
        output, args.overwrite
    )
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in source["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    result: dict[str, Any] = {
        "info": {
            "description": "Geometry-aware variants of validated real training pages",
            "version": "1.0.0",
            "source": str(source_root),
            "seed": args.seed,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": source["categories"],
    }
    manifest_pages: list[dict[str, Any]] = []
    class_names = {
        int(category["id"]): str(category["name"])
        for category in source["categories"]
    }
    counts: Counter[str] = Counter({name: 0 for name in class_names.values()})
    next_image_id = 1
    next_annotation_id = 1

    for source_record in source["images"]:
        source_image_id = int(source_record["id"])
        source_path = source_images / str(source_record["file_name"])
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        with Image.open(source_path) as opened:
            original = opened.convert("RGB")
        width, height = original.size
        for copy_index in range(1, args.copies + 1):
            page_seed = (
                args.seed
                + source_image_id * 100_003
                + copy_index * 1_009
            )
            rng = random.Random(page_seed)
            numpy_rng = np.random.default_rng(page_seed ^ 0x5A17)
            matrix, geometry = build_homography(width, height, rng)
            augmented = warp_image(original, matrix)
            augmented, appearance = apply_photometric_effects(
                augmented, rng, numpy_rng
            )
            filename = (
                f"{Path(str(source_record['file_name'])).stem}"
                f"_aug_{copy_index:02d}.png"
            )
            image_path = images_dir / filename
            mask_path = masks_dir / filename
            augmented.save(image_path)
            shutil.copyfile(image_path, mask_path)
            if sha256(image_path) != sha256(mask_path):
                raise ValueError(f"Image/mask mismatch: {filename}")
            result["images"].append(
                {
                    "id": next_image_id,
                    "file_name": filename,
                    "width": width,
                    "height": height,
                    "split": "train",
                    "group_id": str(source_record["group_id"]),
                    "form_family": source_record.get("form_family"),
                    "source_type": "augmented_real",
                    "source_image_id": source_image_id,
                    "source_file_name": source_record["file_name"],
                    "augmentation_index": copy_index,
                    "seed": page_seed,
                }
            )
            source_annotations = annotations_by_image[source_image_id]
            for source_annotation in source_annotations:
                transformed = transform_annotation(
                    source_annotation, matrix, width, height
                )
                transformed["id"] = next_annotation_id
                transformed["image_id"] = next_image_id
                result["annotations"].append(transformed)
                counts[class_names[int(transformed["category_id"])]] += 1
                next_annotation_id += 1
            manifest_pages.append(
                {
                    "image_id": next_image_id,
                    "file_name": filename,
                    "source_image_id": source_image_id,
                    "source_file_name": source_record["file_name"],
                    "group_id": str(source_record["group_id"]),
                    "augmentation_index": copy_index,
                    "seed": page_seed,
                    "annotations": len(source_annotations),
                    "geometry": geometry,
                    "appearance": appearance,
                    "sha256": sha256(image_path),
                }
            )
            next_image_id += 1

    expected_images = len(source["images"]) * args.copies
    expected_annotations = len(source["annotations"]) * args.copies
    if len(result["annotations"]) != expected_annotations:
        raise ValueError(
            f"Expected {expected_annotations} annotations, "
            f"found {len(result['annotations'])}."
        )
    validate_payload(result, expected_images)
    annotation_path = annotations_dir / "instance_augmented_real.json"
    annotation_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "generator": Path(__file__).name,
        "generator_version": "1.0.0",
        "dataset_role": "training_only",
        "source": str(source_root),
        "seed": args.seed,
        "source_pages": len(source["images"]),
        "copies_per_page": args.copies,
        "generated_pages": expected_images,
        "generated_annotations": expected_annotations,
        "class_counts": dict(sorted(counts.items())),
        "geometry_policy": (
            "Recorded homography applied to image and every segmentation polygon."
        ),
        "images_mask_policy": "Byte-identical copy of each augmented image.",
        "pages": manifest_pages,
    }
    (output / "augmentation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Generated {expected_images} augmented real pages and "
        f"{expected_annotations} annotations in {output}"
    )
    print("Class counts:")
    for category in source["categories"]:
        name = str(category["name"])
        print(f"  {name}: {counts[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
