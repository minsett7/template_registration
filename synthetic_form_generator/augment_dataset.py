"""Create scan-like augmented form pages while keeping COCO annotations aligned.

The pipeline applies brightness/contrast changes, blur, noise, shadows, JPEG
compression, and a small page rotation.  Bounding boxes and segmentation
polygons are updated automatically for the geometric rotation.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def rotate_point(x: float, y: float, angle: float, width: int, height: int) -> tuple[float, float]:
    """Map a point through Pillow's expand=False rotation around image centre."""
    radians = math.radians(angle)
    cos_angle, sin_angle = math.cos(radians), math.sin(radians)
    center_x, center_y = width / 2, height / 2
    dx, dy = x - center_x, y - center_y
    return center_x + cos_angle * dx + sin_angle * dy, center_y - sin_angle * dx + cos_angle * dy


def transformed_annotation(annotation: dict[str, Any], angle: float, width: int, height: int) -> dict[str, Any] | None:
    copied = deepcopy(annotation)
    polygon = annotation.get("segmentation", [[]])[0]
    if not polygon:
        x, y, box_width, box_height = annotation["bbox"]
        polygon = [x, y, x + box_width, y, x + box_width, y + box_height, x, y + box_height]
    points = [rotate_point(polygon[index], polygon[index + 1], angle, width, height) for index in range(0, len(polygon), 2)]
    clipped = [(max(0.0, min(width, x)), max(0.0, min(height, y))) for x, y in points]
    xs, ys = [point[0] for point in clipped], [point[1] for point in clipped]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    copied["segmentation"] = [[coordinate for point in clipped for coordinate in point]]
    copied["bbox"] = [x1, y1, x2 - x1, y2 - y1]
    copied["area"] = (x2 - x1) * (y2 - y1)
    return copied


def add_shadow(image: Image.Image, rng: random.Random) -> Image.Image:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    alpha = rng.randint(10, 38)
    if rng.choice([True, False]):
        draw.polygon([(0, 0), (rng.randint(width // 4, width // 2), 0), (0, height)], fill=(0, 0, 0, alpha))
    else:
        draw.polygon([(width, 0), (width, height), (rng.randint(width // 2, width), height)], fill=(0, 0, 0, alpha))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def add_noise(image: Image.Image, rng: random.Random, amount: int) -> Image.Image:
    pixels = image.load()
    width, height = image.size
    for _ in range(amount):
        x, y = rng.randrange(width), rng.randrange(height)
        current = pixels[x, y]
        delta = rng.randint(-26, 26)
        pixels[x, y] = tuple(max(0, min(255, channel + delta)) for channel in current)
    return image


def jpeg_round_trip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def augment(image: Image.Image, rng: random.Random) -> tuple[Image.Image, dict[str, Any]]:
    angle = rng.uniform(-3.0, 3.0)
    result = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    brightness = rng.uniform(0.76, 1.15)
    contrast = rng.uniform(0.78, 1.14)
    result = ImageEnhance.Brightness(result).enhance(brightness)
    result = ImageEnhance.Contrast(result).enhance(contrast)
    if rng.random() < 0.65:
        result = add_shadow(result, rng)
    if rng.random() < 0.55:
        result = result.filter(ImageFilter.GaussianBlur(rng.uniform(0.15, 0.85)))
    if rng.random() < 0.65:
        result = add_noise(result, rng, amount=max(500, (result.width * result.height) // 2200))
    jpeg_quality = rng.randint(55, 93)
    result = jpeg_round_trip(result, jpeg_quality)
    return result, {"rotation_degrees": round(angle, 3), "brightness": round(brightness, 3), "contrast": round(contrast, 3), "jpeg_quality": jpeg_quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_file", type=Path, help="Source COCO annotation JSON")
    parser.add_argument("--images", type=Path, default=None, help="Source images directory")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset directory")
    parser.add_argument("--copies", type=int, default=3, help="Augmented copies per source page")
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.copies < 1:
        raise ValueError("--copies must be at least 1")

    source = json.loads(args.annotation_file.read_text(encoding="utf-8"))
    images_dir = args.images or args.annotation_file.parent.parent / "images"
    output_images = args.output / "images"
    output_annotations = args.output / "annotations"
    output_images.mkdir(parents=True, exist_ok=True)
    output_annotations.mkdir(parents=True, exist_ok=True)
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in source["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)
    result: dict[str, Any] = {"info": {"description": "Augmented Burmese insurance forms", "source": str(args.annotation_file)}, "images": [], "annotations": [], "categories": source["categories"]}
    manifest: list[dict[str, Any]] = []
    rng = random.Random(args.seed)
    image_id = 1
    annotation_id = 1

    for source_image in source["images"]:
        image_path = images_dir / source_image["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as opened:
            base_image = opened.convert("RGB")
        for copy_index in range(1, args.copies + 1):
            augmented, settings = augment(base_image.copy(), rng)
            filename = f"{Path(source_image['file_name']).stem}_aug_{copy_index:02d}.png"
            augmented.save(output_images / filename)
            result["images"].append({"id": image_id, "file_name": filename, "width": base_image.width, "height": base_image.height, "source_image_id": source_image["id"], "group_id": str(source_image.get("group_id", f"source_{source_image['id']}"))})
            kept = 0
            for source_annotation in annotations_by_image[source_image["id"]]:
                updated = transformed_annotation(source_annotation, settings["rotation_degrees"], base_image.width, base_image.height)
                if updated is None:
                    continue
                updated["id"] = annotation_id
                updated["image_id"] = image_id
                result["annotations"].append(updated)
                annotation_id += 1
                kept += 1
            manifest.append({"file_name": filename, "source_file": source_image["file_name"], "source_image_id": source_image["id"], "settings": settings, "annotations": kept})
            image_id += 1

    (output_annotations / "instances_augmented.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "augmentation_manifest.json").write_text(json.dumps({"seed": args.seed, "copies_per_page": args.copies, "pages": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(result['images'])} augmented pages and {len(result['annotations'])} annotations in {args.output.resolve()}")


if __name__ == "__main__":
    main()
