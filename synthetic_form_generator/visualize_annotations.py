"""Render COCO form-region annotations as labelled bounding-box overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


PALETTE = [
    (220, 38, 38), (37, 99, 235), (22, 163, 74), (217, 119, 6),
    (147, 51, 234), (8, 145, 178), (190, 24, 93), (101, 163, 13),
]


def color_for(category_id: int) -> tuple[int, int, int]:
    return PALETTE[(category_id - 1) % len(PALETTE)]


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")):
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def label_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, color: tuple[int, int, int], canvas_width: int) -> None:
    x, y = xy
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    width, height = right - left, bottom - top
    x = max(0, min(x, canvas_width - width - 6))
    y = max(0, y - height - 8)
    draw.rectangle((x, y, x + width + 6, y + height + 5), fill=color)
    draw.text((x + 3, y + 1), text, font=font, fill=(255, 255, 255))


def visualise(image: Image.Image, annotations: list[dict[str, Any]], categories: dict[int, str], show_polygons: bool) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = load_font(max(18, image.width // 90))
    for annotation in sorted(annotations, key=lambda item: item.get("area", 0), reverse=True):
        x, y, width, height = annotation["bbox"]
        x2, y2 = x + width, y + height
        color = color_for(annotation["category_id"])
        if show_polygons and annotation.get("segmentation"):
            points = annotation["segmentation"][0]
            draw.line([(points[index], points[index + 1]) for index in range(0, len(points), 2)] + [(points[0], points[1])], fill=color, width=4)
        else:
            draw.rectangle((x, y, x2, y2), outline=color, width=4)
        name = categories[annotation["category_id"]]
        label_box(draw, (int(x), int(y)), name, font, color, image.width)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_file", type=Path, help="COCO JSON file, such as annotations/instances_all.json")
    parser.add_argument("--images", type=Path, default=None, help="Image directory; defaults to the dataset's images directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for labelled PNG previews")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of pages to render")
    parser.add_argument("--image-id", type=int, action="append", help="Render a specific image ID; may be repeated")
    parser.add_argument("--polygons", action="store_true", help="Draw segmentation polygons instead of boxes")
    args = parser.parse_args()

    source = json.loads(args.annotation_file.read_text(encoding="utf-8"))
    images_dir = args.images or args.annotation_file.parent.parent / "images"
    args.output.mkdir(parents=True, exist_ok=True)
    categories = {item["id"]: item["name"] for item in source["categories"]}
    selected = set(args.image_id or [])
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in source["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    image_records = source["images"]
    if selected:
        image_records = [record for record in image_records if record["id"] in selected]
    if args.limit is not None:
        image_records = image_records[:args.limit]
    if not image_records:
        raise ValueError("No matching images found.")

    for record in image_records:
        image_path = images_dir / record["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as image:
            rendered = visualise(image, annotations_by_image.get(record["id"], []), categories, args.polygons)
            rendered.save(args.output / f"{Path(record['file_name']).stem}_annotations.png")
    print(f"Rendered {len(image_records)} annotated preview(s) in {args.output.resolve()}")


if __name__ == "__main__":
    main()
