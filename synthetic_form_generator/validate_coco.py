"""Validate COCO annotations generated for PP-DocLayoutV3 training."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_file", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.annotation_file.read_text(encoding="utf-8"))
    images = {entry["id"]: entry for entry in payload.get("images", [])}
    categories = {entry["id"] for entry in payload.get("categories", [])}
    grouped: dict[int, list[dict]] = defaultdict(list)
    errors: list[str] = []

    for annotation in payload.get("annotations", []):
        annotation_id = annotation.get("id", "unknown")
        image_id = annotation.get("image_id")
        if image_id not in images:
            errors.append(f"annotation {annotation_id}: unknown image_id {image_id}")
            continue
        if annotation.get("category_id") not in categories:
            errors.append(f"annotation {annotation_id}: unknown category_id")
        bbox = annotation.get("bbox", [])
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            errors.append(f"annotation {annotation_id}: invalid bbox {bbox}")
            continue
        image = images[image_id]
        x, y, width, height = bbox
        if x < 0 or y < 0 or x + width > image["width"] or y + height > image["height"]:
            errors.append(f"annotation {annotation_id}: bbox outside image bounds")
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, list) or not segmentation or len(segmentation[0]) < 6:
            errors.append(f"annotation {annotation_id}: missing/invalid polygon")
        if not isinstance(annotation.get("read_order"), int) or annotation["read_order"] < 0:
            errors.append(f"annotation {annotation_id}: missing/invalid read_order")
        grouped[image_id].append(annotation)

    for image_id, items in grouped.items():
        order = sorted(item["read_order"] for item in items if isinstance(item.get("read_order"), int))
        if order != list(range(len(order))):
            errors.append(f"image {image_id}: read_order must be consecutive from 0, found {order}")

    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(
        f"Valid: {len(images)} images, {len(payload.get('annotations', []))} annotations, "
        f"{len(categories)} categories."
    )


if __name__ == "__main__":
    main()
