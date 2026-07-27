"""Create deterministic train/validation/test COCO splits without splitting groups.

For synthetic data, each image is its own group.  For real two-page forms, add a
`group_id` field to the COCO image records with the same value for both pages.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def make_subset(source: dict[str, Any], selected_ids: set[int]) -> dict[str, Any]:
    images = [image for image in source["images"] if image["id"] in selected_ids]
    annotations = [annotation for annotation in source["annotations"] if annotation["image_id"] in selected_ids]
    return {"info": source.get("info", {}), "licenses": source.get("licenses", []), "images": images, "annotations": annotations, "categories": source["categories"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=float, default=0.80)
    parser.add_argument("--val", type=float, default=0.10)
    parser.add_argument("--test", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()
    if round(args.train + args.val + args.test, 6) != 1.0:
        raise ValueError("--train, --val, and --test must sum to 1.0")

    source = json.loads(args.annotation_file.read_text(encoding="utf-8"))
    groups: dict[str, list[int]] = defaultdict(list)
    for image in source["images"]:
        groups[str(image.get("group_id", image["id"]))].append(image["id"])
    group_ids = list(groups)
    random.Random(args.seed).shuffle(group_ids)
    group_total = len(group_ids)
    train_end = round(group_total * args.train)
    val_end = train_end + round(group_total * args.val)
    assignments = {
        "train": group_ids[:train_end],
        "val": group_ids[train_end:val_end],
        "test": group_ids[val_end:],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"seed": args.seed, "splits": {}}
    for name, selected_groups in assignments.items():
        image_ids = {image_id for group_id in selected_groups for image_id in groups[group_id]}
        subset = make_subset(source, image_ids)
        (args.output / f"instances_{name}.json").write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["splits"][name] = {"groups": selected_groups, "images": len(subset["images"]), "annotations": len(subset["annotations"])}
    (args.output / "split_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
