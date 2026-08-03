#!/usr/bin/env python3
"""Verify the local CPU runtime and the exported PP-DocLayoutV3 files."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "pp_doclayout_v3_epoch29_deployment_v1"
REQUIRED_MODEL_FILES = (
    "inference.json",
    "inference.pdiparams",
    "inference.yml",
    "categories.json",
    "metadata.json",
)


def main() -> int:
    import paddle
    import paddlex
    import yaml

    print("PaddlePaddle:", paddle.__version__)
    print("PaddleX:", importlib.metadata.version("paddlex"))
    print("Paddle compiled with CUDA:", paddle.is_compiled_with_cuda())
    print("Selected device: cpu")

    missing = [
        filename
        for filename in REQUIRED_MODEL_FILES
        if not (MODEL_DIR / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing model files under {MODEL_DIR}: {', '.join(missing)}"
        )

    inference_config = yaml.safe_load(
        (MODEL_DIR / "inference.yml").read_text(encoding="utf-8")
    )
    categories = json.loads(
        (MODEL_DIR / "categories.json").read_text(encoding="utf-8")
    )
    config_labels = inference_config.get("label_list", [])
    category_labels = [
        item["name"] for item in sorted(categories, key=lambda item: item["id"])
    ]

    if config_labels != category_labels:
        raise RuntimeError(
            "inference.yml label_list does not match categories.json"
        )
    if len(config_labels) != 13:
        raise RuntimeError(
            f"Expected 13 model classes, found {len(config_labels)}"
        )

    print("Model directory:", MODEL_DIR)
    print("Model classes:", len(config_labels))
    print("Labels:", ", ".join(config_labels))
    print("Environment verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
