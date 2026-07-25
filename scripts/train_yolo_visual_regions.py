#!/usr/bin/env python3
"""Fine-tune a pretrained YOLO11 detector for form visual regions.

Prerequisite: run export_yolo_visual_regions.py and review its report. This
script trains from pretrained weights; it deliberately does not train from
scratch because the current dataset is a small pilot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CLASSES = [
    "INPUT_LINE",
    "TEXT_INPUT_BOX",
    "MULTILINE_BOX",
    "CHECKBOX",
    "RADIO_BUTTON",
    "TABLE",
    "SIGNATURE_AREA",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "yolo_visual_regions" / "dataset.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO11 weights or a local checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280, help="Use 1280 initially to preserve thin controls.")
    parser.add_argument("--batch", type=int, default=4, help="Lower this when GPU memory is insufficient.")
    parser.add_argument("--device", default=None, help="For example: 0 for first GPU, cpu, or omit for auto.")
    parser.add_argument("--project", type=Path, default=ROOT / "artifacts" / "yolo")
    parser.add_argument("--name", default="visual_regions_pilot_v1")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate best.pt on the configured test split after training.")
    return parser.parse_args()


def load_data_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"YOLO dataset configuration is missing: {path}")
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to read dataset.yaml. Install it with: pip install pyyaml") from error
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping.")
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[index] if index in names else names[str(index)] for index in range(len(names))]
    if names != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected class order in {path}: {names!r}. Expected: {EXPECTED_CLASSES!r}")
    dataset_root = Path(str(data.get("path", path.parent))).resolve()
    for split in ("train", "val"):
        directory = dataset_root / str(data.get(split, ""))
        if not directory.is_dir() or not any(directory.iterdir()):
            raise ValueError(f"Dataset {split!r} image directory is empty or missing: {directory}")
    return data


def main() -> int:
    args = parse_args()
    data_path = args.data.resolve()
    load_data_config(data_path)
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is not installed. Install it in the project environment with: "
            ".\\.venv\\Scripts\\python.exe -m pip install ultralytics"
        ) from error

    train_args: dict[str, Any] = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(args.project.resolve()),
        "name": args.name,
        "patience": args.patience,
        "workers": args.workers,
        "pretrained": True,
        "seed": 42,
        "plots": True,
    }
    if args.device is not None:
        train_args["device"] = args.device
    model = YOLO(args.model)
    model.train(**train_args)

    run_dir = args.project.resolve() / args.name
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training completed but best weights were not found: {best_weights}")
    print(f"Best checkpoint: {best_weights}")

    if args.evaluate_test:
        test_model = YOLO(str(best_weights))
        test_args: dict[str, Any] = {"data": str(data_path), "split": "test", "imgsz": args.imgsz, "plots": True}
        if args.device is not None:
            test_args["device"] = args.device
        metrics = test_model.val(**test_args)
        print("Held-out test evaluation complete.")
        print(metrics)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
