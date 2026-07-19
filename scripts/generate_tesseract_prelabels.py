"""Generate static Tesseract OCR predictions for the Label Studio pilot.

The generated task JSON matches configs/label_studio/template_registration.xml.
Tesseract word results are grouped into OCR lines for easier semantic review in
Label Studio. The original word-level OCR data is also saved for future LayoutLM
dataset preparation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytesseract
from PIL import Image
from pytesseract import Output


DEFAULT_IMAGES = (
    "Vehicle Damage Claim Form - Page(1).png",
    "Vehicle Damage Claim Form - Page(2).png",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Label Studio OCR predictions with Tesseract."
    )
    parser.add_argument(
        "images",
        nargs="*",
        type=Path,
        default=[Path(name) for name in DEFAULT_IMAGES],
        help="Input images. Defaults to the two blank claim-form pages.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/prelabels/tesseract_blank_pages.json"),
        help="Label Studio task JSON output.",
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=Path("data/prelabels/tesseract_words.json"),
        help="Word-level Tesseract output for later LayoutLM preparation.",
    )
    parser.add_argument("--languages", default="eng+mya")
    parser.add_argument("--psm", type=int, default=3)
    parser.add_argument("--min-confidence", type=float, default=50.0)
    parser.add_argument(
        "--document-root",
        type=Path,
        default=Path.cwd(),
        help="Label Studio local-file document root.",
    )
    parser.add_argument(
        "--storage-directory",
        type=Path,
        default=Path("data/label_studio_images"),
        help=(
            "Subdirectory registered as Local Files source storage in Label Studio. "
            "Input images are copied here before task JSON is generated."
        ),
    )
    parser.add_argument(
        "--tesseract-cmd",
        type=Path,
        help="Explicit tesseract executable path when it is not on PATH.",
    )
    return parser.parse_args()


def configure_tesseract(explicit_command: Path | None) -> str:
    candidates: list[Path] = []
    if explicit_command:
        candidates.append(explicit_command)

    path_command = shutil.which("tesseract")
    if path_command:
        candidates.append(Path(path_command))

    if sys.platform == "win32":
        candidates.extend(
            [
                Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate.resolve())
            return str(candidate.resolve())

    raise FileNotFoundError(
        "Tesseract was not found. Add it to PATH or pass --tesseract-cmd."
    )


def validate_languages(language_expression: str) -> None:
    installed = set(pytesseract.get_languages(config=""))
    requested = set(language_expression.split("+"))
    missing = sorted(requested - installed)
    if missing:
        raise RuntimeError(
            "Missing Tesseract language data: "
            + ", ".join(missing)
            + ". Installed languages: "
            + ", ".join(sorted(installed))
        )


def percent(value: int | float, total: int) -> float:
    return round(float(value) / total * 100.0, 6)


def local_file_url(image: Path, document_root: Path) -> str:
    resolved_image = image.resolve()
    resolved_root = document_root.resolve()
    try:
        relative = resolved_image.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Image {resolved_image} is outside document root {resolved_root}."
        ) from exc

    relative_url = "/".join(quote(part) for part in relative.parts)
    return f"/data/local-files/?d={relative_url}"


def stage_image(image: Path, storage_directory: Path) -> Path:
    storage_directory.mkdir(parents=True, exist_ok=True)
    destination = storage_directory / image.name
    if image.resolve() != destination.resolve():
        shutil.copy2(image, destination)
    return destination


def extract_words(
    image_path: Path,
    languages: str,
    psm: int,
    min_confidence: float,
) -> tuple[int, int, list[dict[str, Any]]]:
    with Image.open(image_path) as image:
        width, height = image.size
        data = pytesseract.image_to_data(
            image,
            lang=languages,
            config=f"--oem 1 --psm {psm}",
            output_type=Output.DICT,
        )

    words: list[dict[str, Any]] = []
    for index, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue

        if not text or confidence < min_confidence:
            continue

        word = {
            "text": text,
            "confidence": round(confidence, 4),
            "left": int(data["left"][index]),
            "top": int(data["top"][index]),
            "width": int(data["width"][index]),
            "height": int(data["height"][index]),
            "block_num": int(data["block_num"][index]),
            "par_num": int(data["par_num"][index]),
            "line_num": int(data["line_num"][index]),
            "word_num": int(data["word_num"][index]),
        }
        words.append(word)

    return width, height, words


def group_words_into_lines(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for word in words:
        key = (word["block_num"], word["par_num"], word["line_num"])
        grouped[key].append(word)

    lines: list[dict[str, Any]] = []
    for key, line_words in grouped.items():
        line_words.sort(key=lambda item: (item["word_num"], item["left"]))
        left = min(item["left"] for item in line_words)
        top = min(item["top"] for item in line_words)
        right = max(item["left"] + item["width"] for item in line_words)
        bottom = max(item["top"] + item["height"] for item in line_words)
        confidence = sum(item["confidence"] for item in line_words) / len(line_words)
        lines.append(
            {
                "key": key,
                "text": " ".join(item["text"] for item in line_words),
                "confidence": round(confidence, 4),
                "left": left,
                "top": top,
                "width": right - left,
                "height": bottom - top,
                "word_count": len(line_words),
            }
        )

    lines.sort(key=lambda item: (item["top"], item["left"]))
    return lines


def prediction_results(
    lines: list[dict[str, Any]], width: int, height: int, page_index: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for line_index, line in enumerate(lines, start=1):
        region_id = f"ocr_p{page_index}_{line_index:04d}"
        value = {
            "x": percent(line["left"], width),
            "y": percent(line["top"], height),
            "width": percent(line["width"], width),
            "height": percent(line["height"], height),
            "rotation": 0,
        }
        common = {
            "id": region_id,
            "to_name": "image",
            "original_width": width,
            "original_height": height,
            "image_rotation": 0,
        }
        results.append(
            {
                **common,
                "from_name": "region_labels",
                "type": "rectanglelabels",
                "value": {**value, "rectanglelabels": ["OCR_TEXT"]},
                "score": round(line["confidence"] / 100.0, 6),
            }
        )
        results.append(
            {
                **common,
                "from_name": "transcription",
                "type": "textarea",
                "value": {**value, "text": [line["text"]]},
                "score": round(line["confidence"] / 100.0, 6),
            }
        )
    return results


def main() -> int:
    args = parse_args()
    command = configure_tesseract(args.tesseract_cmd)
    validate_languages(args.languages)

    tasks: list[dict[str, Any]] = []
    raw_documents: list[dict[str, Any]] = []
    storage_directory = args.storage_directory.resolve()
    document_root = args.document_root.resolve()
    try:
        storage_directory.relative_to(document_root)
    except ValueError as exc:
        raise ValueError(
            f"Storage directory {storage_directory} must be inside "
            f"document root {document_root}."
        ) from exc

    for page_index, image_path in enumerate(args.images, start=1):
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {image_path}")

        width, height, words = extract_words(
            image_path,
            languages=args.languages,
            psm=args.psm,
            min_confidence=args.min_confidence,
        )
        lines = group_words_into_lines(words)
        results = prediction_results(lines, width, height, page_index)
        average_score = (
            sum(line["confidence"] for line in lines) / len(lines) / 100.0
            if lines
            else 0.0
        )

        staged_image = stage_image(image_path, storage_directory)
        tasks.append(
            {
                "data": {
                    "image": local_file_url(staged_image, document_root),
                    "source_filename": image_path.name,
                    "page_number": page_index,
                },
                "predictions": [
                    {
                        "model_version": (
                            f"tesseract-{pytesseract.get_tesseract_version()}-"
                            f"{args.languages}-psm{args.psm}"
                        ),
                        "score": round(average_score, 6),
                        "result": results,
                    }
                ],
            }
        )
        raw_documents.append(
            {
                "image": image_path.name,
                "width": width,
                "height": height,
                "languages": args.languages,
                "psm": args.psm,
                "min_confidence": args.min_confidence,
                "words": words,
                "lines": lines,
            }
        )
        print(
            f"{image_path.name}: {len(words)} accepted words, "
            f"{len(lines)} Label Studio line regions"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.raw_output.write_text(
        json.dumps(raw_documents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Tesseract executable: {command}")
    print(f"Label Studio image storage: {storage_directory}")
    print(f"Label Studio tasks: {args.output.resolve()}")
    print(f"Raw OCR output: {args.raw_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
