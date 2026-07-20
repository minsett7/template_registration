#!/usr/bin/env python3
"""Render PDF pages to PNG and preserve native PDF word coordinates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render PDF pages for template registration.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=float, default=144.0)
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    document = fitz.open(args.pdf)
    prefix = args.prefix or args.pdf.stem
    scale = args.dpi / 72.0
    native_pages = []

    for page_index, page in enumerate(document, start=1):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        output_path = args.output_dir / f"{prefix}_page_{page_index}.png"
        pixmap.save(output_path)
        words = []
        for item in page.get_text("words", sort=True):
            x1, y1, x2, y2, text, block, line, word = item[:8]
            words.append(
                {
                    "text": text,
                    "bbox_points": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                    "bbox_normalized": [
                        round(x1 / page.rect.width, 6),
                        round(y1 / page.rect.height, 6),
                        round(x2 / page.rect.width, 6),
                        round(y2 / page.rect.height, 6),
                    ],
                    "block": int(block),
                    "line": int(line),
                    "word": int(word),
                }
            )
        native_pages.append(
            {
                "page_number": page_index,
                "width_points": page.rect.width,
                "height_points": page.rect.height,
                "rendered_width": pixmap.width,
                "rendered_height": pixmap.height,
                "rendered_image": output_path.name,
                "words": words,
            }
        )
        print(f"Page {page_index}: {pixmap.width}x{pixmap.height}, {len(words)} native words -> {output_path}")

    text_path = args.output_dir / f"{prefix}_native_text.json"
    text_path.write_text(
        json.dumps(
            {
                "source_pdf": str(args.pdf.resolve()),
                "dpi": args.dpi,
                "page_count": document.page_count,
                "pages": native_pages,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Native text: {text_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
