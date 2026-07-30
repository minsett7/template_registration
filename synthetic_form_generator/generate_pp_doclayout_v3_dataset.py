"""Generate PP-DocLayoutV3-ready synthetic whole-page insurance forms.

This production generator reuses the drawing primitives in ``generate_dataset``
but exports the frozen 13-class dataset schema used by this repository. Visual
widgets and semantic text regions are combined into one COCO instance-
segmentation file with a consecutive per-page ``read_order``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image

from generate_dataset import SyntheticForm, locate_font


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASS_MAP = REPO_ROOT / "configs" / "pp_doclayout_v3" / "class_map.v1.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "pp_doclayout_v3" / "03_synthetic" / "procedural_v1"
BASE_WIDTH = 2480
BASE_HEIGHT = 3508


MYANMAR_TRANSLATIONS = {
    "Vehicle Damage Claim Form": "ယာဉ်ပျက်စီးမှု လျော်ကြေးတောင်းဆိုလွှာ",
    "Equipment Damage Claim Form": "စက်ပစ္စည်းပျက်စီးမှု လျော်ကြေးတောင်းဆိုလွှာ",
    "Property Damage Claim Form": "ပစ္စည်းပျက်စီးမှု လျော်ကြေးတောင်းဆိုလွှာ",
    "Accident Claim Form": "မတော်တဆမှု လျော်ကြေးတောင်းဆိုလွှာ",
    "Please complete all applicable fields.": "သက်ဆိုင်ရာအကွက်များအားလုံးကို ဖြည့်စွက်ပါ။",
    "Policyholder Details": "အာမခံထားသူ အချက်အလက်များ",
    "Accident Details": "မတော်တဆမှု အချက်အလက်များ",
    "Documents Attached": "ပူးတွဲစာရွက်စာတမ်းများ",
    "Declaration": "ဝန်ခံချက်",
    "Claim and Policy Details": "လျော်ကြေးနှင့် အာမခံအချက်အလက်များ",
    "Vehicle and Accident Details": "ယာဉ်နှင့် မတော်တဆမှု အချက်အလက်များ",
    "Description and Declaration": "ဖော်ပြချက်နှင့် ဝန်ခံချက်",
    "Reporting Details": "တင်ပြမှု အချက်အလက်များ",
    "Vehicle Status": "ယာဉ်အခြေအနေ",
    "Claim Reference": "လျော်ကြေးတောင်းဆိုမှု ကိုးကားချက်",
    "Damage Assessment": "ပျက်စီးမှု စစ်ဆေးချက်",
    "Accident Summary": "မတော်တဆမှု အကျဉ်းချုပ်",
    "Authorization": "ခွင့်ပြုချက်",
    "Damage Details": "ပျက်စီးမှု အသေးစိတ်",
    "Policy Number": "အာမခံအမှတ်",
    "Claim Number": "လျော်ကြေးတောင်းဆိုမှုအမှတ်",
    "Claimant Name": "တောင်းဆိုသူအမည်",
    "Phone Number": "ဖုန်းနံပါတ်",
    "Address": "လိပ်စာ",
    "Accident Date": "မတော်တဆဖြစ်သည့်ရက်",
    "Accident Time": "မတော်တဆဖြစ်သည့်အချိန်",
    "Accident Location": "မတော်တဆဖြစ်သည့်နေရာ",
    "Vehicle Registration No": "ယာဉ်မှတ်ပုံတင်အမှတ်",
    "Description of Accident": "မတော်တဆမှု ဖြစ်ပွားပုံ",
    "Insured Signature": "အာမခံထားသူ လက်မှတ်",
    "Driver Signature": "ယာဉ်မောင်း လက်မှတ်",
    "Report Date": "တင်ပြသည့်ရက်",
    "Branch": "ရုံးခွဲ",
    "Vehicle Drivable?": "ယာဉ်မောင်းနှင်နိုင်ပါသလား",
    "Towing Required?": "ဆွဲယူပို့ဆောင်ရန် လိုအပ်ပါသလား",
    "Yes": "ဟုတ်ကဲ့",
    "No": "မဟုတ်ပါ",
    "Policy Copy": "အာမခံစာချုပ် မိတ္တူ",
    "Photos": "ဓာတ်ပုံများ",
    "Police Report": "ရဲမှတ်တမ်း",
    "Repair Estimate": "ပြုပြင်ခန့်မှန်းချက်",
    "Registration Card": "မှတ်ပုံတင်ကတ်",
    "Driving License": "ယာဉ်မောင်းလိုင်စင်",
    "Part": "အစိတ်အပိုင်း",
    "Damage Description": "ပျက်စီးမှု ဖော်ပြချက်",
    "Estimated Cost": "ခန့်မှန်းကုန်ကျစရိတ်",
    "Claim Type": "လျော်ကြေးတောင်းဆိုမှု အမျိုးအစား",
    "Collision": "တိုက်မိမှု",
    "Theft": "ခိုးယူမှု",
    "Flood": "ရေဘေး",
    "Office Stamp": "ရုံးတံဆိပ်",
    "Contact and Claim Details": "ဆက်သွယ်ရန်နှင့် လျော်ကြေးအချက်အလက်များ",
    "Incident and Damage Details": "ဖြစ်စဉ်နှင့် ပျက်စီးမှု အချက်အလက်များ",
    "I declare that the information provided is true and complete.": (
        "ဖော်ပြထားသော အချက်အလက်များ မှန်ကန်ပြည့်စုံကြောင်း ဝန်ခံပါသည်။"
    ),
}
MYANMAR_TRANSLATIONS_CASEFOLD = {
    key.casefold(): value for key, value in MYANMAR_TRANSLATIONS.items()
}


def translation(text: str) -> str:
    """Return valid Myanmar text for known form wording."""
    return MYANMAR_TRANSLATIONS_CASEFOLD.get(text.casefold(), "အချက်အလက်")


class PPDocLayoutSyntheticForm(SyntheticForm):
    """Legacy page renderer with corrected text and complete semantic regions."""

    def __init__(
        self,
        width: int,
        height: int,
        font_path: Path,
        rng: random.Random,
        title: str,
    ):
        super().__init__(width, height, font_path, rng)
        self.form_title = title

    def _label(
        self,
        label_id: str,
        en: str,
        my: str,
        semantic_class: str,
        box: list[int],
    ) -> None:
        # Ignore the mojibake Myanmar literals embedded in the legacy builders.
        super()._label(label_id, en, translation(en), semantic_class, box)

    def field(
        self,
        key: str,
        en: str,
        my: str,
        y: int,
        category: str,
        required: bool = False,
    ) -> int:
        return super().field(key, en, translation(en), y, category, required)

    def field_above(
        self,
        key: str,
        en: str,
        my: str,
        x: int,
        y: int,
        width: int,
        category: str,
    ) -> int:
        return super().field_above(key, en, translation(en), x, y, width, category)

    def checkbox(
        self,
        key: str,
        en: str,
        my: str,
        x: int,
        y: int,
    ) -> None:
        super().checkbox(key, en, translation(en), x, y)

    def radio_group(self, key: str, en: str, my: str, y: int) -> int:
        label_id = f"label_{key}"
        question_box_1 = self.text(155, y, en)
        question_box_2 = self.text(
            155, y + 35, translation(en), self.small_font, self.style.muted
        )
        question_box = [
            question_box_1[0],
            question_box_1[1],
            max(question_box_1[2], question_box_2[2]),
            question_box_2[3],
        ]
        self._label(label_id, en, translation(en), "RADIO_LABEL", question_box)
        for index, option in enumerate(("Yes", "No")):
            x = 940 + index * 285
            circle = [x, y + 14, x + 36, y + 50]
            self.draw.ellipse(
                circle, outline=self.style.border, width=self.style.line_width
            )
            region_id = f"region_{key}_{option.lower()}"
            option_label_id = f"label_{key}_{option.lower()}"
            en_box = self.text(x + 52, y + 6, option)
            my_box = self.text(
                x + 52,
                y + 38,
                translation(option),
                self.small_font,
                self.style.muted,
            )
            self._region(region_id, "RADIO_BUTTON", circle)
            self._label(
                option_label_id,
                option,
                translation(option),
                "RADIO_LABEL",
                [en_box[0], en_box[1], max(en_box[2], my_box[2]), my_box[3]],
            )
            self._link(option_label_id, region_id, "RADIO_BEFORE")
            self._link(label_id, region_id, "GROUP_BELOW")
        return y + 100

    def section(self, title: str, y: int) -> int:
        next_y = super().section(title, y)
        # The filled section band itself is not a target. Its visible text is.
        label_box = self._text_box((140, y + 10), title, self.heading_font)
        self._label(
            f"label_section_{len(self.labels):03d}",
            title.title(),
            translation(title),
            "SECTION_HEADER",
            label_box,
        )
        return next_y

    def _header(self, title_x: int = 420) -> None:
        title = self.form_title.upper()
        title_box = self.text(title_x, 70, title, self.title_font, self.style.accent)
        self._label(
            "label_form_title",
            self.form_title,
            translation(self.form_title),
            "FORM_TITLE",
            title_box,
        )
        instruction = "Please complete all applicable fields."
        visible = f"{instruction} / {translation(instruction)}"
        instruction_box = self.text(
            170, 155, visible, self.small_font, self.style.muted
        )
        self._label(
            "label_header_instruction",
            instruction,
            translation(instruction),
            "INSTRUCTION",
            instruction_box,
        )

    def add_stamp_area(self, page_index: int) -> None:
        """Add a visible blank office-use stamp target near the page footer."""
        x1 = 1940 + (page_index % 3) * 18
        y1 = 3130 - (page_index % 2) * 25
        box = [x1, y1, min(self.width - 145, x1 + 310), min(self.height - 125, y1 + 235)]
        self.draw.rounded_rectangle(
            box,
            radius=12,
            outline=self.style.muted,
            width=3,
        )
        label_box = self.text(
            box[0] + 24,
            box[1] + 18,
            "OFFICE STAMP",
            self.small_font,
            self.style.muted,
        )
        self._label(
            f"label_office_stamp_{page_index}",
            "Office Stamp",
            "ရုံးတံဆိပ်",
            "SIGNATURE_LABEL",
            label_box,
        )
        self._region(f"region_office_stamp_{page_index}", "STAMP_AREA", box)

    def _build_mixed(self) -> None:
        """Mixed layout combining columns, controls, a table, and signatures."""
        self._header(310)
        y = self.section("CONTACT AND CLAIM DETAILS", 225)
        left, right, column_width = 155, 1315, 1010
        self.field_above(
            "claimant_name",
            "Claimant Name",
            "",
            left,
            y,
            column_width,
            "TEXT_INPUT_BOX",
        )
        self.field_above(
            "claim_number",
            "Claim Number",
            "",
            right,
            y,
            column_width,
            "INPUT_LINE",
        )
        y += 175
        self.field_above(
            "phone_number",
            "Phone Number",
            "",
            left,
            y,
            column_width,
            "TEXT_INPUT_BOX",
        )
        self.field_above(
            "policy_number",
            "Policy Number",
            "",
            right,
            y,
            column_width,
            "INPUT_LINE",
        )
        y += 190
        y = self.section("INCIDENT AND DAMAGE DETAILS", y)
        y = self.radio_group("vehicle_drivable", "Vehicle Drivable?", "", y)
        claim_type_y = y + 4
        self.text(155, claim_type_y, "Claim Type", self.font)
        claim_type_my = self.text(
            155,
            claim_type_y + 35,
            translation("Claim Type"),
            self.small_font,
            self.style.muted,
        )
        claim_type_en = self._text_box((155, claim_type_y), "Claim Type", self.font)
        self._label(
            "label_claim_type",
            "Claim Type",
            translation("Claim Type"),
            "FIELD_LABEL",
            [
                claim_type_en[0],
                claim_type_en[1],
                max(claim_type_en[2], claim_type_my[2]),
                claim_type_my[3],
            ],
        )
        for option_index, option in enumerate(("Collision", "Theft", "Flood")):
            self.checkbox(
                f"claim_type_{option.lower()}",
                option,
                "",
                760 + option_index * 475,
                claim_type_y + 10,
            )
        y = self.table(claim_type_y + 115)
        y = self.section("AUTHORIZATION", y + 5)
        instruction = "I declare that the information provided is true and complete."
        instruction_box = self.text(
            155, y, instruction, self.small_font, self.style.muted
        )
        self._label(
            "label_mixed_declaration",
            instruction,
            translation(instruction),
            "INSTRUCTION",
            instruction_box,
        )
        y += 70
        self.field_above(
            "insured_signature",
            "Insured Signature",
            "",
            left,
            y,
            column_width,
            "SIGNATURE_AREA",
        )
        self.field_above(
            "driver_signature",
            "Driver Signature",
            "",
            right,
            y,
            column_width,
            "SIGNATURE_AREA",
        )
        self.text(155, self.height - 95, "Page 1 of 1", self.small_font, self.style.muted)

    def build(self, variant: int) -> None:
        layout_family = variant % 5
        if layout_family == 0:
            self._build_classic(variant)
        elif layout_family == 1:
            self._build_two_column()
        elif layout_family == 2:
            self._build_checklist_first()
        elif layout_family == 3:
            self._build_table_heavy()
        else:
            self._build_mixed()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--target-width", type=int, default=1190)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--class-map", type=Path, default=DEFAULT_CLASS_MAP)
    parser.add_argument(
        "--minimum-class-count",
        action="append",
        default=[],
        metavar="CLASS=COUNT",
        help="Fail unless the generated dataset meets this class minimum.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files owned by this generator inside --output.",
    )
    return parser.parse_args()


def parse_minimums(values: list[str], known_names: set[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid --minimum-class-count {value!r}; expected CLASS=COUNT."
            )
        name, raw_count = value.split("=", 1)
        if name not in known_names:
            raise ValueError(f"Unknown class in minimum: {name!r}.")
        count = int(raw_count)
        if count < 0:
            raise ValueError("Class minimums cannot be negative.")
        result[name] = count
    return result


def prepare_output(output: Path, overwrite: bool) -> tuple[Path, Path, Path]:
    images = output / "images"
    masks = output / "images_mask"
    annotations = output / "annotations"
    owned = [
        annotations / "instance_procedural.json",
        output / "manifest.json",
    ]
    existing = [path for path in owned if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Synthetic output already exists. Review it, then use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    if overwrite:
        for directory in (images, masks):
            if directory.is_dir():
                for path in directory.glob("synthetic_*.png"):
                    path.unlink()
        for path in owned:
            if path.is_file():
                path.unlink()
    for directory in (images, masks, annotations):
        directory.mkdir(parents=True, exist_ok=True)
    return images, masks, annotations


def class_configuration(
    class_map: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, str]]]:
    categories: list[dict[str, Any]] = []
    source_to_target: dict[str, tuple[int, str]] = {}
    for category in class_map["categories"]:
        category_id = int(category["id"])
        name = str(category["name"])
        categories.append(
            {"id": category_id, "name": name, "supercategory": "form_region"}
        )
        for source_label in category["source_labels"]:
            if source_label in source_to_target:
                raise ValueError(f"Source label mapped more than once: {source_label}")
            source_to_target[source_label] = (category_id, name)
    return categories, source_to_target


def clamp_box(box: list[int], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return [float(x1), float(y1), float(x2), float(y2)]


def scale_xyxy(
    box: list[int], scale_x: float, scale_y: float, target_width: int, target_height: int
) -> list[float]:
    base = clamp_box(box, BASE_WIDTH, BASE_HEIGHT)
    return [
        round(base[0] * scale_x, 3),
        round(base[1] * scale_y, 3),
        round(base[2] * scale_x, 3),
        round(base[3] * scale_y, 3),
    ]


def contains(outer: dict[str, Any], inner: dict[str, Any], margin: float) -> bool:
    ox1, oy1, ox2, oy2 = outer["xyxy"]
    ix1, iy1, ix2, iy2 = inner["xyxy"]
    center_x = (ix1 + ix2) / 2
    center_y = (iy1 + iy2) / 2
    return (
        ox1 - margin <= center_x <= ox2 + margin
        and oy1 - margin <= center_y <= oy2 + margin
    )


def reading_order(items: list[dict[str, Any]], target_height: int) -> list[dict[str, Any]]:
    if not items:
        return []
    heights = [item["xyxy"][3] - item["xyxy"][1] for item in items]
    tolerance = max(4.0, min(target_height * 0.02, median(heights) * 0.5))
    by_top = sorted(
        items,
        key=lambda item: (
            item["xyxy"][1],
            item["xyxy"][0],
            -item["area"],
            item["source_id"],
        ),
    )
    bands: list[list[dict[str, Any]]] = []
    for item in by_top:
        if not bands:
            bands.append([item])
            continue
        anchor = min(candidate["xyxy"][1] for candidate in bands[-1])
        if item["xyxy"][1] <= anchor + tolerance:
            bands[-1].append(item)
        else:
            bands.append([item])
    ordered: list[dict[str, Any]] = []
    for band in bands:
        band.sort(
            key=lambda item: (
                item["xyxy"][0],
                -sum(
                    1
                    for candidate in band
                    if candidate is not item
                    and contains(item, candidate, target_height * 0.0015)
                ),
                -item["area"],
                item["xyxy"][1],
                item["source_id"],
            )
        )
        ordered.extend(band)
    return ordered


def collect_regions(
    form: PPDocLayoutSyntheticForm,
    source_to_target: dict[str, tuple[int, str]],
    target_width: int,
    target_height: int,
) -> list[dict[str, Any]]:
    scale_x = target_width / BASE_WIDTH
    scale_y = target_height / BASE_HEIGHT
    items: list[dict[str, Any]] = []
    for region in form.annotations:
        source_label = str(region["category"])
        if source_label not in source_to_target:
            continue
        category_id, category_name = source_to_target[source_label]
        xyxy = scale_xyxy(
            region["bbox_xyxy"], scale_x, scale_y, target_width, target_height
        )
        items.append(
            {
                "source_id": f"visual:{region['region_id']}",
                "source_label": source_label,
                "category_id": category_id,
                "category_name": category_name,
                "xyxy": xyxy,
                "area": (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]),
            }
        )
    for label in form.labels:
        source_label = str(label["semantic_class"])
        if source_label not in source_to_target:
            continue
        category_id, category_name = source_to_target[source_label]
        xyxy = scale_xyxy(
            label["bbox_px"], scale_x, scale_y, target_width, target_height
        )
        items.append(
            {
                "source_id": f"semantic:{label['label_id']}",
                "source_label": source_label,
                "category_id": category_id,
                "category_name": category_name,
                "xyxy": xyxy,
                "area": (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]),
            }
        )
    return reading_order(items, target_height)


def annotation_payload(
    item: dict[str, Any],
    annotation_id: int,
    image_id: int,
    order: int,
) -> dict[str, Any]:
    x1, y1, x2, y2 = item["xyxy"]
    width = round(x2 - x1, 3)
    height = round(y2 - y1, 3)
    bbox = [round(x1, 3), round(y1, 3), width, height]
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": item["category_id"],
        "bbox": bbox,
        "segmentation": [
            [
                bbox[0],
                bbox[1],
                round(x2, 3),
                bbox[1],
                round(x2, 3),
                round(y2, 3),
                bbox[0],
                round(y2, 3),
            ]
        ],
        "area": round(width * height, 3),
        "iscrowd": 0,
        "read_order": order,
        "source_region_id": item["source_id"],
        "source_label": item["source_label"],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(
    coco: dict[str, Any],
    counts: Counter[str],
    minimums: dict[str, int],
) -> None:
    category_ids = {item["id"] for item in coco["categories"]}
    image_records = {item["id"]: item for item in coco["images"]}
    grouped: dict[int, list[int]] = {}
    for annotation in coco["annotations"]:
        if annotation["category_id"] not in category_ids:
            raise ValueError(f"Unknown category ID: {annotation['category_id']}")
        image = image_records[annotation["image_id"]]
        x, y, width, height = annotation["bbox"]
        if width <= 0 or height <= 0:
            raise ValueError(f"Non-positive bbox: {annotation['id']}")
        if x < 0 or y < 0 or x + width > image["width"] + 0.01:
            raise ValueError(f"Horizontal bbox overflow: {annotation['id']}")
        if y + height > image["height"] + 0.01:
            raise ValueError(f"Vertical bbox overflow: {annotation['id']}")
        grouped.setdefault(annotation["image_id"], []).append(
            annotation["read_order"]
        )
    for image_id, values in grouped.items():
        if sorted(values) != list(range(len(values))):
            raise ValueError(f"Non-consecutive read_order for image {image_id}.")
    failures = {
        name: {"required": required, "generated": counts.get(name, 0)}
        for name, required in minimums.items()
        if counts.get(name, 0) < required
    }
    if failures:
        raise ValueError(f"Class minimums were not met: {failures}")


def main() -> int:
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be at least 1.")
    if args.target_width < 256:
        raise ValueError("--target-width must be at least 256.")
    class_map = json.loads(args.class_map.read_text(encoding="utf-8"))
    categories, source_to_target = class_configuration(class_map)
    known_names = {item["name"] for item in categories}
    minimums = parse_minimums(args.minimum_class_count, known_names)
    output = args.output.resolve()
    images_dir, masks_dir, annotations_dir = prepare_output(
        output, args.overwrite
    )
    font_path = locate_font(args.font_path)
    target_height = round(BASE_HEIGHT * args.target_width / BASE_WIDTH)
    titles = [
        "Vehicle Damage Claim Form",
        "Equipment Damage Claim Form",
        "Property Damage Claim Form",
        "Accident Claim Form",
    ]
    family_names = [
        "classic",
        "two_column",
        "checklist_first",
        "table_heavy",
        "mixed",
    ]
    coco: dict[str, Any] = {
        "info": {
            "description": "Procedural whole-page insurance forms for PP-DocLayoutV3",
            "version": "1.0.0",
            "schema_version": class_map["schema_version"],
            "seed": args.seed,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": categories,
    }
    annotation_id = 1
    counts: Counter[str] = Counter({name: 0 for name in known_names})
    page_manifest: list[dict[str, Any]] = []

    for index in range(args.count):
        image_id = index + 1
        page_seed = args.seed + index * 1009
        page_rng = random.Random(page_seed)
        form = PPDocLayoutSyntheticForm(
            BASE_WIDTH,
            BASE_HEIGHT,
            font_path,
            page_rng,
            titles[index % len(titles)],
        )
        form.build(index)
        # One quarter of generated pages contain a stamp area: 125 in 500 pages.
        if index % 4 == 0:
            form.add_stamp_area(index)
        filename = f"synthetic_{image_id:05d}.png"
        image_path = images_dir / filename
        mask_path = masks_dir / filename
        rendered = form.finalize().resize(
            (args.target_width, target_height), Image.Resampling.LANCZOS
        )
        rendered.save(image_path)
        shutil.copyfile(image_path, mask_path)
        if sha256(image_path) != sha256(mask_path):
            raise ValueError(f"Image/mask copy mismatch: {filename}")
        family = family_names[index % len(family_names)]
        coco["images"].append(
            {
                "id": image_id,
                "file_name": filename,
                "width": args.target_width,
                "height": target_height,
                "group_id": f"procedural_design_{image_id:05d}",
                "source_type": "procedural_synthetic",
                "layout_family": family,
                "seed": page_seed,
            }
        )
        regions = collect_regions(
            form, source_to_target, args.target_width, target_height
        )
        page_counts: Counter[str] = Counter()
        for order, region in enumerate(regions):
            coco["annotations"].append(
                annotation_payload(region, annotation_id, image_id, order)
            )
            counts[region["category_name"]] += 1
            page_counts[region["category_name"]] += 1
            annotation_id += 1
        page_manifest.append(
            {
                "image_id": image_id,
                "file_name": filename,
                "layout_family": family,
                "seed": page_seed,
                "class_counts": dict(sorted(page_counts.items())),
            }
        )

    validate_dataset(coco, counts, minimums)
    annotation_path = annotations_dir / "instance_procedural.json"
    annotation_path.write_text(
        json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "generator": Path(__file__).name,
        "generator_version": "1.0.0",
        "dataset_role": "training_only",
        "seed": args.seed,
        "pages": args.count,
        "base_canvas": {"width": BASE_WIDTH, "height": BASE_HEIGHT},
        "output_canvas": {"width": args.target_width, "height": target_height},
        "font": str(font_path),
        "class_map": str(args.class_map.resolve()),
        "class_counts": dict(sorted(counts.items())),
        "minimum_class_counts": minimums,
        "images_mask_policy": "Byte-identical copy of each training image.",
        "pages_manifest": page_manifest,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Generated {args.count} pages and {len(coco['annotations'])} annotations "
        f"in {output}"
    )
    print("Class counts:")
    for category in categories:
        print(f"  {category['name']}: {counts[category['name']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
