"""Generate synthetic bilingual Burmese insurance-form pages and annotations.

The generator creates full blank pages, not cropped widgets.  Every widget drawn
on a page is recorded as a COCO instance-segmentation annotation plus semantic
label and relationship ground truth for the template-registration pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


CATEGORIES = [
    "TEXT_INPUT_BOX",
    "MULTILINE_BOX",
    "INPUT_LINE",
    "CHECKBOX",
    "RADIO_BUTTON",
    "SIGNATURE_AREA",
    "TABLE",
    "TABLE_CELL",
    "PHOTO_AREA",
    "STAMP_AREA",
    "CHARACTER_BOX_GROUP",
]
CATEGORY_IDS = {name: index + 1 for index, name in enumerate(CATEGORIES)}


@dataclass(frozen=True)
class Style:
    border: tuple[int, int, int]
    muted: tuple[int, int, int]
    accent: tuple[int, int, int]
    rounded: bool
    line_width: int


class SyntheticForm:
    def __init__(self, width: int, height: int, font_path: Path, rng: random.Random):
        self.width = width
        self.height = height
        self.rng = rng
        self.image = Image.new("RGB", (width, height), (255, 255, 253))
        self.draw = ImageDraw.Draw(self.image)
        self.style = self._make_style()
        self.font = ImageFont.truetype(str(font_path), size=31)
        self.small_font = ImageFont.truetype(str(font_path), size=24)
        self.heading_font = ImageFont.truetype(str(font_path), size=38)
        self.title_font = ImageFont.truetype(str(font_path), size=53)
        self.annotations: list[dict[str, Any]] = []
        self.labels: list[dict[str, Any]] = []
        self.relationships: list[dict[str, Any]] = []
        self.read_order = 0

    def _make_style(self) -> Style:
        dark = self.rng.randint(25, 70)
        accent = (20, self.rng.randint(70, 125), self.rng.randint(110, 175))
        return Style(
            border=(dark, dark, dark),
            muted=(90, 90, 90),
            accent=accent,
            rounded=self.rng.choice([False, False, True]),
            line_width=self.rng.choice([2, 2, 3]),
        )

    def _norm(self, box: list[int]) -> list[float]:
        x1, y1, x2, y2 = box
        return [round(x1 / self.width, 6), round(y1 / self.height, 6), round(x2 / self.width, 6), round(y2 / self.height, 6)]

    def _text_box(self, xy: tuple[int, int], text: str, font: ImageFont.FreeTypeFont) -> list[int]:
        x1, y1, x2, y2 = self.draw.textbbox(xy, text, font=font)
        return [x1, y1, x2, y2]

    def text(self, x: int, y: int, value: str, font: ImageFont.FreeTypeFont | None = None, fill: tuple[int, int, int] | None = None) -> list[int]:
        use_font = font or self.font
        self.draw.text((x, y), value, font=use_font, fill=fill or self.style.border)
        return self._text_box((x, y), value, use_font)

    def section(self, title: str, y: int) -> int:
        self.draw.rounded_rectangle((115, y, self.width - 115, y + 62), radius=8, fill=self.style.accent)
        self.text(140, y + 10, title, self.heading_font, (255, 255, 255))
        return y + 88

    def _region(self, region_id: str, category: str, box: list[int]) -> None:
        x1, y1, x2, y2 = box
        self.annotations.append(
            {
                "region_id": region_id,
                "category_id": CATEGORY_IDS[category],
                "category": category,
                "bbox_xyxy": box,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]],
                "area": (x2 - x1) * (y2 - y1),
                "read_order": self.read_order,
            }
        )
        self.read_order += 1

    def _label(self, label_id: str, en: str, my: str, semantic_class: str, box: list[int]) -> None:
        self.labels.append(
            {
                "label_id": label_id,
                "primary_text": en,
                "primary_language": "en",
                "translations": {"en": en, "my": my},
                "semantic_class": semantic_class,
                "bbox_px": box,
                "bbox_normalized": self._norm(box),
            }
        )

    def _link(self, label_id: str, region_id: str, relationship: str) -> None:
        self.relationships.append({"source": label_id, "target": region_id, "type": relationship})

    def field(self, key: str, en: str, my: str, y: int, category: str, required: bool = False) -> int:
        label_id = f"label_{key}"
        region_id = f"region_{key}"
        left = 155
        label_box_1 = self.text(left, y, en)
        label_box_2 = self.text(left, y + 35, my, self.small_font, self.style.muted)
        label_box = [min(label_box_1[0], label_box_2[0]), label_box_1[1], max(label_box_1[2], label_box_2[2]), label_box_2[3]]

        if category == "INPUT_LINE":
            box = [940, y + 28, self.width - 180, y + 55]
            self.draw.line((box[0], box[3] - 2, box[2], box[3] - 2), fill=self.style.border, width=self.style.line_width)
            height = 94
        elif category == "TEXT_INPUT_BOX":
            box = [940, y, self.width - 180, y + 77]
            self._rectangle(box)
            height = 106
        elif category == "MULTILINE_BOX":
            box = [155, y + 76, self.width - 180, y + 240]
            self._rectangle(box)
            height = 268
        elif category == "SIGNATURE_AREA":
            box = [940, y + 8, self.width - 180, y + 95]
            self.draw.line((box[0], box[3] - 5, box[2], box[3] - 5), fill=self.style.border, width=self.style.line_width)
            height = 125
        else:
            raise ValueError(f"Unsupported field category: {category}")

        self._label(label_id, en, my, "SIGNATURE_LABEL" if category == "SIGNATURE_AREA" else "FIELD_LABEL", label_box)
        self._region(region_id, category, box)
        self._link(label_id, region_id, "SIGNATURE_BELOW" if category == "SIGNATURE_AREA" else ("BELOW" if category == "MULTILINE_BOX" else "RIGHT_OF"))
        return y + height

    def field_above(self, key: str, en: str, my: str, x: int, y: int, width: int, category: str) -> int:
        """Draw a field whose bilingual label is above its value region."""
        label_id = f"label_{key}"
        region_id = f"region_{key}"
        en_box = self.text(x, y, en)
        my_box = self.text(x, y + 33, my, self.small_font, self.style.muted)
        label_box = [en_box[0], en_box[1], max(en_box[2], my_box[2]), my_box[3]]
        value_y = y + 72
        if category == "INPUT_LINE":
            box = [x, value_y, x + width, value_y + 30]
            self.draw.line((box[0], box[3] - 2, box[2], box[3] - 2), fill=self.style.border, width=self.style.line_width)
            used_height = 120
        elif category == "TEXT_INPUT_BOX":
            box = [x, value_y, x + width, value_y + 70]
            self._rectangle(box)
            used_height = 164
        elif category == "MULTILINE_BOX":
            box = [x, value_y, x + width, value_y + 165]
            self._rectangle(box)
            used_height = 260
        elif category == "SIGNATURE_AREA":
            box = [x, value_y, x + width, value_y + 82]
            self.draw.line((box[0], box[3] - 5, box[2], box[3] - 5), fill=self.style.border, width=self.style.line_width)
            used_height = 178
        else:
            raise ValueError(f"Unsupported field category: {category}")
        self._label(label_id, en, my, "SIGNATURE_LABEL" if category == "SIGNATURE_AREA" else "FIELD_LABEL", label_box)
        self._region(region_id, category, box)
        self._link(label_id, region_id, "SIGNATURE_BELOW" if category == "SIGNATURE_AREA" else "BELOW")
        return y + used_height

    def checkbox(self, key: str, en: str, my: str, x: int, y: int) -> None:
        region_id = f"region_{key}"
        label_id = f"label_{key}"
        box = [x, y, x + 38, y + 38]
        self._rectangle(box)
        en_box = self.text(x + 56, y - 4, en, self.font)
        my_box = self.text(x + 56, y + 29, my, self.small_font, self.style.muted)
        label_box = [en_box[0], en_box[1], max(en_box[2], my_box[2]), my_box[3]]
        self._region(region_id, "CHECKBOX", box)
        self._label(label_id, en, my, "CHECKBOX_LABEL", label_box)
        self._link(label_id, region_id, "CHECKBOX_BEFORE")

    def radio_group(self, key: str, en: str, my: str, y: int) -> int:
        label_id = f"label_{key}"
        question_box_1 = self.text(155, y, en)
        question_box_2 = self.text(155, y + 35, my, self.small_font, self.style.muted)
        question_box = [question_box_1[0], question_box_1[1], max(question_box_1[2], question_box_2[2]), question_box_2[3]]
        self._label(label_id, en, my, "RADIO_LABEL", question_box)
        group_id = f"group_{key}"
        for index, (en_option, my_option) in enumerate((("Yes", "ဟုတ်"), ("No", "မဟုတ်"))):
            x = 940 + index * 285
            circle = [x, y + 14, x + 36, y + 50]
            self.draw.ellipse(circle, outline=self.style.border, width=self.style.line_width)
            region_id = f"region_{key}_{en_option.lower()}"
            option_label_id = f"label_{key}_{en_option.lower()}"
            en_box = self.text(x + 52, y + 6, en_option)
            my_box = self.text(x + 52, y + 38, my_option, self.small_font, self.style.muted)
            self._region(region_id, "RADIO_BUTTON", circle)
            self._label(option_label_id, en_option, my_option, "RADIO_LABEL", [en_box[0], en_box[1], max(en_box[2], my_box[2]), my_box[3]])
            self._link(option_label_id, region_id, "RADIO_BEFORE")
            self._link(label_id, region_id, "GROUP_BELOW")
        return y + 100

    def table(self, y: int) -> int:
        label_box = self.text(155, y, "Damage Details", self.heading_font, self.style.accent)
        self._label("label_damage_details", "Damage Details", "ပျက်စီးမှုအသေးစိတ်", "SECTION_HEADER", label_box)
        table = [155, y + 65, self.width - 180, y + 310]
        self._rectangle(table)
        self._region("region_damage_table", "TABLE", table)
        columns = [155, 650, 1210, self.width - 180]
        rows = [y + 65, y + 120, y + 185, y + 247, y + 310]
        for x in columns[1:-1]:
            self.draw.line((x, rows[0], x, rows[-1]), fill=self.style.border, width=2)
        for row_y in rows[1:-1]:
            self.draw.line((table[0], row_y, table[2], row_y), fill=self.style.border, width=2)
        for row in range(len(rows) - 1):
            for column in range(len(columns) - 1):
                box = [columns[column], rows[row], columns[column + 1], rows[row + 1]]
                self._region(f"region_damage_cell_{row}_{column}", "TABLE_CELL", box)
        for x, text in zip((185, 680, 1240), ("Part", "Damage Description", "Estimated Cost")):
            header_box = self.text(x, y + 76, text, self.small_font)
            self._label(f"label_table_{x}", text, text, "TABLE_HEADER", header_box)
        self._link("label_damage_details", "region_damage_table", "TABLE_BELOW")
        return y + 350

    def _rectangle(self, box: list[int]) -> None:
        if self.style.rounded:
            self.draw.rounded_rectangle(box, radius=10, outline=self.style.border, width=self.style.line_width)
        else:
            self.draw.rectangle(box, outline=self.style.border, width=self.style.line_width)

    def _header(self, title_x: int = 420) -> None:
        title = "VEHICLE DAMAGE CLAIM FORM"
        title_box = self.text(title_x, 70, title, self.title_font, self.style.accent)
        self._label("label_form_title", title, "ယာဉ်ပျက်စီးမှု လျော်ကြေးတောင်းဆိုလွှာ", "FORM_TITLE", title_box)
        self.text(170, 155, "Please complete all applicable fields. / သက်ဆိုင်ရာအကွက်များကို ဖြည့်စွက်ပါ။", self.small_font, self.style.muted)

    def _build_classic(self, variant: int) -> None:
        self._header()
        y = self.section("POLICYHOLDER DETAILS", 225)
        y = self.field("policy_number", "Policy Number", "အာမခံအမှတ်", y, "INPUT_LINE")
        y = self.field("claimant_name", "Claimant Name", "တောင်းဆိုသူအမည်", y, "TEXT_INPUT_BOX")
        y = self.field("phone_number", "Phone Number", "ဖုန်းနံပါတ်", y, "TEXT_INPUT_BOX")
        y = self.field("address", "Address", "လိပ်စာ", y, "MULTILINE_BOX")
        y = self.section("ACCIDENT DETAILS", y + 20)
        y = self.field("accident_date", "Accident Date", "မတော်တဆဖြစ်သည့်ရက်", y, "INPUT_LINE")
        y = self.field("accident_time", "Accident Time", "မတော်တဆဖြစ်သည့်အချိန်", y, "INPUT_LINE")
        y = self.radio_group("vehicle_drivable", "Vehicle Drivable?", "ယာဉ်မောင်းနှင်နိုင်ပါသလား", y)

        if variant % 3 == 0:
            y = self.table(y + 15)
        else:
            y = self.section("DOCUMENTS ATTACHED", y + 15)
            for index, item in enumerate((("Policy Copy", "အာမခံမိတ္တူ"), ("Photos", "ဓာတ်ပုံများ"), ("Police Report", "ရဲမှတ်တမ်း"), ("Repair Estimate", "ပြုပြင်ခန့်မှန်းချက်"))):
                column, row = index % 2, index // 2
                self.checkbox(f"document_{index}", item[0], item[1], 180 + column * 980, y + row * 92)
            y += 215

        y = self.section("DECLARATION", y + 10)
        instruction_box = self.text(155, y, "I declare that the information provided is true and complete.", self.small_font, self.style.muted)
        self._label("label_declaration", "I declare that the information provided is true and complete.", "ဖော်ပြထားသောအချက်အလက်များ မှန်ကန်ကြောင်း ဝန်ခံပါသည်။", "INSTRUCTION", instruction_box)
        y += 58
        self.field("insured_signature", "Insured Signature", "အာမခံထားသူလက်မှတ်", y, "SIGNATURE_AREA")
        self.text(155, self.height - 95, "Page 1 of 1", self.small_font, self.style.muted)

    def _build_two_column(self) -> None:
        """A card-like layout: labels above boxes in two independent columns."""
        self._header(260)
        y = self.section("CLAIM AND POLICY DETAILS", 225)
        left, right, column_width = 155, 1315, 1010
        self.field_above("policy_number", "Policy Number", "အာမခံအမှတ်", left, y, column_width, "TEXT_INPUT_BOX")
        self.field_above("claim_number", "Claim Number", "တောင်းဆိုမှုအမှတ်", right, y, column_width, "TEXT_INPUT_BOX")
        y += 190
        self.field_above("claimant_name", "Claimant Name", "တောင်းဆိုသူအမည်", left, y, column_width, "TEXT_INPUT_BOX")
        self.field_above("phone_number", "Phone Number", "ဖုန်းနံပါတ်", right, y, column_width, "TEXT_INPUT_BOX")
        y += 195
        y = self.section("VEHICLE AND ACCIDENT DETAILS", y)
        self.field_above("vehicle_registration", "Vehicle Registration No", "ယာဉ်မှတ်ပုံတင်အမှတ်", left, y, column_width, "INPUT_LINE")
        self.field_above("accident_date", "Accident Date", "မတော်တဆဖြစ်သည့်ရက်", right, y, column_width, "INPUT_LINE")
        y += 150
        self.field_above("accident_location", "Accident Location", "မတော်တဆဖြစ်သည့်နေရာ", left, y, column_width, "TEXT_INPUT_BOX")
        self.field_above("accident_time", "Accident Time", "မတော်တဆဖြစ်သည့်အချိန်", right, y, column_width, "TEXT_INPUT_BOX")
        y += 205
        y = self.section("DESCRIPTION AND DECLARATION", y)
        y = self.field_above("accident_description", "Description of Accident", "မတော်တဆဖြစ်ပွားပုံ", left, y, self.width - 335, "MULTILINE_BOX")
        y += 8
        self.field_above("insured_signature", "Insured Signature", "အာမခံထားသူလက်မှတ်", left, y, 1010, "SIGNATURE_AREA")
        self.field_above("driver_signature", "Driver Signature", "မောင်းသူလက်မှတ်", right, y, 1010, "SIGNATURE_AREA")
        self.text(155, self.height - 95, "Page 1 of 1", self.small_font, self.style.muted)

    def _build_checklist_first(self) -> None:
        """A dense checklist-first form where selection controls appear near the top."""
        self._header(300)
        y = self.section("REPORTING DETAILS", 225)
        y = self.field("report_date", "Report Date", "တင်ပြသည့်ရက်", y, "INPUT_LINE")
        y = self.field("branch", "Branch", "ရုံးခွဲ", y, "INPUT_LINE")
        y = self.section("DOCUMENTS ATTACHED", y + 18)
        for index, item in enumerate((("Policy Copy", "အာမခံမိတ္တူ"), ("Registration Card", "မှတ်ပုံတင်ကဒ်"), ("Driving License", "ယာဉ်မောင်းလိုင်စင်"), ("Photos", "ဓာတ်ပုံများ"), ("Police Report", "ရဲမှတ်တမ်း"), ("Repair Estimate", "ပြုပြင်ခန့်မှန်းချက်"))):
            column, row = index % 2, index // 2
            self.checkbox(f"document_{index}", item[0], item[1], 180 + column * 980, y + row * 90)
        y += 300
        y = self.section("POLICYHOLDER DETAILS", y)
        y = self.field("claimant_name", "Claimant Name", "တောင်းဆိုသူအမည်", y, "TEXT_INPUT_BOX")
        y = self.field("address", "Address", "လိပ်စာ", y, "MULTILINE_BOX")
        y = self.section("VEHICLE STATUS", y + 15)
        y = self.radio_group("vehicle_drivable", "Vehicle Drivable?", "ယာဉ်မောင်းနှင်နိုင်ပါသလား", y)
        y = self.radio_group("towing_required", "Towing Required?", "ဆွဲယူပို့ဆောင်ရန်လိုအပ်ပါသလား", y)
        y = self.section("DECLARATION", y + 15)
        self.field("insured_signature", "Insured Signature", "အာမခံထားသူလက်မှတ်", y, "SIGNATURE_AREA")
        self.text(155, self.height - 95, "Page 1 of 1", self.small_font, self.style.muted)

    def _build_table_heavy(self) -> None:
        """An alternate layout with the damage table as the central feature."""
        self._header(350)
        y = self.section("CLAIM REFERENCE", 225)
        y = self.field("claim_number", "Claim Number", "တောင်းဆိုမှုအမှတ်", y, "TEXT_INPUT_BOX")
        y = self.field("policy_number", "Policy Number", "အာမခံအမှတ်", y, "TEXT_INPUT_BOX")
        y = self.section("DAMAGE ASSESSMENT", y + 15)
        y = self.table(y)
        y = self.section("ACCIDENT SUMMARY", y + 10)
        y = self.field("accident_description", "Description of Accident", "မတော်တဆဖြစ်ပွားပုံ", y, "MULTILINE_BOX")
        y = self.field("accident_date", "Accident Date", "မတော်တဆဖြစ်သည့်ရက်", y, "INPUT_LINE")
        y = self.section("AUTHORIZATION", y + 10)
        self.field("insured_signature", "Insured Signature", "အာမခံထားသူလက်မှတ်", y, "SIGNATURE_AREA")
        self.text(155, self.height - 95, "Page 1 of 1", self.small_font, self.style.muted)

    def build(self, variant: int) -> None:
        layout_family = variant % 4
        if layout_family == 0:
            self._build_classic(variant)
        elif layout_family == 1:
            self._build_two_column()
        elif layout_family == 2:
            self._build_checklist_first()
        else:
            self._build_table_heavy()

    def finalize(self) -> Image.Image:
        # Non-geometric scan degradation: annotations remain valid.
        if self.rng.random() < 0.55:
            self.image = ImageEnhance.Contrast(self.image).enhance(self.rng.uniform(0.82, 1.08))
        if self.rng.random() < 0.35:
            self.image = self.image.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.15, 0.5)))
        return self.image


def locate_font(user_value: str | None) -> Path:
    choices = [Path(user_value)] if user_value else []
    choices.extend([Path("C:/Windows/Fonts/mmrtext.ttf"), Path("C:/Windows/Fonts/Myanmar3-2018.ttf")])
    for candidate in choices:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("A Myanmar-capable TrueType font was not found. Supply --font-path.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--count", type=int, default=20, help="Number of unique whole-page synthetic forms.")
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--width", type=int, default=2480)
    parser.add_argument("--height", type=int, default=3508)
    parser.add_argument("--font-path", default=None)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("--count must be at least 1")

    output = args.output.resolve()
    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    font_path = locate_font(args.font_path)
    rng = random.Random(args.seed)
    coco: dict[str, Any] = {
        "info": {"description": "Synthetic bilingual Burmese insurance forms", "version": "1.0"},
        "images": [],
        "annotations": [],
        "categories": [{"id": CATEGORY_IDS[name], "name": name, "supercategory": "form_region"} for name in CATEGORIES],
    }
    semantics: list[dict[str, Any]] = []
    annotation_id = 1

    for index in range(args.count):
        form = SyntheticForm(args.width, args.height, font_path, rng)
        form.build(index)
        filename = f"synthetic_{index + 1:05d}.png"
        form.finalize().save(images_dir / filename)
        image_id = index + 1
        coco["images"].append({"id": image_id, "file_name": filename, "width": args.width, "height": args.height, "group_id": f"layout_{image_id}"})
        for region in form.annotations:
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": region["category_id"],
                    "bbox": region["bbox"],
                    "segmentation": region["segmentation"],
                    "area": region["area"],
                    "iscrowd": 0,
                    "region_id": region["region_id"],
                    "read_order": region["read_order"],
                }
            )
            annotation_id += 1
        semantics.append({"image_id": image_id, "file_name": filename, "labels": form.labels, "relationships": form.relationships})

    annotations_dir = output / "annotations"
    annotations_dir.mkdir(exist_ok=True)
    (annotations_dir / "instances_all.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    (annotations_dir / "semantic_ground_truth.json").write_text(json.dumps(semantics, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"seed": args.seed, "font": str(font_path), "pages": args.count, "classes": CATEGORIES}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {args.count} full-page forms in {output}")


if __name__ == "__main__":
    main()
