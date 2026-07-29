# Template Registration Annotation Guidelines

## 1. Purpose

These guidelines define how to annotate forms consistently for template registration and future model training. They are tailored to:

- `Vehicle Damage Claim Form - Page(1).png`
- `Vehicle Damage Claim Form - Page(2).png`
- `claim_0001_page_1.png`
- `claim_0001_page_2.png`

Use the blank pages to identify the permanent layout, labels, and input regions. Use completed pages to identify written values and selected options. Do not infer unreadable content.

The annotation has three layers:

1. **Semantic text:** what each printed text token means.
2. **Visual regions:** where boxes, lines, radio buttons, checkboxes, tables, and signature areas are located.
3. **Relationships:** which printed label or option belongs to which input region.

The final template uses normalized bounding boxes in this order:

```text
[x_min, y_min, x_max, y_max]
```

All values must be between `0` and `1`, with the top-left of the page as `(0, 0)`. Annotation tools may initially export pixel coordinates; convert them during dataset preparation.

## 2. General Rules

1. Annotate only what is visible. Never guess missing labels, values, or boundaries.
2. Draw tight bounding boxes. Include the complete visible item but avoid surrounding whitespace and neighboring elements.
3. Keep printed form content separate from user-entered content.
4. Give every logical object a stable ID unique within the template, such as `label_p1_name` or `region_p2_vehicle_drivable_yes`.
5. Use the same annotation rule on blank and completed samples.
6. If an item is unclear, mark it for review instead of forcing a class.
7. Decorative icons, colored section numbers, borders, and logos are not fields.
8. Do not include punctuation such as a colon in an input-region box. It may remain part of the label token if OCR detects it with the label.

## 3. Semantic Text Classes

Use BIO token labels for LayoutLM token-classification data. The first token of an entity uses `B-`; subsequent tokens use `I-`. Everything intentionally not assigned a semantic class uses `O`.

| Class | Use for | Form example |
|---|---|---|
| `FORM_TITLE` | Main document title | “VEHICLE DAMAGE CLAIM FORM” |
| `SECTION_HEADER` | Heading grouping multiple fields | “POLICYHOLDER DETAILS”, “DAMAGE DETAILS” |
| `FIELD_LABEL` | Prompt for a text, number, date, or other value | “Name”, “Vehicle Registration No” |
| `CHECKBOX_LABEL` | Text describing one independent checkbox | “Policy Copy”, “Photos” |
| `RADIO_LABEL` | Radio-group question and its choices | “Vehicle Drivable?”, “Yes”, “No” |
| `TABLE_HEADER` | Column or row heading inside a table | Use only when a future form contains a table |
| `INSTRUCTION` | Text telling the user what to do or declaring something | Declaration paragraph |
| `SIGNATURE_LABEL` | Prompt for a signature | “Insured Signature”, “Driver Signature” |
| `FOOTER` | Repeated footer text | “Thank you for choosing Future Motor Insurance.” |
| `PAGE_NUMBER` | Printed page indicator | “Page 1 of 2”, “Page 2 of 2” |
| `OTHER` / `O` | Company name, decorative text, or text without a required semantic role | “Future Motor Insurance” |

### Token example

```text
Vehicle       B-FIELD_LABEL
Registration  I-FIELD_LABEL
No            I-FIELD_LABEL
```

Do not create business-specific token classes such as `VEHICLE_NUMBER_LABEL`. Business meaning belongs in the template key (`vehicle_registration_no`) and field type, not the LayoutLM semantic class.

## 4. Bilingual Text

English and Burmese text that describe the same prompt form one **logical label**, but their OCR tokens remain separate.

For token annotation:

- Mark the English tokens with the appropriate semantic role.
- Mark the corresponding Burmese tokens with the same semantic role.
- Do not create one bounding box spanning unrelated neighboring labels.

For template generation:

- Group the English and Burmese text under one `label_id`.
- In Label Studio, keep the two text boxes separate and link English to Burmese
  with `HAS_TRANSLATION`; select the English primary region first.
- Use the English wording as `primary_text` for this prototype because it consistently appears first.
- Set `primary_language` to `en`.
- Store both versions under `translations` when OCR text has been verified.
- Set the logical label bounding box to the tight union of the two language lines.

Example structure:

```json
{
  "label_id": "label_p1_vehicle_registration_no",
  "primary_text": "Vehicle Registration No",
  "primary_language": "en",
  "translations": {
    "en": "Vehicle Registration No",
    "my": "verified Myanmar label text"
  },
  "semantic_class": "FIELD_LABEL",
  "bbox": [0.52, 0.20, 0.72, 0.24]
}
```

Never copy corrupted OCR text into `translations.my`. If the Burmese text cannot be verified, omit that translation and record a review note.

## 5. Visual Region Classes

Visual regions represent places where a user or office worker supplies information. Do not include the printed label in the region box.

| Region class | Rule | Form example |
|---|---|---|
| `TEXT_INPUT_BOX` | One bordered area for a short value | Name, NRC/ID, Phone Number, Make/Brand |
| `MULTILINE_BOX` | Taller bordered area intended for multiple lines | Address, Description of Accident |
| `INPUT_LINE` | Unboxed horizontal writing line | Office-use fields and signature/date lines |
| `CHECKBOX` | One independent square control | Each Documents Attached option |
| `CHECKBOX_GROUP` | Union box around related independent checkboxes when represented as one group | Documents Attached section, if needed by UI |
| `RADIO_BUTTON` | One circular mutually exclusive control | Each Yes/No circle |
| `RADIO_GROUP` | Union box enclosing all choices for one question | Vehicle Drivable Yes/No |
| `TABLE` | Entire table boundary | Future forms only; this form has no table |
| `TABLE_CELL` | One table cell | Future forms only |
| `SIGNATURE_AREA` | Usable signing area above a signature line | Insured Signature and Driver Signature |
| `PHOTO_AREA` | Area explicitly reserved for a photograph | Not present in this form |
| `STAMP_AREA` | Area explicitly reserved for a stamp | Not present in this form |
| `CHARACTER_BOX_GROUP` | Series of separate character boxes for one value | Not present in this form |

When a completed value is small inside a large box, keep the permanent input-region box equal to the full blank area. A separate value annotation may tightly surround the handwriting or typed value.

## 6. Relationships

Create relationships only between logically connected objects.

| Relationship | Meaning | Example |
|---|---|---|
| `BELOW` | Input region is below its label | Name → name box |
| `ABOVE` | Input or signature region is above its label | Office-use line above "Received by"; signing line above "Claimant Signature" |
| `RIGHT_OF` | Input region is directly right of its label | Use only where the layout actually follows this pattern |
| `INSIDE` | Value or control is inside a labeled container | Use for a clearly enclosed labeled region |
| `GROUP_BELOW` | A group of choices appears below its question | Vehicle Drivable? → Yes/No group |
| `CHECKBOX_BEFORE` | Checkbox appears before its option label | Square → Policy Copy |
| `CHECKBOX_AFTER` | Checkbox appears after its option label | Use only if encountered |
| `RADIO_BEFORE` | Radio circle appears before its option label | Circle → Yes |
| `RADIO_AFTER` | Radio circle appears after its option label | Use only if encountered |
| `TABLE_BELOW` | Table belongs to a heading above it | Future forms only |
| `SIGNATURE_BELOW` | Signing area appears below its signature label | Insured Signature → signing line |
| `HAS_TRANSLATION` | Target text is the bilingual equivalent of the source text | Name → အမည် |
| `NO_RELATION` | Candidate objects are explicitly unrelated | Use for negative relationship-training pairs only |

For ordinary fields in this form, the English and Burmese text together form one label, and the bordered input area below it is related with `BELOW`.

For Yes/No questions:

1. Annotate the question as `RADIO_LABEL`.
2. Annotate each circle as `RADIO_BUTTON`.
3. Annotate “Yes” and “No” as option labels.
4. Link each circle to its option label with `RADIO_BEFORE`.
5. Group both options into one `RADIO_GROUP`.
6. Link the question to that group with `GROUP_BELOW`.

For Documents Attached, create a separate Boolean field for every checkbox, such as `policy_copy_attached` and `photos_attached`. Link each square to its option label with `CHECKBOX_BEFORE`. Do not treat these options as mutually exclusive.

## 7. Form-Specific Decisions

### Page 1

- “VEHICLE DAMAGE CLAIM FORM” is `FORM_TITLE`.
- “FOR OFFICE USE ONLY” is a `SECTION_HEADER`.
- Claim No, Form No, Date Received, and Branch are normal `FIELD_LABEL` items with `INPUT_LINE` regions. Mark them as office-entry fields in template metadata; do not exclude them.
- Policyholder Details, Vehicle Details, Driver Details, and Accident Details are `SECTION_HEADER` items.
- Address and Description of Accident use `MULTILINE_BOX`.
- Accident Date uses field type `date`; Accident Time uses `time`.
- The numbered circles 1–4 and nearby icons are decorative and receive no training label.

### Page 2

- Damage Details, Third-Party / Witness Details, Police Report, Documents Attached, and Declaration are `SECTION_HEADER` items.
- Vehicle Drivable, Towing Required, and Was report lodged are radio-group questions.
- Policy Copy, Registration Card, Driving License, Photos, Repair Estimate, Police Report, and Other are independent checkbox fields.
- The declaration paragraph is `INSTRUCTION`, not a field label or input value.
- Insured Signature and Driver Signature are `SIGNATURE_LABEL`; their usable line areas are `SIGNATURE_AREA` and use `SIGNATURE_BELOW`.
- The declaration Date is a normal `FIELD_LABEL` with an `INPUT_LINE` and field type `date`.
- The numbered circles 5–9 and section icons are decorative.
- Footer slogans are `FOOTER`; “Page 2 of 2” is `PAGE_NUMBER`.

## 8. Completed-Form Value Annotation

Values are annotated only on completed forms. Keep them separate from printed label annotations.

- Mark the tight bounding box around the actual written or typed value.
- Preserve the original text exactly in `raw_text`, including Myanmar digits.
- Store normalized text separately; never overwrite the original transcription.
- Use `-` as an observed value only when a hyphen is visibly entered. Do not convert it silently to an empty string.
- For a selected radio button, record the selected option value once at group level.
- For checkboxes, record each option as `true` or `false`.
- For signatures, record presence and the signature-region box; do not attempt to transcribe the signature as a person name.
- If handwriting crosses a box border or printed label, bound the complete handwriting but keep the permanent template region unchanged.

Example:

```json
{
  "field_key": "vehicle_drivable",
  "raw_value": "Yes",
  "normalized_value": true,
  "value_bbox": [0.05, 0.27, 0.07, 0.29],
  "review_status": "accepted"
}
```

## 9. Tables

This Vehicle Damage Claim form does not contain a table. When a future form does:

1. Draw one `TABLE` box around the full grid.
2. Draw `TABLE_CELL` boxes around individual cells when cell-level extraction is required.
3. Label printed column and row headings as `TABLE_HEADER`.
4. Do not treat decorative two-column page layout as a table.
5. Keep merged cells as one cell rather than inventing hidden divisions.

## 10. Quality-Control Checklist

Before approving an annotated page, verify:

- [ ] Every required printed label has a semantic class.
- [ ] English and Burmese equivalents are grouped as one logical label.
- [ ] Every usable input box, line, checkbox, radio button, and signature area has a region.
- [ ] Region boxes exclude printed labels.
- [ ] Every field label is linked to the correct input region or group.
- [ ] Radio buttons are not classified as checkboxes.
- [ ] Checkbox options in Documents Attached remain independent.
- [ ] Decorative icons and section numbers are excluded.
- [ ] Coordinates remain inside the page.
- [ ] `x_max > x_min` and `y_max > y_min` for every bounding box.
- [ ] Blank-layout boxes and completed-value boxes have not been confused.
- [ ] Uncertain Myanmar OCR text is marked for review rather than guessed.
- [ ] IDs and output keys are unique.

## 11. Pilot Procedure

Use these guidelines on the four current images before annotating more data:

1. Annotate the two blank pages for semantic text, visual regions, and relationships.
2. Annotate values and selected controls on the two completed pages.
3. Review all four pages a second time after at least one day or have another reviewer check them.
4. Record every ambiguous case and update this document with the agreed decision.
5. Freeze the guideline as version `1.0` before beginning a larger dataset.

The pilot is successful when the same field is represented consistently on the blank and completed versions and every annotation can be mapped to `schemas/template.schema.json` without inventing new classes.
