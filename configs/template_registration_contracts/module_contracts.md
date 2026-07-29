# Template Registration Module Contracts

## Scope

This contract coordinates the three model components used to register a blank Burmese insurance form:

```text
OCR
  → printed tokens and token geometry

PP-DocLayoutV3
  → fillable regions and region geometry

VLM
  → semantic labels, label-to-region relationships, keys and field types

Deterministic assembler
  → schema-valid draft template with canonical geometry
```

The VLM must reference upstream IDs. It must not invent bounding boxes. The deterministic assembler resolves those references and copies the canonical geometry into the final draft template.

## Included schemas

| File | Producer | Consumer |
|---|---|---|
| `ocr-output.schema.json` | OCR service | VLM-input builder |
| `layout-output.schema.json` | Fine-tuned PP-DocLayoutV3 service | VLM-input builder |
| `vlm-input.schema.json` | Integration service | VLM |
| `vlm-semantic-draft.schema.json` | VLM | Deterministic assembler |
| `template-draft.schema.json` | Deterministic assembler | Human-review UI and repository |
| `common.schema.json` | Shared definitions | All schemas |

All files use JSON Schema Draft 2020-12.

## Shared requirements

| Item | Convention |
|---|---|
| Encoding | UTF-8 |
| Burmese text normalization | Unicode NFC |
| Page numbering | One-based |
| Page IDs | `page_001`, `page_002`, and so on |
| Model-interface coordinates | Pixels |
| Bounding-box order | `[x_min, y_min, x_max, y_max]` |
| Coordinate origin | Top-left of the preprocessed page |
| Confidence | `0.0` through `1.0` |
| Template coordinates | Normalized to `[0,1]` by the assembler |
| Unknown information | Use `null` or a warning; never guess |
| Schema version | Semantic version, initially `1.0.0` |

OCR and layout outputs for a page must have identical values for:

```text
document_id
page_id
page_number
image_sha256
width
height
```

The integration service must reject the job before VLM execution if any of these values differ.

## OCR requirements

The OCR service owns printed-text recognition and text geometry.

It must:

- Return word-level or meaningful phrase-level tokens.
- Preserve original recognition in `text`.
- Put safe normalization in `normalized_text`.
- Return low-confidence text instead of silently deleting it.
- Mark language/script as `my`, `en`, `mixed`, or `unknown`.
- Produce stable reading order.
- Keep every bounding box within page boundaries.
- Avoid semantic classification and input-region detection.

It must not:

- Label tokens as `FIELD_LABEL`, `SECTION_HEADER`, or similar.
- Generate business keys.
- Detect empty input areas.
- Silently repair uncertain Burmese text.

## PP-DocLayoutV3 requirements

The fine-tuned layout model owns fillable-region geometry.

Initial classes:

```text
TEXT_INPUT_BOX
MULTILINE_BOX
INPUT_LINE
CHECKBOX
RADIO_BUTTON
SIGNATURE_AREA
TABLE
TABLE_CELL
PHOTO_AREA
STAMP_AREA
CHARACTER_BOX_GROUP
```

It must:

- Run on the complete preprocessed page.
- Exclude printed labels from input-region boxes.
- Use a padded rectangle around `INPUT_LINE`.
- Detect each checkbox and radio button separately.
- Return segmentation polygons when available.
- Return stable, unique region IDs.
- Apply duplicate suppression before returning predictions.
- Use `parent_region_id` for table cells when appropriate.

It must not:

- Read or translate printed text.
- Generate semantic labels or business keys.
- Return logical `CHECKBOX_GROUP` or `RADIO_GROUP` objects initially.

## VLM input requirements

The integration service constructs the VLM input from validated OCR and layout outputs.

The VLM receives:

- Page image reference.
- OCR tokens and token boxes.
- PP-DocLayoutV3 regions and region boxes.
- Allowed semantic classes.
- Allowed relationship types.

Allowed semantic classes:

```text
FORM_TITLE
SECTION_HEADER
FIELD_LABEL
CHECKBOX_LABEL
RADIO_LABEL
TABLE_HEADER
INSTRUCTION
SIGNATURE_LABEL
FOOTER
PAGE_NUMBER
OTHER
```

Allowed relationships:

```text
BELOW
ABOVE
RIGHT_OF
INSIDE
GROUP_BELOW
CHECKBOX_BEFORE
CHECKBOX_AFTER
RADIO_BEFORE
RADIO_AFTER
TABLE_BELOW
SIGNATURE_BELOW
HAS_TRANSLATION
NO_RELATION
```

## VLM output requirements

The VLM must:

- Return strict JSON only.
- Reference only supplied `token_id` and `region_id` values.
- Group equivalent English and Burmese text under one logical label.
- Generate unique `snake_case` field keys.
- Use `null` when required/optional status is unknown.
- Return warnings for ambiguity, missing labels, missing regions, and suspicious OCR.
- Always return `REVIEW_REQUIRED`.

The VLM must not:

- Invent or modify geometry.
- Approve a template.
- Remove low-confidence upstream objects silently.
- Guess unreadable Burmese text.

## Deterministic assembler requirements

The assembler:

1. Validates all four upstream JSON documents.
2. Resolves every VLM token reference against OCR output.
3. Resolves every VLM region reference against layout output.
4. Rejects unknown or cross-page references.
5. Copies canonical region geometry into the draft template.
6. Converts pixel boxes to normalized boxes.
7. Validates spatial relationships.
8. Rejects duplicate keys and IDs.
9. Adds model and source provenance.
10. Emits a `REVIEW_REQUIRED` template.

## Validation beyond JSON Schema

JSON Schema cannot enforce every cross-record rule. Application validation must also verify:

- `x_max > x_min` and `y_max > y_min`.
- Coordinates stay inside the page.
- IDs are unique at document scope.
- Reading-order values are valid.
- All token and region references exist on the same page.
- Field keys are unique across the template.
- `TABLE_CELL.parent_region_id` points to a `TABLE`.
- Radio options reference `RADIO_BUTTON` regions.
- Checkbox options reference `CHECKBOX` regions.
- A signature field references a `SIGNATURE_AREA`.
- Image hashes match across module outputs.

## Versioning

Any breaking field rename, enum change, coordinate change, or required-property change must increment the major schema version.

Additive optional fields may increment the minor version.

Model teams should pin the exact schema version used for every inference result.
