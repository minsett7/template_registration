# Burmese Insurance Claim Form Template Registration Plan

## Purpose

Create a reusable template from a blank Burmese insurance claim form. The template identifies fillable regions, understands printed labels, connects each label to its answer area, and produces an approved JSON template for later completed-form extraction.

## Design principles

- Use a fine-tuned PP-DocLayoutV3 model as the source of truth for form-region geometry.
- Use OCR only to read printed Burmese and English labels; OCR does not decide field relationships.
- Use a VLM for semantic interpretation, suggested keys, and quality checks.
- Do not let the VLM invent or silently overwrite coordinates.
- Require human approval before a draft becomes an active template.
- Save every human correction as reusable training data.

## High-level workflow

```text
Blank form PDF/image
        |
        v
Upload, page rendering, and preprocessing
        |
        +-----------------------------+
        |                             |
        v                             v
PP-DocLayoutV3                       Burmese/English OCR
(fillable visual regions)            (printed tokens and boxes)
        |                             |
        +--------------+--------------+
                       |
                       v
             VLM semantic reasoning
                       |
                       v
          Relationship and schema validation
                       |
                       v
             Draft Template JSON
                       |
                       v
                Human review
                       |
                       v
         Approved versioned template
```

## Module contracts

| Module | Input | Output |
|---|---|---|
| Upload and PDF renderer | PDF or image upload | One normalized image per page, document ID, page number, and source metadata |
| Image preprocessing | Page image | Deskewed, normalized page image and coordinate-transformation metadata |
| PP-DocLayoutV3 | Preprocessed page image | Fillable-region boxes: `input_line`, `text_input_box`, `multiline_box`, `checkbox`, `radio_button`, `signature_area`, `table`, `photo_or_stamp_area` |
| Burmese/English OCR | Preprocessed page image | Printed text tokens, word boxes, OCR confidence, and script/language metadata |
| VLM semantic reasoning | Page image, OCR tokens, PP-DocLayoutV3 regions | Semantic text roles, label-to-region proposals, suggested keys/types, and warnings |
| Relationship validator | VLM proposals, OCR tokens, visual regions | Accepted/rejected links, spatial scores, final confidence, unresolved items |
| Draft template generator | Validated field graph | Schema-valid draft Template JSON |
| Human review UI | Draft JSON and page-image overlay | Corrections and approval decision |
| Template repository | Approved template and corrections | Versioned active template, audit trail, and training annotations |

## 1. Upload and page rendering

### Input

```text
vehicle_claim_form.pdf
```

### Output

```json
{
  "document_id": "doc_001",
  "pages": [
    {
      "page_number": 1,
      "image_path": "doc_001/page_001.png",
      "width": 2480,
      "height": 3508
    }
  ]
}
```

## 2. Image preprocessing

### Input

```text
doc_001/page_001.png
```

### Processing

- Render PDFs at a consistent resolution, preferably 300 DPI or higher.
- Correct orientation, skew, perspective, and scan borders.
- Normalize contrast and retain coordinate-transformation metadata.

### Output

```json
{
  "page_image": "doc_001/page_001_clean.png",
  "transform": {
    "rotation_degrees": 0,
    "scale": 1.0
  }
}
```

## 3. PP-DocLayoutV3 visual-region detection

### Model role

Fine-tune PP-DocLayoutV3 with insurance-form classes. It detects where people can fill in the form; it does not read Burmese text.

### Input

```text
doc_001/page_001_clean.png
```

### Output

```json
{
  "page_number": 1,
  "regions": [
    {
      "id": "r_001",
      "type": "input_line",
      "bbox": [870, 520, 2050, 565],
      "confidence": 0.96
    },
    {
      "id": "r_002",
      "type": "checkbox",
      "bbox": [420, 810, 465, 855],
      "confidence": 0.93
    },
    {
      "id": "r_003",
      "type": "signature_area",
      "bbox": [1450, 2900, 2200, 3080],
      "confidence": 0.91
    }
  ]
}
```

### Initial custom classes

```text
input_line
text_input_box
multiline_box
checkbox
radio_button
signature_area
table
photo_or_stamp_area
```

Use padded rectangles for `input_line`; a single-pixel line is too thin to train reliably.

## 4. Burmese and English OCR

### Model role

Read printed labels and return word-level geometry. Benchmark Burmese OCR on real form labels before relying on any model.

### Input

```text
doc_001/page_001_clean.png
```

### Output

```json
{
  "page_number": 1,
  "tokens": [
    {
      "id": "t_001",
      "text": "Policy Number",
      "script": "Latin",
      "bbox": [300, 515, 780, 565],
      "confidence": 0.98
    },
    {
      "id": "t_002",
      "text": "အာမခံအမှတ်",
      "script": "Myanmar",
      "bbox": [300, 580, 820, 635],
      "confidence": 0.89
    }
  ]
}
```

## 5. VLM semantic reasoning

### Model role

The VLM interprets text and layout together. It identifies label roles, proposes which detected region belongs to each label, suggests a stable key, and flags uncertainty.

The VLM must reference existing PP-DocLayoutV3 region IDs. It must not create new coordinates as authoritative output.

### Input

```json
{
  "page_image": "doc_001/page_001_clean.png",
  "ocr_tokens": [
    {
      "id": "t_001",
      "text": "Policy Number",
      "bbox": [300, 515, 780, 565]
    },
    {
      "id": "t_002",
      "text": "အာမခံအမှတ်",
      "bbox": [300, 580, 820, 635]
    }
  ],
  "regions": [
    {
      "id": "r_001",
      "type": "input_line",
      "bbox": [870, 520, 2050, 565]
    }
  ]
}
```

### Output

```json
{
  "label_roles": [
    {
      "token_ids": ["t_001", "t_002"],
      "role": "FIELD_LABEL",
      "meaning": "policy_number",
      "confidence": 0.92
    }
  ],
  "field_proposals": [
    {
      "region_id": "r_001",
      "label_token_ids": ["t_001", "t_002"],
      "relationship": "RIGHT_OF",
      "key": "policy_number",
      "field_type": "text",
      "required": false,
      "confidence": 0.92
    }
  ],
  "warnings": []
}
```

### VLM recommendation

Use a VLM as a controlled semantic layer, with JSON-schema-constrained output. Qwen2.5-VL is suitable for testing semantic reasoning, but its Burmese OCR performance must be benchmarked on your own forms. A self-hosted deployment is preferable for insurance-document privacy.

## 6. Relationship validation

### Purpose

Validate that a VLM-proposed relationship is geometrically plausible. For example, a `RIGHT_OF` label should be horizontally aligned with and close to the selected input region.

### Input

```json
{
  "label_bbox": [300, 515, 820, 635],
  "region_bbox": [870, 520, 2050, 565],
  "relationship": "RIGHT_OF"
}
```

### Output

```json
{
  "accepted": true,
  "spatial_score": 0.95,
  "final_confidence": 0.91
}
```

## 7. Draft Template JSON generation

### Input

Validated fields from every page.

### Output

```json
{
  "template_id": "vehicle_claim_v1_draft",
  "status": "REVIEW_REQUIRED",
  "pages": [
    {
      "page_number": 1,
      "fields": [
        {
          "field_id": "f_001",
          "key": "policy_number",
          "label": {
            "en": "Policy Number",
            "my": "အာမခံအမှတ်"
          },
          "field_type": "text",
          "input_region_id": "r_001",
          "label_token_ids": ["t_001", "t_002"],
          "value_bbox": [870, 520, 2050, 565],
          "relationship": "RIGHT_OF",
          "confidence": 0.91
        }
      ]
    }
  ]
}
```

## 8. Human review and approval

### Input

Draft Template JSON with an image overlay showing labels, field boxes, and label-to-field links.

### Reviewer actions

- Correct field boxes and visual classes.
- Correct Burmese/English labels.
- Correct label-to-region links.
- Rename or approve generated keys.
- Add missing regions and validation rules.
- Approve or reject the template.

### Output

```json
{
  "field_id": "f_001",
  "change_type": "KEY_CONFIRMED",
  "old_value": "policy_number",
  "new_value": "policy_number",
  "reviewer_id": "reviewer_01",
  "approved": true
}
```

## 9. Template repository

### Input

Approved template and all reviewer corrections.

### Output

- Active versioned template JSON.
- Original form image hash and metadata.
- Revision history and reviewer audit trail.
- Approved annotations for PP-DocLayoutV3 and future semantic-model training.

## Training roadmap

### Phase 1: PP-DocLayoutV3 fine-tuning

Train a custom insurance-form region detector using:

- Ten real pages from five two-page forms, fully annotated.
- Synthetic blank-form pages to create visual diversity.
- Augmentations for rotation, scan noise, blur, perspective, contrast, and DPI.

Keep one whole two-page form out of the training data for validation. Do not split page 1 and page 2 of the same form between training and validation.

### Phase 2: VLM-assisted registration

Use the VLM with PP-DocLayoutV3 outputs and OCR tokens to create a draft template. Require human review for every template.

### Phase 3: Semantic model

After accumulating sufficiently reviewed Burmese/English labels, fine-tune LayoutLMv3 or LayoutXLM for fast, predictable semantic token classification. Retain the VLM for uncertain cases and reviewer assistance.

## Safety and quality rules

- A template remains `REVIEW_REQUIRED` until approved by a reviewer.
- VLM output must validate against a strict JSON schema.
- VLM output may reference region IDs but may not be the final authority for coordinates.
- Low-confidence OCR, visual detections, and VLM proposals must be highlighted in review.
- Store corrections as structured ground truth; do not retrain automatically after each correction.
- Prefer self-hosted inference for insurance documents or confirm that any external model provider satisfies applicable privacy and data-handling requirements.

