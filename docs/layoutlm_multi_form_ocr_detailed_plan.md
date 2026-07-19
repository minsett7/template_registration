# AI-Assisted Multi-Form OCR System Using LayoutLM

## 1. Project Overview

The goal of this project is to build an OCR platform that can support multiple company forms without requiring developers or users to manually configure every field from the beginning.

When a company uploads a new blank or sample form, the system should automatically analyze the document, detect its labels and input regions, understand the relationships between them, and generate a reusable form template.

The user’s role is primarily to review the automatically generated template and correct mistakes such as:

- Incorrectly detected field labels
- Missing fields
- Incorrect field boundaries
- Incorrect label-to-input-field relationships
- Incorrect output key names
- Incorrect field types
- Incorrect OCR model selection
- Incorrect validation rules

After the user approves the generated template, the system stores it and reuses it when completed forms of the same type are scanned.

The final system should support:

- Multiple form templates
- Automatic form-layout analysis
- Automatic field detection
- Automatic field-key generation
- Printed Burmese and English OCR
- Burmese handwritten OCR
- Checkbox, radio button, signature, and table detection
- Automatic form-template recognition
- Human verification
- JSON, CSV, Excel, database, API, and webhook output
- Continuous improvement using user corrections

---

# 2. Main System Concept

The system consists of two main workflows:

1. **Form Template Registration**
2. **Completed Form Processing**

## 2.1 Form Template Registration

This workflow is used when the company uploads a new form that the system has not previously processed.

```text
Upload blank or sample form
        ↓
Image preprocessing
        ↓
OCR text and bounding-box detection
        ↓
Visual layout-object detection
        ↓
LayoutLM semantic analysis
        ↓
Label-to-field relationship detection
        ↓
Automatic output-key generation
        ↓
Automatic template generation
        ↓
User reviews and corrects mistakes
        ↓
Template testing
        ↓
Approved template is saved
```

## 2.2 Completed Form Processing

This workflow is used after the form template has been registered and approved.

```text
Upload completed form
        ↓
Image-quality checking
        ↓
Image preprocessing
        ↓
Automatic form-template recognition
        ↓
Reference-image alignment
        ↓
Saved field-region extraction
        ↓
Field-specific OCR or detection
        ↓
Normalization and validation
        ↓
Human verification
        ↓
Structured output
```

---

# 3. Important Design Principle

LayoutLM should be used as the semantic document-understanding component, but it should not be the only component in the system.

LayoutLM works with:

- OCR text
- OCR token bounding boxes
- Document image features
- Spatial relationships
- Reading order

However, a blank form often contains input areas without text.

Example:

```text
Name: ______________________________
```

The word `Name` can be detected by OCR, but the empty line may not produce any OCR token. Therefore, LayoutLM alone may not reliably detect the input area.

The system should combine:

```text
OCR Engine
+ OpenCV Geometry Detection
+ Layout Object Detection
+ LayoutLM Semantic Classification
+ Spatial Relationship Rules
```

This hybrid architecture is necessary to detect both semantic labels and empty visual input regions.

---

# 4. Proposed High-Level Architecture

```text
                         TEMPLATE REGISTRATION

New form
   ↓
Document preprocessing
   ↓
OCR text detection and recognition
   ↓
Line, box, table, checkbox, and region detection
   ↓
LayoutLM semantic classification
   ↓
Label-to-field relationship builder
   ↓
Key-name and field-type generator
   ↓
Automatic template draft
   ↓
User correction and approval
   ↓
Template registry


                         DOCUMENT PROCESSING

Completed form
   ↓
Quality checking and preprocessing
   ↓
Template recognition
   ↓
Image alignment
   ↓
Field extraction
   ↓
OCR router
   ↓
Validation
   ↓
Human review
   ↓
JSON / CSV / Excel / Database / API
```

---

# 5. Form Template Registration Workflow

## 5.1 Uploading a New Form

The user uploads one or more files representing the same form.

Supported formats may include:

- PDF
- PNG
- JPEG
- TIFF
- Scanned image
- Camera photograph

Recommended input:

- One clean blank form
- Three to five completed samples
- Multiple pages if the form is multi-page

The user provides basic metadata:

```json
{
  "template_name": "Vehicle Damage Claim Form",
  "template_code": "vehicle_damage_claim",
  "version": "1.0",
  "languages": ["my", "en"],
  "department": "Insurance Claims",
  "description": "Vehicle accident and damage claim form"
}
```

The system generates a unique internal template ID.

---

## 5.2 Image Quality Checking

Before layout analysis, the system evaluates whether the uploaded document is suitable.

Quality checks may include:

- Blur detection
- Low-resolution detection
- Excessive shadow detection
- Overexposure or underexposure
- Missing document edges
- Severe perspective distortion
- Incorrect orientation
- Partial document capture
- Text-size estimation

Example quality result:

```json
{
  "quality_score": 0.87,
  "blur_score": 0.91,
  "brightness_score": 0.82,
  "document_complete": true,
  "orientation": "portrait",
  "warnings": []
}
```

If the image quality is too low, the system should ask the user to upload or capture the form again.

---

## 5.3 Document Preprocessing

The preprocessing pipeline should include:

1. Document boundary detection
2. Perspective correction
3. Rotation correction
4. Deskewing
5. Noise reduction
6. Contrast improvement
7. Sharpness adjustment
8. Background removal where necessary
9. Page-size normalization
10. Optional binarization for line and box detection

The system should retain:

- Original image
- Preprocessed image
- Grayscale image
- Binary image
- Edge map
- Page dimensions
- Transformation metadata

Example preprocessing metadata:

```json
{
  "original_width": 3024,
  "original_height": 4032,
  "processed_width": 1654,
  "processed_height": 2339,
  "rotation_applied": 1.3,
  "perspective_corrected": true
}
```

---

# 6. OCR Text and Bounding-Box Detection

The first semantic input for LayoutLM comes from the OCR engine.

Recommended OCR pipeline:

- Text detection
- Text-line orientation detection
- Text recognition
- Word or token bounding-box extraction
- Confidence scoring
- Language detection
- Reading-order estimation

The OCR output should include:

```json
{
  "text": "Claimant Name",
  "bbox": [112, 255, 330, 296],
  "confidence": 0.96,
  "language": "en",
  "page": 1
}
```

For Burmese and bilingual forms, the OCR system must support:

- Myanmar Unicode text
- English text
- Myanmar digits
- Arabic digits
- Mixed-language lines
- Common insurance and business terms

Before sending OCR results to LayoutLM, normalize:

- Unicode
- Whitespace
- Punctuation
- Myanmar and English digit styles
- Broken OCR line segments
- Duplicate tokens
- Reading order

---

# 7. Visual Layout-Object Detection

The system must identify objects that do not contain readable text.

These may include:

- Empty text boxes
- Horizontal writing lines
- Rectangular input areas
- Checkboxes
- Radio buttons
- Tables
- Table rows and columns
- Signature boxes
- Photo areas
- Stamp areas
- Paragraph boxes
- Date boxes
- Individual character boxes

Possible implementation methods:

- OpenCV contour detection
- Hough line transform
- Morphological operations
- Connected-component analysis
- PP-Structure
- Object-detection model such as YOLO
- Table-structure recognition model

Example detected visual object:

```json
{
  "object_type": "input_line",
  "bbox": [350, 252, 910, 298],
  "confidence": 0.89,
  "page": 1
}
```

Example checkbox object:

```json
{
  "object_type": "checkbox",
  "bbox": [420, 610, 449, 639],
  "confidence": 0.94,
  "page": 1
}
```

Visual objects should be stored separately from OCR tokens before they are combined during relationship analysis.

---

# 8. LayoutLM Semantic Analysis

## 8.1 Purpose of LayoutLM

LayoutLM should classify OCR tokens according to their semantic roles.

Recommended entity classes:

```text
FORM_TITLE
SECTION_HEADER
FIELD_LABEL
FIELD_VALUE
INSTRUCTION
CHECKBOX_LABEL
RADIO_LABEL
TABLE_HEADER
TABLE_CELL_LABEL
SIGNATURE_LABEL
DATE_LABEL
AMOUNT_LABEL
NRC_LABEL
ADDRESS_LABEL
FOOTER
PAGE_NUMBER
OTHER
```

For sequence labeling, use BIO labels:

```text
B-FIELD_LABEL
I-FIELD_LABEL
B-SECTION_HEADER
I-SECTION_HEADER
B-INSTRUCTION
I-INSTRUCTION
```

Example:

```json
{
  "tokens": [
    "Claimant",
    "Name",
    "Date",
    "of",
    "Accident"
  ],
  "labels": [
    "B-FIELD_LABEL",
    "I-FIELD_LABEL",
    "B-FIELD_LABEL",
    "I-FIELD_LABEL",
    "I-FIELD_LABEL"
  ]
}
```

---

## 8.2 LayoutLM Inputs

For each page, the model receives:

- Page image
- OCR tokens
- Token bounding boxes
- Token IDs
- Attention masks
- Optional token confidence
- Normalized coordinates

Bounding boxes must typically be normalized to a fixed coordinate space such as `0–1000`.

Example:

```json
{
  "token": "Name",
  "bbox": [120, 180, 230, 220]
}
```

---

## 8.3 Recommended Model Choice

Possible models include:

- LayoutLMv3
- LayoutXLM
- LiLT
- DocFormer
- Other multilingual document-understanding models

For Burmese and English forms, the selected model should be tested carefully because multilingual support and tokenizer coverage may differ.

A multilingual text encoder or custom tokenizer strategy may be required if Burmese tokenization is poor.

The first experiment should compare:

1. LayoutLMv3 with OCR text
2. LayoutXLM or another multilingual alternative
3. Rule-based layout classification baseline

The final model should be selected based on:

- Field-label classification accuracy
- Section-header accuracy
- Burmese token handling
- Inference speed
- Hardware requirements
- Ease of fine-tuning

---

# 9. LayoutLM Training Dataset

LayoutLM needs labeled document examples.

## 9.1 Annotation Unit

Each training sample should contain:

- Page image
- OCR words or tokens
- Bounding boxes
- Semantic labels
- Document ID
- Template or form category
- Language information

Example dataset record:

```json
{
  "id": "vehicle_claim_001_page_1",
  "image": "images/vehicle_claim_001_page_1.png",
  "tokens": [
    "Policy",
    "Number",
    "Claimant",
    "Name"
  ],
  "bboxes": [
    [100, 120, 180, 150],
    [185, 120, 260, 150],
    [100, 200, 190, 230],
    [195, 200, 260, 230]
  ],
  "ner_tags": [
    "B-FIELD_LABEL",
    "I-FIELD_LABEL",
    "B-FIELD_LABEL",
    "I-FIELD_LABEL"
  ]
}
```

---

## 9.2 General Labels Instead of Form-Specific Labels

The model should initially learn general document roles.

Recommended labels:

- `FIELD_LABEL`
- `SECTION_HEADER`
- `FORM_TITLE`
- `INSTRUCTION`
- `CHECKBOX_LABEL`
- `TABLE_HEADER`
- `SIGNATURE_LABEL`
- `FOOTER`
- `OTHER`

Avoid starting with hundreds of business-specific classes such as:

- `CLAIMANT_NAME_LABEL`
- `POLICY_NUMBER_LABEL`
- `VEHICLE_NUMBER_LABEL`

General classes allow the model to transfer across different forms.

Business-specific meaning can be added later through:

- Key-name generation
- Label normalization
- Field-type prediction
- Validation-rule mapping

---

## 9.3 Dataset Diversity

The training dataset should contain:

- Burmese-only forms
- English-only forms
- Bilingual forms
- Different industries
- Different page sizes
- Different fonts
- Different scan qualities
- Forms with lines
- Forms with boxes
- Forms with tables
- Forms with checkboxes
- Multi-page forms
- Forms with similar labels in different positions

Recommended initial target:

| Dataset stage | Suggested pages |
|---|---:|
| Prototype | 100–300 annotated pages |
| Initial MVP | 500–1,000 annotated pages |
| Better cross-form performance | 2,000–5,000 annotated pages |
| Stronger production model | 10,000+ annotated pages over time |

The actual requirement depends on form diversity and annotation quality.

---

# 10. Label-to-Field Relationship Builder

LayoutLM may classify a text as a field label, but the system still needs to identify the correct input region.

Example:

```text
Claimant Name: ______________________________
```

The system must connect:

```text
Label: "Claimant Name"
Input area: horizontal line on the right
```

## 10.1 Relationship Types

Possible relationships include:

- Right of label
- Below label
- Inside the same box
- Checkbox before label
- Checkbox after label
- Radio option beside label
- Table below section header
- Signature box below signature label
- Multiple character boxes after label

Example relation:

```json
{
  "label_id": "label_023",
  "field_region_id": "region_078",
  "relationship": "right_of",
  "confidence": 0.91
}
```

---

## 10.2 Initial Rule-Based Method

The first version can use rules based on:

- Horizontal distance
- Vertical distance
- Alignment
- Overlap
- Reading order
- Nearest region
- Region shape
- Label class
- Section boundary
- Relative size
- Page column

Example scoring:

```text
relationship_score =
    horizontal_alignment_score × 0.25
  + vertical_alignment_score × 0.20
  + distance_score × 0.20
  + semantic_compatibility × 0.20
  + region_shape_score × 0.15
```

---

## 10.3 Future Machine-Learning Relationship Model

After collecting enough corrected relationships, the system can train a model to predict label-field connections.

Possible approaches:

- Pair-classification neural network
- Graph neural network
- Document relation-extraction model
- Transformer using label and region features
- LayoutLM relation-extraction head

Training pairs:

```json
{
  "label_text": "Policy Number",
  "label_bbox": [100, 200, 250, 235],
  "candidate_region_bbox": [280, 195, 800, 240],
  "candidate_type": "input_line",
  "relationship": "linked"
}
```

Negative examples should include nearby but unrelated regions.

---

# 11. Automatic Field-Type Prediction

Once a label and input area are linked, the system predicts the field type.

Possible field types:

- Text
- Long text
- Person name
- Address
- NRC number
- Policy number
- Claim number
- Phone number
- Email
- Date
- Time
- Integer
- Decimal
- Currency
- Percentage
- Checkbox
- Radio group
- Dropdown-like option group
- Signature
- Table
- Photo
- Stamp

Prediction signals:

- Label text
- Burmese or English keywords
- Input-region shape
- Region dimensions
- Nearby instructions
- Number of boxes
- Checkbox count
- Table structure
- LayoutLM embedding
- Previously registered field patterns

Example:

```json
{
  "label": "Date of Accident",
  "predicted_field_type": "date",
  "confidence": 0.95
}
```

---

# 12. Printed and Handwritten Field-Type Prediction

The system should also predict whether a completed field will contain:

- Printed text
- Handwritten text
- Numeric handwriting
- Checkbox marks
- Signature
- Mixed content

Possible signals:

- Form instructions
- Company configuration
- Field type
- Historical completed forms
- Region design
- User correction

The system may default blank input regions to handwritten unless the form is known to be digitally filled.

Example:

```json
{
  "field_key": "claimant_name",
  "input_style": "handwritten",
  "confidence": 0.77
}
```

The user can correct this during template review.

---

# 13. Automatic Key-Name Generation

The system should convert detected labels into stable output keys.

Examples:

| Detected label | Generated key |
|---|---|
| Claimant Name | `claimant_name` |
| Policy Number | `policy_number` |
| Date of Accident | `date_of_accident` |
| Estimated Repair Cost | `estimated_repair_cost` |
| NRC Number | `nrc_number` |
| ယာဉ်အမှတ် | `vehicle_number` |

For bilingual labels:

```text
Claimant Name
အရေးဆိုသူအမည်
```

Generated result:

```json
{
  "label_en": "Claimant Name",
  "label_my": "အရေးဆိုသူအမည်",
  "key": "claimant_name"
}
```

## 13.1 Key-Generation Pipeline

```text
Detected label
   ↓
Language detection
   ↓
OCR normalization
   ↓
Bilingual-label grouping
   ↓
Business-term normalization
   ↓
English canonical name generation
   ↓
snake_case conversion
   ↓
Duplicate-key checking
```

## 13.2 Key-Generation Rules

- Lowercase
- Use `snake_case`
- Remove punctuation
- Remove unnecessary words
- Prefer short but meaningful names
- Avoid reserved database keywords
- Add numeric suffix for duplicates
- Preserve stable keys between template versions

Example duplicate handling:

```text
name
name_2
name_3
```

A better semantic method may generate:

```text
claimant_name
driver_name
witness_name
```

The user must approve or edit generated keys before activation.

---

# 14. Automatic Validation-Rule Suggestions

The system should suggest validation rules based on field type and label meaning.

Examples:

## Date

```json
{
  "field_type": "date",
  "required": true,
  "accepted_formats": [
    "YYYY-MM-DD",
    "DD/MM/YYYY",
    "Myanmar date format"
  ]
}
```

## NRC Number

```json
{
  "field_type": "nrc_number",
  "normalization": [
    "unicode_normalize",
    "normalize_myanmar_digits"
  ],
  "validation": {
    "type": "regex",
    "pattern": "company-approved NRC pattern"
  }
}
```

## Amount

```json
{
  "field_type": "currency",
  "currency": "MMK",
  "minimum": 0,
  "allow_commas": true
}
```

## Phone Number

```json
{
  "field_type": "phone",
  "country": "MM",
  "allow_myanmar_digits": true
}
```

Validation rules should remain configurable because company requirements may differ.

---

# 15. Automatic Template JSON Generation

After analysis, the system generates a template draft.

Example:

```json
{
  "template_id": "tpl_vehicle_damage_claim_v1",
  "name": "Vehicle Damage Claim Form",
  "version": "1.0",
  "status": "review_required",
  "languages": ["my", "en"],
  "pages": [
    {
      "page_number": 1,
      "width": 1654,
      "height": 2339,
      "fields": [
        {
          "field_id": "fld_001",
          "label": {
            "en": "Claimant Name",
            "my": "အရေးဆိုသူအမည်"
          },
          "key": "claimant_name",
          "field_type": "person_name",
          "input_style": "handwritten",
          "label_bbox": [0.08, 0.15, 0.25, 0.18],
          "value_bbox": [0.27, 0.145, 0.80, 0.19],
          "relationship": "right_of",
          "ocr_engine": "trocr_burmese_handwritten",
          "required": true,
          "confidence_threshold": 0.80,
          "generation_confidence": 0.91
        }
      ]
    }
  ]
}
```

Use normalized coordinates between `0` and `1`.

This makes field regions independent of image resolution.

---

# 16. User Template Review and Correction

The user should not create the template manually from scratch.

The system first generates the layout, fields, keys, types, and relationships. The user then checks the draft.

## 16.1 Review Interface

The interface should show:

### Left Panel

- Form image
- Automatically detected labels
- Automatically detected field regions
- Connection lines between labels and fields
- Section boundaries
- Confidence colors
- Page navigation
- Zoom and pan

### Right Panel

For the selected field:

- Detected label
- Generated key
- Field type
- Input style
- OCR model
- Required status
- Validation rule
- Confidence
- Relationship type

## 16.2 User Corrections

The user can:

- Rename the field key
- Correct the label text
- Adjust the label box
- Adjust the input-region box
- Change field type
- Change printed or handwritten type
- Change OCR model
- Delete a false field
- Add a missing field
- Merge duplicate fields
- Split incorrectly merged fields
- Change label-to-field relationship
- Configure validation
- Change required or optional status
- Mark a field as ignored

Manual editing is a correction mechanism, not the primary field-creation workflow.

---

# 17. Template Confidence and Review Priority

Each generated field should have multiple confidence values:

- OCR-label confidence
- Semantic-classification confidence
- Visual-region confidence
- Relationship confidence
- Key-generation confidence
- Field-type confidence
- Overall generation confidence

Example:

```json
{
  "ocr_confidence": 0.96,
  "semantic_confidence": 0.91,
  "region_confidence": 0.85,
  "relationship_confidence": 0.82,
  "key_confidence": 0.94,
  "overall_confidence": 0.88
}
```

Low-confidence fields should be shown first.

Suggested categories:

```text
0.90–1.00    High confidence
0.75–0.89    Review recommended
Below 0.75   Review required
```

---

# 18. Template Testing Before Activation

The generated template should be tested with completed sample forms.

Recommended minimum:

- Three completed examples for a basic test
- Ten or more examples for better confidence

Testing workflow:

```text
Upload completed sample
        ↓
Align with generated template
        ↓
Extract field crops
        ↓
Run field-specific OCR
        ↓
Display results
        ↓
Check crop accuracy
        ↓
Correct template if necessary
```

The testing report should include:

- Fields detected
- Missing fields
- Incorrect crops
- OCR confidence
- Validation failures
- Average extraction confidence
- Template-alignment score
- User corrections required

Template states:

```text
DRAFT
   ↓
ANALYZING
   ↓
REVIEW_REQUIRED
   ↓
TESTING
   ↓
ACTIVE
   ↓
ARCHIVED
```

---

# 19. Template Storage

The approved template should store:

## Metadata

- Template ID
- Name
- Code
- Version
- Description
- Department
- Languages
- Page count
- Status
- Created by
- Approved by
- Created date
- Updated date

## Files

- Original blank form
- Preprocessed reference image
- Page images
- Thumbnail
- Edge map
- Optional visual descriptors

## Layout Data

- OCR tokens
- Label boxes
- Input-region boxes
- Visual objects
- Field relationships
- Section hierarchy
- Reading order

## Field Configuration

- Key
- Label
- Field type
- Input style
- OCR engine
- Bounding boxes
- Validation
- Confidence threshold
- Export mapping

## Recognition Fingerprints

- Aspect ratio
- Page count
- Anchor texts
- Perceptual hash
- ORB or SIFT descriptors
- Layout embedding
- Logo features

---

# 20. Template Versioning

Templates must be versioned.

Example:

```text
vehicle_damage_claim_v1
vehicle_damage_claim_v2
vehicle_damage_claim_v3
```

Create a new version when:

- Field positions change
- Labels change
- New fields are added
- Existing fields are removed
- Page count changes
- Table structure changes
- Validation requirements change

Historical scanned documents must remain linked to the exact template version used during processing.

Do not overwrite the old template definition.

---

# 21. Automatic Form Recognition

When the user uploads a completed document, the system should identify the form template.

Use several signals.

## 21.1 Basic Filtering

- Page count
- Orientation
- Aspect ratio
- Page dimensions
- Department or source, if known

## 21.2 Anchor-Text Matching

Compare OCR-detected text against template anchor texts.

Examples:

- Form title
- Section headings
- Unique labels
- Company name
- Form code
- Revision number

Use fuzzy matching because OCR may not be perfect.

## 21.3 Visual Feature Matching

Use:

- ORB
- SIFT where appropriate
- Homography matching
- Perceptual hashing
- Edge-map similarity
- Logo matching

## 21.4 Layout Similarity

Compare:

- Label positions
- Section positions
- Table locations
- Checkbox groups
- Reading order
- Page structure

## 21.5 LayoutLM Document Embedding or Classifier

A document-classification model can predict the form family.

Example result:

```json
{
  "selected_template": "vehicle_damage_claim_v1",
  "confidence": 0.94,
  "alternatives": [
    {
      "template_id": "vehicle_accident_report_v2",
      "confidence": 0.64
    }
  ]
}
```

## 21.6 Decision Thresholds

```text
Score >= 0.85
Automatically select template

0.65 <= Score < 0.85
Show top candidate templates

Score < 0.65
Ask user to select manually or register a new form
```

The system should never silently process a document using a low-confidence template.

---

# 22. Image Alignment

After template recognition, align the completed document to the stored reference form.

```text
Uploaded completed form
        ↓
Document boundary detection
        ↓
Perspective correction
        ↓
Orientation correction
        ↓
Reference feature matching
        ↓
Homography calculation
        ↓
Warp to reference dimensions
        ↓
Apply saved field coordinates
```

Alignment is essential because camera-captured forms may be:

- Rotated
- Shifted
- Scaled
- Perspective-distorted
- Slightly cropped
- Stretched
- Captured from different distances

Store an alignment score.

If alignment confidence is low:

- Retry with another method
- Use anchor-relative location
- Ask user for a better image
- Send the document to manual review

---

# 23. Field Extraction

After alignment, use the saved normalized coordinates to crop each field.

For each crop, store:

- Document ID
- Template ID
- Template version
- Field ID
- Crop path
- Page number
- Original coordinates
- Aligned coordinates
- Preprocessing steps
- Extraction confidence

Field-specific preprocessing may include:

- Grayscale conversion
- Contrast enhancement
- Line removal
- Border removal
- Denoising
- Upscaling
- Thresholding
- Padding
- Rotation correction

---

# 24. OCR Router

Each field should be sent to the correct extraction model.

| Field category | Suggested extraction |
|---|---|
| Printed Burmese and English | PaddleOCR |
| Burmese handwriting | Fine-tuned TrOCR |
| Printed numbers | Digit-restricted OCR |
| Handwritten numbers | Numeric handwriting model |
| Date | OCR plus date parser |
| Checkbox | Mark classifier |
| Radio group | Selection classifier |
| Signature | Presence detector |
| Table | Table recognition plus cell OCR |
| Photo | Region extraction |
| Stamp | Stamp detector |
| Long handwritten paragraph | Handwriting model plus mandatory review |

Example OCR routing configuration:

```json
{
  "field_key": "claimant_name",
  "ocr_engine": "trocr_burmese_handwritten",
  "preprocessing_profile": "handwriting_text_line",
  "language": "my",
  "decoder_constraints": null
}
```

---

# 25. OCR Output Normalization

OCR output should be normalized before validation.

Normalization may include:

- Unicode normalization
- Whitespace cleanup
- Line-break cleanup
- Myanmar digit conversion
- Arabic digit conversion
- Currency-symbol normalization
- Date-separator normalization
- Punctuation correction
- Common OCR-confusion correction
- Case normalization for English codes

Store both:

```json
{
  "raw_value": "၁၂ / ဥကတ ( နိုင် ) ၀၁၂၃၄၅",
  "normalized_value": "၁၂/ဥကတ(နိုင်)၀၁၂၃၄၅"
}
```

Never discard the raw OCR output.

---

# 26. Validation Engine

Validation should operate at two levels.

## 26.1 Field-Level Validation

Examples:

- Required-field checking
- Date-format checking
- Number-format checking
- NRC-format checking
- Phone-format checking
- Amount-range checking
- Policy-number format
- Claim-number format
- Maximum-length checking

## 26.2 Cross-Field Validation

Examples:

- Accident date cannot be after claim-submission date
- Claim amount must be greater than zero
- Selected claim type may require specific fields
- Vehicle number must exist for vehicle claims
- Claimant and policyholder relationship may be required
- Signature must be present when declaration checkbox is checked

Validation result:

```json
{
  "field_key": "accident_date",
  "value": "2026-07-21",
  "valid": false,
  "errors": [
    {
      "code": "DATE_AFTER_SUBMISSION",
      "message": "Accident date cannot be later than submission date."
    }
  ]
}
```

---

# 27. Human Verification Workflow

The review interface should display:

- Original document
- Aligned document
- Field crop
- OCR prediction
- Normalized value
- Confidence score
- Validation result
- Editable value
- Previous correction, if available

Prioritize fields that are:

- Low confidence
- Required but missing
- Validation failures
- OCR model disagreements
- Alignment-sensitive
- Long handwritten text
- Financial or identity-related fields

Review decisions may include:

- Accept
- Edit
- Reject
- Mark unreadable
- Request rescan
- Mark not applicable

---

# 28. Structured Output

Use canonical JSON internally.

Example:

```json
{
  "document_id": "doc_000123",
  "template": {
    "template_id": "tpl_vehicle_damage_claim",
    "version": "1.0",
    "match_confidence": 0.94
  },
  "processing": {
    "quality_score": 0.88,
    "alignment_score": 0.92,
    "status": "review_required"
  },
  "fields": {
    "claimant_name": {
      "raw_value": "မောင်အောင်အောင်",
      "normalized_value": "မောင်အောင်အောင်",
      "confidence": 0.86,
      "valid": true,
      "review_required": false,
      "ocr_engine": "trocr_burmese_handwritten"
    },
    "nrc_number": {
      "raw_value": "၁၂ / ဥကတ (နိုင်) ၀၁၂၃၄၅",
      "normalized_value": "၁၂/ဥကတ(နိုင်)၀၁၂၃၄၅",
      "confidence": 0.79,
      "valid": true,
      "review_required": true,
      "ocr_engine": "trocr_burmese_handwritten"
    }
  }
}
```

Export options:

- JSON
- CSV
- Excel
- PostgreSQL
- MySQL
- REST API
- Webhook
- Existing company application

JSON should remain the master internal format because CSV cannot preserve detailed metadata such as confidence, validation errors, and review history.

---

# 29. Continuous Improvement From Corrections

Every correction should be stored as training data.

For template corrections, store:

```json
{
  "document_id": "template_doc_001",
  "predicted_class": "FIELD_LABEL",
  "corrected_class": "SECTION_HEADER",
  "predicted_bbox": [100, 200, 300, 240],
  "corrected_bbox": [100, 190, 350, 245],
  "reviewer": "user_123"
}
```

For relationship corrections:

```json
{
  "label_id": "label_021",
  "predicted_region_id": "region_087",
  "corrected_region_id": "region_091"
}
```

For OCR corrections:

```json
{
  "field_key": "claimant_name",
  "prediction": "မောင်အောင်အောင",
  "correction": "မောင်အောင်အောင်",
  "confidence": 0.72,
  "crop_path": "corrections/doc123_claimant_name.png"
}
```

Correction data can improve:

- LayoutLM classification
- Form classifier
- Label-to-field relationship model
- Key-name generator
- Field-type predictor
- Printed OCR
- Handwritten OCR
- Validation rules

---

# 30. Suggested Database Design

## 30.1 `form_templates`

```sql
CREATE TABLE form_templates (
    id UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    code VARCHAR(150) NOT NULL,
    version VARCHAR(30) NOT NULL,
    description TEXT,
    department VARCHAR(150),
    page_count INTEGER NOT NULL,
    languages JSONB,
    status VARCHAR(30) DEFAULT 'draft',
    created_by UUID,
    approved_by UUID,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(code, version)
);
```

## 30.2 `template_pages`

```sql
CREATE TABLE template_pages (
    id UUID PRIMARY KEY,
    template_id UUID REFERENCES form_templates(id),
    page_number INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    aspect_ratio NUMERIC,
    original_image_path TEXT,
    processed_image_path TEXT,
    anchor_config JSONB,
    visual_fingerprint JSONB,
    layout_embedding_path TEXT
);
```

## 30.3 `template_fields`

```sql
CREATE TABLE template_fields (
    id UUID PRIMARY KEY,
    template_id UUID REFERENCES form_templates(id),
    page_number INTEGER NOT NULL,
    field_key VARCHAR(150) NOT NULL,
    label_text JSONB,
    field_type VARCHAR(80),
    input_style VARCHAR(50),
    label_bbox JSONB,
    value_bbox JSONB,
    relationship_type VARCHAR(50),
    ocr_config JSONB,
    validation_config JSONB,
    export_config JSONB,
    required BOOLEAN DEFAULT FALSE,
    generation_confidence NUMERIC,
    confidence_threshold NUMERIC DEFAULT 0.80,
    sort_order INTEGER
);
```

## 30.4 `document_jobs`

```sql
CREATE TABLE document_jobs (
    id UUID PRIMARY KEY,
    template_id UUID REFERENCES form_templates(id),
    original_file_path TEXT,
    processed_file_path TEXT,
    quality_score NUMERIC,
    template_match_score NUMERIC,
    alignment_score NUMERIC,
    template_selected_manually BOOLEAN DEFAULT FALSE,
    processing_status VARCHAR(30),
    created_at TIMESTAMP DEFAULT NOW(),
    completed_at TIMESTAMP
);
```

## 30.5 `extracted_fields`

```sql
CREATE TABLE extracted_fields (
    id UUID PRIMARY KEY,
    document_job_id UUID REFERENCES document_jobs(id),
    template_field_id UUID REFERENCES template_fields(id),
    crop_image_path TEXT,
    raw_value TEXT,
    normalized_value TEXT,
    corrected_value TEXT,
    ocr_confidence NUMERIC,
    validation_status VARCHAR(30),
    validation_errors JSONB,
    requires_review BOOLEAN,
    ocr_engine VARCHAR(100),
    model_version VARCHAR(100),
    reviewed_by UUID,
    reviewed_at TIMESTAMP
);
```

## 30.6 `template_corrections`

```sql
CREATE TABLE template_corrections (
    id UUID PRIMARY KEY,
    template_id UUID REFERENCES form_templates(id),
    correction_type VARCHAR(80),
    original_prediction JSONB,
    corrected_value JSONB,
    corrected_by UUID,
    created_at TIMESTAMP DEFAULT NOW()
);
```

---

# 31. Recommended Backend Structure

The first version can be implemented as one modular FastAPI application.

```text
app/
├── api/
│   ├── templates.py
│   ├── template_analysis.py
│   ├── documents.py
│   ├── reviews.py
│   └── exports.py
├── services/
│   ├── image_quality.py
│   ├── preprocessing.py
│   ├── ocr_detection.py
│   ├── layout_object_detection.py
│   ├── layoutlm_inference.py
│   ├── relationship_builder.py
│   ├── field_type_predictor.py
│   ├── key_generator.py
│   ├── template_generator.py
│   ├── template_matcher.py
│   ├── alignment.py
│   ├── field_cropper.py
│   ├── ocr_router.py
│   ├── normalization.py
│   ├── validation.py
│   └── exporter.py
├── models/
│   ├── database.py
│   └── ml_models.py
├── schemas/
├── repositories/
├── workers/
└── tests/
```

Long-running tasks such as template analysis and document OCR should use background workers.

Possible tools:

- Celery
- Redis Queue
- Dramatiq
- FastAPI background tasks for early MVP only

---

# 32. Recommended Technology Stack

| Component | Recommended option |
|---|---|
| Backend | Python and FastAPI |
| Frontend | React |
| Database | PostgreSQL |
| File storage | Local storage for MVP or S3-compatible storage |
| Image processing | OpenCV |
| Printed OCR | PaddleOCR |
| Handwriting OCR | Fine-tuned TrOCR |
| Layout understanding | LayoutLMv3 or multilingual alternative |
| Layout-object detection | OpenCV, PP-Structure, or YOLO |
| Training | PyTorch and Hugging Face Transformers |
| Queue | Redis plus Celery or equivalent |
| Deployment | Docker |
| Annotation | Label Studio or custom annotation UI |
| Monitoring | Application logs, metrics, and model-version tracking |

---

# 33. API Suggestions

## Register a Template

```http
POST /api/templates
```

## Upload Template Files

```http
POST /api/templates/{template_id}/files
```

## Start Automatic Template Analysis

```http
POST /api/templates/{template_id}/analyze
```

## Get Generated Template Draft

```http
GET /api/templates/{template_id}/draft
```

## Submit Template Corrections

```http
PATCH /api/templates/{template_id}/fields/{field_id}
```

## Test Template

```http
POST /api/templates/{template_id}/test
```

## Activate Template

```http
POST /api/templates/{template_id}/activate
```

## Upload Completed Document

```http
POST /api/documents
```

## Get Processing Result

```http
GET /api/documents/{document_id}
```

## Submit Human Corrections

```http
PATCH /api/documents/{document_id}/fields/{field_id}
```

## Export Results

```http
POST /api/documents/{document_id}/export
```

---

# 34. Development Phases

## Phase 1 — Layout Analysis Prototype

Build:

- Form upload
- Image preprocessing
- PaddleOCR integration
- Text and bounding-box extraction
- Basic line and box detection
- LayoutLM inference
- General document-role classification
- Visual result display

Goal:

Demonstrate that the system can detect labels, sections, instructions, and visual field regions.

---

## Phase 2 — Automatic Template Generation

Build:

- Label-to-field relationship rules
- Automatic field-type prediction
- Automatic key-name generation
- Normalized field coordinates
- Template JSON generator
- Template review and correction UI
- Template storage

Goal:

Generate a useful template draft without requiring the user to manually define every field.

---

## Phase 3 — Approved Template OCR Processing

Build:

- Template selection
- Reference-image alignment
- Field cropping
- Printed OCR routing
- Burmese handwriting OCR routing
- Checkbox detection
- Validation engine
- Human review screen
- JSON and CSV export

Goal:

Process completed forms using approved templates.

---

## Phase 4 — Automatic Form Recognition

Build:

- Anchor-text matching
- Visual feature matching
- Form classifier
- Layout similarity
- Confidence-based template selection
- Unknown-form handling

Goal:

Automatically choose the correct stored form template.

---

## Phase 5 — Learning From Corrections

Build:

- Template-correction storage
- OCR-correction storage
- Relationship-correction storage
- Training-data export
- Model retraining pipeline
- Model versioning
- Evaluation dashboard

Goal:

Improve the system as users correct mistakes.

---

## Phase 6 — Flexible Layout Handling

Build:

- Anchor-relative field localization
- Minor template-variation handling
- Relation-extraction model
- Better table understanding
- Multi-page relationship handling
- LayoutLM fallback during completed-form extraction

Goal:

Support forms that change slightly without requiring a completely new template.

---

# 35. Evaluation Metrics

## Layout Analysis

- Field-label precision
- Field-label recall
- Section-header accuracy
- Field-region detection precision
- Field-region detection recall
- Label-to-field relationship accuracy
- Key-generation acceptance rate
- Field-type accuracy

## Template Recognition

- Top-1 template accuracy
- Top-3 template accuracy
- Unknown-template detection rate
- False automatic-selection rate

## OCR

- Character Error Rate
- Word Error Rate
- Field-level exact-match accuracy
- Printed Burmese accuracy
- Handwritten Burmese accuracy
- Numeric-field accuracy

## End-to-End

- Percentage of forms requiring no corrections
- Average corrected fields per form
- Average processing time
- Average review time
- Required-field completeness
- Export success rate

---

# 36. Main Risks and Mitigation

## Risk 1: LayoutLM Has Weak Burmese Tokenization

Mitigation:

- Test multilingual alternatives
- Use OCR-normalized text
- Train with Burmese examples
- Add language-aware features
- Compare against a rule-based baseline

## Risk 2: Blank Input Areas Are Not Detected

Mitigation:

- Use OpenCV geometry detection
- Add object detection
- Use sample completed forms
- Allow user correction
- Train region detector from corrections

## Risk 3: Incorrect Label-to-Field Relationship

Mitigation:

- Use spatial scoring
- Use section boundaries
- Show relationship confidence
- Require review for uncertain fields
- Train a relation model later

## Risk 4: Similar Templates Are Confused

Mitigation:

- Use multiple recognition signals
- Add form codes and anchor texts
- Show candidate templates at medium confidence
- Never automatically select at low confidence

## Risk 5: Handwritten Burmese Accuracy Is Low

Mitigation:

- Fine-tune on cropped fields
- Prioritize short fields
- Use correction storage
- Apply field-specific preprocessing
- Keep human review

## Risk 6: Template Changes Over Time

Mitigation:

- Use strict template versioning
- Detect layout mismatch
- Create new versions
- Keep historical document links

---

# 37. Recommended MVP Scope

The first MVP should include:

- Upload blank forms
- Automatic OCR text detection
- Basic layout-object detection
- LayoutLM-based semantic label classification
- Automatic label-to-field linking using rules
- Automatic key generation
- Automatic template draft
- User correction interface
- Template approval and storage
- Manual template selection for completed forms
- Reference alignment
- Printed and handwritten OCR
- Validation
- Human verification
- JSON and CSV export

The first MVP should not promise perfect understanding of every completely unseen form.

The recommended product statement is:

> The system automatically analyzes a newly uploaded company form, identifies likely labels and input regions, generates a reusable extraction template, and asks the user only to review and correct uncertain or incorrect results.

---

# 38. Final Recommended Architecture

```text
New blank or sample form
        ↓
Quality checking
        ↓
OpenCV preprocessing
        ↓
PaddleOCR text and bounding boxes
        ↓
Line, box, checkbox, and table detection
        ↓
LayoutLM semantic classification
        ↓
Label-to-field relationship builder
        ↓
Field-type and key-name generation
        ↓
Automatic reusable template draft
        ↓
User correction and approval
        ↓
Template registry
        ↓
Automatic or manual template selection
        ↓
Reference alignment
        ↓
Saved field extraction
        ↓
Printed OCR / TrOCR / checkbox / table processing
        ↓
Normalization and validation
        ↓
Human verification
        ↓
JSON / CSV / Excel / Database / API
        ↓
Correction storage and model improvement
```

The core platform consists of:

```text
Template Analysis Engine
+ LayoutLM Semantic Model
+ Visual Region Detector
+ Relationship Builder
+ Automatic Template Generator
+ Template Correction UI
+ Template Registry
+ Template Matcher
+ Alignment Engine
+ OCR Router
+ Validation Engine
+ Human Review
+ Export Connectors
+ Continuous Training Pipeline
```
