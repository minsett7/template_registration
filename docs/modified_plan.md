# Multi-Form Template Registration & OCR System
## Detailed Architecture and Implementation Plan

**Project:** Multi-Form Insurance OCR System

**Current Stage:** Rule-based baseline (OpenCV + OCR)

**Future Goal:** AI-powered template registration capable of understanding new company forms with minimal human correction.

---

# 1. Vision

Instead of creating OCR logic for every individual insurance form, the system should automatically understand new blank forms and build reusable templates.

The workflow becomes:

New Blank Form
↓
Automatic Template Registration
↓
Human Review
↓
Template Database
↓
Completed Form OCR
↓
Structured Data

This separates **template understanding** from **value extraction**, making the system scalable to hundreds of form types.

---

# 2. High-Level System Architecture

```
                        TEMPLATE REGISTRATION

               New Blank Form Uploaded
                         │
                         ▼
                Image Preprocessing
                         │
                         ▼
          OCR (Text + Bounding Boxes)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  Object Detection               LayoutLMv3
 (Visual Structure)        (Semantic Understanding)
          │                             │
          └──────────────┬──────────────┘
                         ▼
            Label–Field Relationship Builder
                         │
                         ▼
              Business Key Generator
                         │
                         ▼
               Template JSON Generator
                         │
                         ▼
                  Human Review UI
                         │
                         ▼
                 Template Database

======================================================

                 COMPLETED FORM OCR

               Completed Form Uploaded
                         │
                         ▼
              Template Recognition
                         │
                         ▼
               Load Saved Template
                         │
                         ▼
              Image Registration
                 (Alignment)
                         │
                         ▼
         OCR Only Inside Saved Regions
                         │
                         ▼
                Validation Engine
                         │
                         ▼
         JSON / CSV / Database Export
```

---

# 3. Why Split into Two Systems?

The project should be divided into two completely independent systems.

## System A — Template Registration

Input

```
Blank Form
```

Output

```
Template JSON
```

Purpose

Understand the structure of a new form.

Runs only once for each form design.

---

## System B — Completed Form OCR

Input

```
Completed Form
```

Output

```json
{
    "first_name":"John",
    "policy_number":"ABC123",
    "date":"2026-07-20"
}
```

Purpose

Extract user-entered values using an existing template.

Runs every time a completed form is scanned.

---

# 4. Module Responsibilities

## Module 1 — Image Preprocessing

Purpose

Improve scan quality before analysis.

Tasks

- Deskew
- Denoise
- Contrast enhancement
- Binarization
- Border removal
- Perspective correction
- Resolution normalization

Input

Image

Output

Clean image

---

## Module 2 — OCR Engine

Recommended

- PaddleOCR
- Tesseract (baseline)

Purpose

Recognize printed labels.

Output

```
Text

Bounding Box

Confidence
```

Example

```
Name

bbox:
(100,40,240,62)

confidence:
0.99
```

The OCR engine should **not** attempt to understand relationships or business meaning.

Its responsibility ends after recognizing text and positions.

---

# 5. Visual Region Detection

This is the module that finds all answer areas.

Recommended future model

YOLOv11 or RT-DETR

Baseline

OpenCV

The detector should only detect visual objects.

Example classes

```
INPUT_LINE

TEXT_INPUT_BOX

MULTILINE_BOX

CHECKBOX

RADIO_BUTTON

SIGNATURE_AREA

TABLE

SECTION_CONTAINER
```

It does **not** classify labels or understand text.

It only answers

> "Where is the answer area?"

---

## Why Object Detection?

Current OpenCV rules are based on:

```
height

width

line length

aspect ratio

contours

thresholds
```

These become brittle when:

- DPI changes
- Font changes
- Different insurers
- Different layouts
- Different scanners

A trained detector learns visual patterns instead.

Advantages

- Better generalization
- Less hardcoding
- Easier maintenance
- Better recall
- Better robustness

---

# 6. LayoutLMv3

LayoutLM should **not** detect boxes.

It should understand document semantics.

Input

```
OCR text

Bounding boxes

Document layout
```

Output

```
FIELD_LABEL

SECTION_HEADER

TABLE_HEADER

INSTRUCTION

OPTION_LABEL

TITLE
```

Example

OCR

```
Name
```

LayoutLM

```
FIELD_LABEL
```

OCR

```
Personal Information
```

LayoutLM

```
SECTION_HEADER
```

OCR

```
Please complete all fields.
```

LayoutLM

```
INSTRUCTION
```

LayoutLM is responsible for understanding **meaning**, not geometry.

---

# 7. Relationship Builder

This is one of the most important modules.

Purpose

Connect labels with answer regions.

Example

```
Name
```

↓

```
INPUT_LINE
```

Result

```
Label:

Name

Field:

INPUT_LINE
```

Another example

```
Address
```

↓

```
MULTILINE_BOX
```

This module should consider

- Distance
- Direction
- Alignment
- Section hierarchy
- Reading order
- Tables
- Radio groups
- Checkbox groups

Output

```
Label

↓

Answer Region
```

---

# 8. Business Key Generator

Purpose

Generate stable machine-readable keys.

Example

```
Name
```

↓

```
first_name
```

```
Date of Birth
```

↓

```
date_of_birth
```

```
Policy Number
```

↓

```
policy_number
```

Keys should remain stable even if wording changes slightly.

---

# 9. Template JSON Generator

Produces a schema-valid template.

Example

```json
{
    "label":"Name",
    "key":"first_name",
    "type":"INPUT_LINE",
    "bbox":[...]
}
```

The generator should include

- Pages
- Regions
- Labels
- Keys
- Field types
- Validation rules
- Confidence
- OCR routing

---

# 10. Human Review

The generated template is reviewed.

The reviewer can

- Rename keys
- Correct relationships
- Delete incorrect regions
- Add missing regions
- Modify validation rules

No manual template creation should be required.

Only corrections.

---

# 11. Template Database

Store

- Template JSON
- Template metadata
- Form family
- Version
- Language
- Creation date
- Revision history

---

# 12. Completed Form OCR Pipeline

When a completed form is uploaded

```
Completed Form
```

↓

```
Recognize template
```

↓

```
Load Template
```

↓

```
Align image
```

↓

```
Crop every answer region
```

↓

```
OCR only inside answer regions
```

↓

```
Validation
```

↓

```
Export
```

No LayoutLM is required here because the template already contains the layout.

---

# 13. Development Roadmap

## Phase 1

Current

Rule-based detector

OpenCV

OCR

Benchmark

Ground truth

---

## Phase 2

Collect

15–20 unique blank form families.

Goal

Dataset diversity.

No model training yet.

---

## Phase 3

Train Visual Region Detector

YOLOv11 or RT-DETR

Replace only OpenCV detection.

Everything else remains unchanged.

---

## Phase 4

Train LayoutLMv3

Purpose

Semantic understanding

Not geometry detection.

---

## Phase 5

Relationship Builder

Improve

- label matching
- reading order
- section hierarchy

---

## Phase 6

Business Key Generation

Generate consistent keys.

---

## Phase 7

Completed Form OCR

Implement

- template recognition
- image alignment
- value extraction
- validation
- export

---

# 14. Data Collection Strategy

Current

5 forms

Target

20–30 unique blank forms

Future

100+ forms

Collect variations in

- Company
- DPI
- Typography
- Borders
- Tables
- Radio groups
- Checkbox styles
- Languages
- Scan quality

---

# 15. Long-Term AI Components

| Component | AI Model |
|------------|----------|
| OCR | PaddleOCR |
| Visual Detection | YOLOv11 / RT-DETR |
| Semantic Understanding | LayoutLMv3 |
| Relationship Builder | Rules → Graph Model (future) |
| Business Key Generator | Rules + LLM (future) |

---

# 16. Guiding Design Principles

1. Separate visual detection from semantic understanding.

2. Never use one model to solve every problem.

3. Use OCR only for text recognition.

4. Use object detection only for visual objects.

5. Use LayoutLM only for semantic classification.

6. Keep the pipeline modular so each component can be improved independently.

7. Require human review before a template becomes active.

8. Use completed forms only for value extraction, not template generation.

9. Maintain versioned templates for each form family.

10. Design for scalability to hundreds of different company forms.



# *** IMPROVED ARCHITECTURE ***

```text
Blank Form
      │
      ▼
Image Preprocessing
      │
      ▼
OCR (Text + Bounding Boxes)
      │
      ├──────────────┐
      │              │
      ▼              ▼
Visual Detector   OCR Tokens
(YOLO/RT-DETR)        │
      │               ▼
      │         LayoutLMv3
      │     (Semantic Classification)
      └───────┬──────────────┐
              ▼              ▼
      Relationship Builder   Form Embedding
              │              │
              └──────┬───────┘
                     ▼
          Template JSON Generator
                     ▼
               Human Review
                     ▼
            Template Repository
                     ▼
      Form Recognition & OCR Runtime

```