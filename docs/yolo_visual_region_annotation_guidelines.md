# YOLO Visual-Region Annotation Guidelines

## Purpose

This guide defines the annotation subset used to train a YOLO visual-region
detector. The detector answers **where a visual input control is**. It does not
read text, assign business keys, or link a label to a control.

The reviewed Label Studio export remains the source of truth. The YOLO dataset
is a generated, disposable export of its visual-region rectangles.

## First training taxonomy

Use these seven classes for the first model:

| Class | Annotate | Do not include |
|---|---|---|
| `INPUT_LINE` | The complete horizontal writable line | Its printed label or nearby punctuation |
| `TEXT_INPUT_BOX` | One bordered single-value box | The label or handwriting-only area |
| `MULTILINE_BOX` | One bordered area intended for multiple lines | Individual lines inside it |
| `CHECKBOX` | One square/rectangular independent control | The option label or an enclosing group |
| `RADIO_BUTTON` | One circular mutually-exclusive control | The option label or enclosing group |
| `TABLE` | The outer boundary of one real table/grid | Decorative two-column page layout |
| `SIGNATURE_AREA` | The usable signing area/line | The `Signature` label itself |

Do not train `CHECKBOX_GROUP`, `RADIO_GROUP`, or `TABLE_CELL` in the first
YOLO model. They overlap their children and make a small detection dataset less
consistent. Build groups after detection using geometry; extract table cells
with the table-structure stage.

## Rules

1. Prefer blank forms for template-registration annotations. Completed forms
   may be used when writing does not conceal the permanent control boundary.
2. Draw a tight box around the permanent printed control, not around a
   user-entered value.
3. Use exactly one class per rectangle. A checkbox is never a radio button.
4. Include the full visible border/line; do not add surrounding whitespace.
5. Do not annotate logos, icons, page borders, section decorations, or printed
   labels as visual regions.
6. Mark an ambiguous item for review rather than guessing.
7. Keep `TABLE` as one outer box. Annotate `TABLE_CELL` in Label Studio only
   when table-cell extraction is needed; it is excluded from the first YOLO
   export.

## Review checklist

- [ ] Each box has the correct visual class and excludes printed text labels.
- [ ] A completed form uses the blank control geometry, not a handwriting box.
- [ ] Every object lies fully inside its page.
- [ ] The page and form family are recorded correctly.
- [ ] The Label Studio task is marked reviewed/approved before export.
- [ ] A new form family has not been added to a frozen test set by accident.

## Dataset split rule

Split by **form family**, never by individual page. Pages, scans, or completed
instances of the same template belong to one split only. Keep unseen form
families in the test split. Do not use frozen held-out forms for training.

## YOLO export

Run `scripts/export_yolo_visual_regions.py` after review. It exports only the
seven classes above into `class x_center y_center width height` text labels
with coordinates normalized to 0–1. Semantic text labels, relations, and
transcriptions remain in Label Studio/template JSON and are intentionally not
included in YOLO labels.
