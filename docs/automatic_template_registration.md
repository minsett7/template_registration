# Automatic template-registration baseline

This baseline generates a review-required template draft from blank form pages.
It implements the first measurable pipeline from the project plan:

```text
Blank pages
→ Tesseract OCR (English + Burmese)
→ OpenCV input-box, line, checkbox, and radio detection
→ rule-based semantic classification
→ spatial label-to-region relationships
→ key and field-type suggestions
→ schema-valid template draft
```

It is deliberately identified as a rule-based baseline. LayoutLM should be
introduced later and compared against these metrics.

## Run the current vehicle-claim baseline

From `D:\template_registration`:

```powershell
& .\.venv\Scripts\python.exe .\scripts\automatic_template_registration.py
```

This produces:

- `examples\vehicle_damage_claim_auto_draft.json`
- `artifacts\automatic_registration\analysis.json`
- `artifacts\automatic_registration\overlays\page_1_auto_overlay.png`
- `artifacts\automatic_registration\overlays\page_2_auto_overlay.png`

The generated template has `status: review_required`, and every generated field
has `review.status: pending`.

## Compare with reviewed ground truth

```powershell
& .\.venv\Scripts\python.exe .\scripts\evaluate_registration_baseline.py
```

The evaluator matches predicted and reviewed fields using input-region IoU. It
reports region precision/recall, mean IoU, relationship accuracy, field-type
accuracy, semantic-label accuracy, and exact key acceptance.

Outputs:

- `artifacts\automatic_registration\evaluation.json`
- `artifacts\automatic_registration\evaluation.md`
- `artifacts\automatic_registration\comparison_overlays`

## Run on another blank form

Supply its pages in order and use unique output locations and template metadata:

```powershell
& .\.venv\Scripts\python.exe .\scripts\automatic_template_registration.py `
  ".\data\another_form_page_1.png" `
  ".\data\another_form_page_2.png" `
  --template-name "Another Form" `
  --template-code "another_form" `
  --document-class "another_form" `
  --output ".\examples\another_form_auto_draft.json" `
  --artifacts ".\artifacts\another_form_registration"
```

Do not approve a generated draft solely because it passes JSON Schema. Review:

- missing and false-positive fields;
- region boundaries;
- bilingual label text;
- label-to-region relationships;
- contextual business keys;
- field types and OCR routing;
- validation rules.

## Current limitations

- The current benchmark uses the same vehicle-claim form used to tune the
  baseline; it is not a held-out generalization result.
- Tesseract can misread Burmese and mixed-script labels.
- Generic key generation does not fully understand section-specific business
  meaning.
- Tables, photo areas, stamps, and character-box groups need additional visual
  detectors.
- LayoutLM training and inference are not part of this baseline yet.

The correct next validation is to run the generator on a genuinely different
blank form, annotate that form independently, and evaluate without changing the
detector rules first.
