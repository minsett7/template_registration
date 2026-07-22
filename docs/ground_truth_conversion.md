# Converting reviewed Label Studio exports to ground truth

The ground-truth converter separates two sources of truth:

- Label Studio provides reviewed geometry, transcription, translation, and relationships.
- `configs/ground_truth_profiles.json` provides human-approved business keys and field types.

This separation is important because copying automatically guessed keys into the ground truth would make key-accuracy evaluation circular.

## Convert all configured forms

From `D:\template_registration`:

```powershell
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile all
```

Convert one form:

```powershell
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile fire
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile health
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile health_new
```

## Outputs

- `examples/fire_insurance_claim_template.json`
- `examples/health_insurance_claim_template.json`
- `examples/health_insurance_claim_new_template.json`

Each template has a neighboring `*.review.md` file listing every label, key, field type, input-region type, and relationship.

## Required review

Open each `*.review.md` file and verify the business meaning of every key and type. If a value needs changing, edit `configs/ground_truth_profiles.json` and rerun the converter. Do not directly edit generated template JSON because a later conversion would overwrite the change.

The converter fails when:

- a reviewed field relationship has no explicit business mapping;
- a configured mapping is unused;
- output keys are duplicated;
- a Label Studio task has invalid or orphan relationships;
- the result fails `schemas/template.schema.json`.

## Evaluation page images

The evaluator draws normalized comparison boxes over page images. Render the PDF sources as follows:

```powershell
.\.venv\Scripts\python.exe scripts\render_pdf_pages.py data\fire_insurance_claim_form.pdf `
  --output-dir data\evaluation_pages --dpi 144 --prefix fire_insurance_claim

.\.venv\Scripts\python.exe scripts\render_pdf_pages.py "data\health_insurance_claim_form(new).pdf" `
  --output-dir data\evaluation_pages --dpi 144 --prefix health_insurance_claim_new
```

The original health form already has `data/health_insure_page_1.png` and `data/health_insure_page_2.png`.

## Important

Freeze the reviewed templates before regenerating automatic predictions. Ground truth must not be edited to imitate prediction output.
