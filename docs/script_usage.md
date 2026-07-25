# Script Usage

This project is a Python script-based workflow for template registration, Label Studio annotation conversion, dataset onboarding, and benchmark evaluation.

Run commands from the repo root:

```powershell
cd D:\template_registration
```

Use the project virtual environment when running scripts:

```powershell
.\.venv\Scripts\python.exe <script> --help
```

The plain `python` command may not have project dependencies installed. For example, `automatic_template_registration.py` needs packages such as `pytesseract`, so prefer `.\.venv\Scripts\python.exe`.

## Quick Reference

Show help for any script:

```powershell
.\.venv\Scripts\python.exe scripts\<script_name>.py --help
```

Run all tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Generate the full baseline benchmark:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py --run-name my_run_name
```

Generate predictions only:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py --run-name prediction_generation --predictions-only
```

Evaluate existing predictions without regenerating them:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py --run-name my_run_name --skip-generation
```

Create a template draft from blank form images:

```powershell
.\.venv\Scripts\python.exe scripts\automatic_template_registration.py `
  "data\my_form_page_1.png" `
  "data\my_form_page_2.png" `
  --template-name "My Form" `
  --template-code "my_form" `
  --document-class "my_form" `
  --output "examples\my_form_auto_draft.json" `
  --artifacts "artifacts\my_form_registration"
```

## Common Workflow: Add A New Form

### 1. Render PDF pages, if needed

If your blank form starts as a PDF, render it to page images:

```powershell
.\.venv\Scripts\python.exe scripts\render_pdf_pages.py `
  "data\source_forms\my_form.pdf" `
  --output-dir "data\evaluation_pages" `
  --prefix "my_form" `
  --dpi 300
```

This creates image files in the output directory. Use a stable DPI and keep all pages for one form together.

### 2. Prepare a new-form config

Copy the example config:

```powershell
Copy-Item configs\new_forms\example_form.json.example configs\new_forms\my_form.json
```

Edit `configs\new_forms\my_form.json` and set:

- `form_id`
- `form_family`
- `version`
- `split`
- `display_name`
- `page_images`
- `annotation_source`
- `ground_truth_template`
- `predicted_template_output`
- `number_of_pages`
- `languages`
- `annotation_profile`

Use `development` for detector work, `validation` for periodic checks, and `held_out` for untouched final evaluation.

### 3. Annotate in Label Studio

Use:

```text
configs\label_studio\template_registration.xml
```

Export full Label Studio JSON, not JSON-MIN.

### 4. Validate the config and annotations

```powershell
.\.venv\Scripts\python.exe scripts\onboard_form_family.py `
  --config configs\new_forms\my_form.json `
  --validate-only
```

The onboarding report is written under:

```text
reports\onboarding\<form_id>\onboarding_report.json
```

Fix audit errors before freezing. Review warnings before continuing.

### 5. Convert, freeze checksum, and register

```powershell
.\.venv\Scripts\python.exe scripts\onboard_form_family.py `
  --config configs\new_forms\my_form.json `
  --convert-ground-truth `
  --freeze-checksum `
  --register-manifest
```

This validates files, audits annotations, converts the Label Studio export to a template JSON, calculates SHA-256, and updates `configs\evaluation_manifest.json`.

Do not silently replace frozen ground-truth files. If approved ground truth changes after freezing, use a new version or update the checksum intentionally and keep the benchmark run names distinct.

### 6. Run a benchmark for the new form

Run one form:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name my_form_baseline_v1 `
  --form-id my_form `
  --candidate-diagnostics
```

Run a split:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name validation_baseline_v1 `
  --split validation `
  --candidate-diagnostics
```

Available splits are:

```text
all
development
validation
held_out
held-out
```

## Main Scripts

### `scripts\automatic_template_registration.py`

Creates a rule-based template draft from blank form images.

Default vehicle-claim run:

```powershell
.\.venv\Scripts\python.exe scripts\automatic_template_registration.py
```

Custom form:

```powershell
.\.venv\Scripts\python.exe scripts\automatic_template_registration.py `
  "data\my_form_page_1.png" `
  "data\my_form_page_2.png" `
  --template-name "My Form" `
  --template-code "my_form" `
  --document-class "my_form" `
  --version "1.0" `
  --languages "eng+mya" `
  --output "examples\my_form_auto_draft.json" `
  --artifacts "artifacts\my_form_registration" `
  --candidate-diagnostics
```

Useful options:

- `--output`: generated template JSON path
- `--artifacts`: analysis, overlays, and diagnostic output directory
- `--schema`: template schema path
- `--template-name`: display name in the output template
- `--template-code`: stable template code
- `--document-class`: document class value
- `--version`: template version
- `--languages`: OCR language string
- `--min-ocr-confidence`: filter low-confidence OCR words
- `--tesseract-cmd`: explicit Tesseract executable path
- `--candidate-diagnostics`: save per-page candidate-stage JSON and overlays

### `scripts\evaluate_registration_baseline.py`

Compares a generated template against reviewed ground truth.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_registration_baseline.py `
  --prediction "examples\my_form_auto_draft.json" `
  --ground-truth "examples\my_form_template.json" `
  --output "artifacts\my_form_registration\evaluation.json" `
  --markdown "artifacts\my_form_registration\evaluation.md" `
  --data-dir "data" `
  --iou-threshold 0.5
```

### `scripts\run_baseline_benchmark.py`

Runs the reproducible benchmark from `configs\evaluation_manifest.json`.

Complete run:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py --run-name initial_run
```

Generate predictions only:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name prediction_generation `
  --predictions-only
```

Evaluate existing predictions:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name evaluation_only `
  --skip-generation
```

Restrict by split or form:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name held_out_run `
  --split held_out
```

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name one_form_run `
  --form-id vehicle_damage_claim
```

Common outputs:

```text
reports\<run_name>\summary.json
reports\<run_name>\summary.md
reports\<run_name>\per_form.csv
reports\<run_name>\per_field.csv
reports\<run_name>\unmatched_truth.csv
reports\<run_name>\false_positive_predictions.csv
reports\<run_name>\relationship_errors.csv
reports\<run_name>\key_errors.csv
reports\<run_name>\predictions\
```

### `scripts\onboard_form_family.py`

Validates, converts, freezes, and registers a new form-family configuration.

Validate only:

```powershell
.\.venv\Scripts\python.exe scripts\onboard_form_family.py `
  --config configs\new_forms\my_form.json `
  --validate-only
```

Full registration:

```powershell
.\.venv\Scripts\python.exe scripts\onboard_form_family.py `
  --config configs\new_forms\my_form.json `
  --convert-ground-truth `
  --freeze-checksum `
  --register-manifest
```

Run unchanged inference after registration only when you explicitly want it:

```powershell
.\.venv\Scripts\python.exe scripts\onboard_form_family.py `
  --config configs\new_forms\my_form.json `
  --convert-ground-truth `
  --freeze-checksum `
  --register-manifest `
  --run-baseline `
  --candidate-diagnostics
```

### `scripts\convert_label_studio_ground_truth.py`

Converts reviewed Label Studio exports into schema-valid ground-truth templates.

Convert one known profile:

```powershell
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile fire
```

Convert all configured profiles:

```powershell
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile all
```

Available built-in profile names:

```text
fire
health
health_new
death
all
```

The profile mappings live in:

```text
configs\ground_truth_profiles.json
```

### `scripts\convert_vehicle_claim_annotations.py`

Converts the original reviewed vehicle-claim Label Studio pilot export.

```powershell
.\.venv\Scripts\python.exe scripts\convert_vehicle_claim_annotations.py `
  --input "data\annotations\vehicle_damage_claim_label_studio.json" `
  --output "examples\vehicle_damage_claim_template.json"
```

### `scripts\render_pdf_pages.py`

Renders a PDF into page images.

```powershell
.\.venv\Scripts\python.exe scripts\render_pdf_pages.py `
  "data\source_forms\my_form.pdf" `
  --output-dir "data\evaluation_pages" `
  --prefix "my_form" `
  --dpi 300
```

### `scripts\generate_tesseract_prelabels.py`

Creates Label Studio OCR prediction tasks with Tesseract.

```powershell
.\.venv\Scripts\python.exe scripts\generate_tesseract_prelabels.py `
  "data\evaluation_pages\my_form_page_1.png" `
  "data\evaluation_pages\my_form_page_2.png" `
  --output "artifacts\prelabels\my_form_tasks.json" `
  --raw-output "artifacts\prelabels\my_form_words.json" `
  --languages "eng+mya" `
  --psm 6 `
  --min-confidence 40
```

Use `--document-root` and `--storage-directory` when preparing local-file tasks for Label Studio.

### `scripts\audit_label_studio_annotations.py`

Audits configured annotation exports.

```powershell
.\.venv\Scripts\python.exe scripts\audit_label_studio_annotations.py `
  --annotations-dir "data\annotations" `
  --output-dir "reports\annotation_audit"
```

### `scripts\report_dataset_inventory.py`

Generates deterministic dataset inventory reports from the evaluation manifest.

```powershell
.\.venv\Scripts\python.exe scripts\report_dataset_inventory.py
```

Custom paths:

```powershell
.\.venv\Scripts\python.exe scripts\report_dataset_inventory.py `
  --manifest "configs\evaluation_manifest.json" `
  --output-dir "reports\dataset_inventory"
```

Typical outputs:

```text
reports\dataset_inventory\summary.md
reports\dataset_inventory\forms.csv
reports\dataset_inventory\families.csv
reports\dataset_inventory\split_summary.csv
reports\dataset_inventory\feature_coverage.csv
reports\dataset_inventory\duplicate_checks.csv
```

### `scripts\test_template_geometry.py`

Aligns completed claim pages and tests template regions.

```powershell
.\.venv\Scripts\python.exe scripts\test_template_geometry.py `
  --template "examples\vehicle_damage_claim_template.json" `
  --data-dir "data" `
  --output "artifacts\template_geometry" `
  --completed-pattern "completed_claim_page_{page}.png"
```

To skip preliminary OCR:

```powershell
.\.venv\Scripts\python.exe scripts\test_template_geometry.py `
  --template "examples\vehicle_damage_claim_template.json" `
  --skip-ocr
```

## Diagnostic And Analysis Scripts

These are usually used after benchmark runs to investigate detector behavior.

### `scripts\detector_change_report.py`

Compares detector runs and summarizes diagnostics.

```powershell
.\.venv\Scripts\python.exe scripts\detector_change_report.py `
  --before "reports\before_run" `
  --after "reports\after_run" `
  --repeat "reports\after_repeat_run"
```

### `scripts\analyze_held_out_health.py`

Analyzes frozen Health held-out benchmark output without running inference.

```powershell
.\.venv\Scripts\python.exe scripts\analyze_held_out_health.py `
  --run-dir "reports\held_out_health_run" `
  --development-run "reports\development_run" `
  --manifest "configs\evaluation_manifest.json" `
  --output-dir "reports\held_out_health_analysis"
```

### `scripts\analyze_residual_geometry.py`

Traces geometry false negatives through diagnostic stages.

```powershell
.\.venv\Scripts\python.exe scripts\analyze_residual_geometry.py `
  --run-dir "reports\development_run" `
  --split development `
  --form-id vehicle_damage_claim `
  --output-dir "reports\residual_geometry"
```

Repeat `--form-id` to analyze multiple forms.

### `scripts\analyze_missed_checkboxes.py`

Diagnoses checkbox false negatives from baseline and diagnostic reports.

```powershell
.\.venv\Scripts\python.exe scripts\analyze_missed_checkboxes.py `
  --baseline-report "reports\my_run\summary.json" `
  --diagnostic-report "reports\my_run\diagnostics\page_1_candidates.json" `
  --form-id vehicle_damage_claim `
  --image "data\Vehicle Damage Claim Form - Page(1).png" `
  --output "reports\my_run\missed_checkboxes.md"
```

### `scripts\analyze_life_checkbox_recovery.py`

Compares checkbox candidates before and after control-shape arbitration.

```powershell
.\.venv\Scripts\python.exe scripts\analyze_life_checkbox_recovery.py `
  --before "reports\before_run" `
  --after "reports\after_run" `
  --output "reports\life_checkbox_recovery.md" `
  --image "data\life_insurance_claim_form_rendered\life_insurance_claim_form_page_1.png"
```

### `scripts\analyze_fire_input_line_false_positives.py`

Creates the audited Fire `INPUT_LINE` false-positive report.

```powershell
.\.venv\Scripts\python.exe scripts\analyze_fire_input_line_false_positives.py `
  --before "reports\before_run" `
  --after "reports\after_run" `
  --output "reports\fire_input_line_false_positives.md"
```

## Files You Will Touch Most Often

```text
configs\evaluation_manifest.json
configs\ground_truth_profiles.json
configs\new_forms\<form_id>.json
configs\label_studio\template_registration.xml
examples\<form_id>_template.json
examples\<form_id>_auto_draft.json
reports\<run_name>\
artifacts\benchmark_predictions\
```

## Practical Rules

- Always run scripts from `D:\template_registration`.
- Prefer `.\.venv\Scripts\python.exe` over plain `python`.
- Use `--help` before running an unfamiliar script.
- Use unique `--run-name` values so reports do not overwrite or confuse past results.
- Do not tune detectors using `held_out` results.
- Do not regenerate frozen ground truth inside benchmark runs.
- Keep Label Studio exports as full JSON, not JSON-MIN.
- Add `--candidate-diagnostics` when you expect to debug detection failures later.
- Check `reports\<run_name>\summary.md` first after a benchmark run.

## Troubleshooting

If a script cannot import a package, make sure you used:

```powershell
.\.venv\Scripts\python.exe
```

If Tesseract is not found, pass its executable explicitly:

```powershell
--tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

If a benchmark fails with a checksum mismatch, inspect the ground-truth template and `configs\evaluation_manifest.json`. A frozen ground-truth file changed, or the manifest checksum is stale.

If onboarding refuses to register a form, read:

```text
reports\onboarding\<form_id>\onboarding_report.json
```

Fix audit errors first, then rerun validation.
