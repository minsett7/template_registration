# New form onboarding

This workflow registers a blank form without changing detector behavior. The evaluation manifest is the dataset source of truth; the Label Studio conversion profile remains the explicit mapping from annotation labels to stable business keys and field types.

Previously, adding a form required separate manual edits to `ground_truth_profiles.json` and `evaluation_manifest.json`, running the converter, calculating and pasting a checksum, then invoking the benchmark. The annotation audit also selected forms through its own static list. The onboarding command now coordinates validation, the reusable audit logic, conversion, checksum freezing, and manifest registration from one configuration. Existing scripts and their direct CLI behavior remain available.

## 1. Collect a blank form

Use an original blank PDF or lossless page images. Render every PDF page at one fixed resolution and keep all pages of one document together. Do not use completed claims as template ground truth. Record whether the form is English, Myanmar, or bilingual.

Before annotation, calculate whether the pages duplicate an existing form. The onboarding command checks byte-identical pages and warns about high perceptual or structural similarity.

## 2. Assign identity and split

- `form_id` identifies one concrete version, for example `property_claim_v2`.
- `form_family` groups versions of the same layout/business form, for example `property_claim`.
- `version` is a numeric version such as `2.0`.
- `development` is available for detector design and tuning.
- `validation` is used for periodic selection checks but should not drive repeated hand-tuning.
- `held_out` is an untouched final generalization test. `held-out` remains accepted as a legacy CLI spelling.

All pages and versions of a family should use one split. A family in both development and held-out is rejected. Prefer assigning new, unrelated families—not merely revised pages of known forms—to held-out.

Copy [the example configuration](../configs/new_forms/example_form.json.example) and save it as `configs/new_forms/<form_id>.json`. `annotation_profile` may name an existing entry in `configs/ground_truth_profiles.json`, or it may contain the complete conversion-profile object inline. The latter keeps a brand-new form's registration inputs in one file. Either form supplies the reviewed business keys and field types needed by the existing converter.

## 3. Annotate and audit

Import all blank pages into one Label Studio project using `configs/label_studio/template_registration.xml`. Annotate semantic labels, input regions, controls, tables, signatures, bilingual translations, and directional relationships. Export full Label Studio JSON, not JSON-MIN.

Run configuration validation and the existing structural annotation audit:

```powershell
python scripts/onboard_form_family.py `
  --config configs/new_forms/<form_id>.json `
  --validate-only
```

The deterministic report is written to `reports/onboarding/<form_id>/onboarding_report.json`. Audit errors should be corrected before freezing. Warnings require review but may describe intentional table structures or an already-inspected held-out form.

## 4. Convert, freeze, and register

After review:

```powershell
python scripts/onboard_form_family.py `
  --config configs/new_forms/<form_id>.json `
  --convert-ground-truth `
  --freeze-checksum `
  --register-manifest
```

This validates source files, audits annotations, converts with `convert_label_studio_ground_truth.py`, checks the template schema and normalized coordinates, calculates SHA-256, and updates `configs/evaluation_manifest.json` in deterministic form-ID order.

A registered frozen ground-truth file cannot be changed through onboarding. Corrections that change its bytes require a new explicit `form_id`, `version`, ground-truth path, and prediction path. Existing checksum entries are never silently replaced.

## 5. Run the unchanged baseline

Onboarding never runs inference unless `--run-baseline` is explicitly supplied. The recommended auditable workflow is to register first and run the benchmark separately:

```powershell
python scripts/run_baseline_benchmark.py `
  --run-name new_layout_baseline_v1 `
  --split validation `
  --candidate-diagnostics
```

For a new held-out snapshot, replace `validation` with `held_out`. To restrict the run, repeat `--form-id <form_id>`. The report records the selected split. Existing `development`, legacy `held-out`, and `all` behavior is preserved.

After people examine a held-out prediction or failure report, set `inspected: true`, retain its `held_out` split, and record `frozen_evaluation_date` and `evaluation_run_name`. Set `used_for_tuning: true` only if its results actually influenced detector choices; such metadata is treated as a held-out safety error.

## 6. Inventory and leakage checks

```powershell
python scripts/report_dataset_inventory.py
```

This writes `reports/dataset_inventory/summary.md`, `forms.csv`, `families.csv`, `split_summary.csv`, `feature_coverage.csv`, and `duplicate_checks.csv`. It reports forms, families, pages, languages, region types, bordered/unbordered fields, and duplicate warnings.

Before claiming generalization, collect at least two untouched held-out families. Good next forms should vary substantially in layout: one dense unbordered-line form, one control-heavy form with radio groups, and one table-heavy form. Avoid treating a cosmetic revision of an existing family as an independent held-out family.
