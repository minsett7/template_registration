# Reproducible multi-form baseline benchmark

## Frozen forms and split

`configs/evaluation_manifest.json` is the benchmark contract. It contains five forms, their page images, annotation sources, ground-truth templates, prediction outputs, form families, development/held-out split, and frozen SHA-256 checksums.

- Development: Vehicle Damage, Fire Insurance, Life Insurance Death Claim
- Held out: Health Insurance Claim and Health Insurance Claim v2
- Both Health versions use the same `health_insurance_claim` family.

The benchmark never invokes the ground-truth converter and never writes to a ground-truth path.

## Generate Death Claim ground truth before freezing

```powershell
.\.venv\Scripts\python.exe scripts\convert_label_studio_ground_truth.py --profile death
```

The generated template is `examples/death_claim_template.json`. Once its checksum is recorded in `configs/evaluation_manifest.json`, do not alter or regenerate it during benchmark execution.

## Generate and validate all five predictions

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name prediction_generation `
  --predictions-only
```

Predictions are written under `artifacts/benchmark_predictions`. A frozen copy for the named run is also placed under `reports/<run_name>/predictions`.

## Run all predictions and the complete benchmark

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name initial_five_form
```

To evaluate already-generated predictions without rerunning OCR:

```powershell
.\.venv\Scripts\python.exe scripts\run_baseline_benchmark.py `
  --run-name initial_five_form `
  --skip-generation
```

Any missing input, checksum mismatch, generator failure, missing prediction, or schema-invalid prediction causes a non-zero exit code.

## Required outputs

Every complete run writes:

```text
reports/<run_name>/summary.json
reports/<run_name>/summary.md
reports/<run_name>/per_form.csv
reports/<run_name>/per_field.csv
reports/<run_name>/unmatched_truth.csv
reports/<run_name>/false_positive_predictions.csv
reports/<run_name>/relationship_errors.csv
reports/<run_name>/key_errors.csv
```

Per-form evaluation JSON, generator logs/artifacts, frozen prediction copies, and diagnostic page overlays are stored beneath the same run directory.

## Metrics

The summary includes:

- per-form metrics;
- micro metrics across all fields;
- macro averages across forms;
- micro and macro metrics grouped by form family;
- development and held-out split metrics.

Matching uses deterministic greedy one-to-one IoU matching. The default threshold is `0.5` and can be overridden with `--iou-threshold`.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover manifest validation, missing files, schema-invalid predictions, aggregate calculations, family grouping, checksum mismatch, and deterministic repeated evaluation.

## Ground-truth changes

If an approved ground truth must intentionally change:

1. change and review it outside a benchmark run;
2. validate it against `schemas/template.schema.json`;
3. calculate its new SHA-256 digest;
4. update only that form's `ground_truth_sha256` in the evaluation manifest;
5. use a new benchmark run name so results remain distinguishable.

Do not automatically refresh checksums during benchmark execution, because that would defeat integrity protection.
