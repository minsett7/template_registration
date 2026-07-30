# PP-DocLayoutV3 Dataset Workspace

This workspace prepares whole-page form-region data for PP-DocLayoutV3.
Original project files remain in their current locations and are referenced by
`configs/pp_doclayout_v3/dataset_registry.v1.json`.

## Directory order

```text
data/pp_doclayout_v3/
|-- 00_frozen_sources/
|-- 01_rendered_pages/
|-- 02_annotation_exports/
|   |-- in_progress/
|   `-- approved/
|-- 03_synthetic/
|   |-- originals/
|   `-- augmented/
|-- 04_split_manifests/
|-- 05_paddlex_exports/
|   `-- v1/
|       |-- images/
|       |-- images_mask/
|       `-- annotations/
|-- 06_review_overlays/
|-- 07_reports/
`-- 08_colab_packages/
```

## Folder responsibilities

- `00_frozen_sources`: reviewed copies of accepted source PDFs or original page
  images. Files here become immutable after their hashes are recorded.
- `01_rendered_pages`: standardized whole-page images rendered from frozen
  sources.
- `02_annotation_exports`: raw and approved Label Studio exports.
- `03_synthetic`: generated whole pages and their geometry-preserving
  augmentations.
- `04_split_manifests`: explicit family-level train, validation, and test
  assignments.
- `05_paddlex_exports`: generated COCO instance-segmentation datasets. These
  are disposable exports, not annotation sources of truth.
- `06_review_overlays`: rendered annotation and prediction overlays.
- `07_reports`: inventory, class-balance, validation, leakage, and checksum
  reports.
- `08_colab_packages`: self-contained, versioned dataset folders that can be
  zipped and uploaded to Colab without reorganizing files.

## Current stage

Dataset v1 contains eight annotated form versions from seven independent form
families. Community Accident is deferred to a later dataset version. The
thirteen accepted pages have been converted, split by form family, and
validated:

- training: 7 pages;
- validation: 2 Fire Insurance pages;
- test: 4 Health Insurance v1/v2 pages.

The full Dataset v1 assembly is complete. Procedural and geometry-aware
derivatives occur only in training; validation and test remain real-only.

## Dataset v1 real-page conversion

The validated Label Studio exports are converted to PP-DocLayoutV3 COCO with:

```powershell
python scripts\convert_label_studio_to_pp_doclayout_v3.py
```

The converter reads the frozen Dataset v1 scope, class map, registry, and
family-level split manifest. It writes standardized full-page images,
`images_mask` copies, and:

```text
05_paddlex_exports/v1/annotations/
|-- instance_train.json
|-- instance_val.json
`-- instance_test.json
```

Use `--overwrite` only when intentionally rebuilding converter-owned outputs
after changing a frozen input or conversion rule.

The planned training-only augmentation and procedural generation mix is
documented in `SYNTHETIC_DATA_PLAN_V1.md`.

## Procedural synthetic smoke test

Generate a small review set:

```powershell
python synthetic_form_generator\generate_pp_doclayout_v3_dataset.py `
  --output tmp\pp_doclayout_synthetic_smoke `
  --count 15 `
  --overwrite

python synthetic_form_generator\validate_coco.py `
  tmp\pp_doclayout_synthetic_smoke\annotations\instance_procedural.json

python synthetic_form_generator\visualize_annotations.py `
  tmp\pp_doclayout_synthetic_smoke\annotations\instance_procedural.json `
  --images tmp\pp_doclayout_synthetic_smoke\images `
  --output tmp\pp_doclayout_synthetic_smoke\overlays
```

## Current Colab-ready baseline

`08_colab_packages/pp_doclayout_v3_baseline_507_v1` contains:

- 507 training pages: 7 validated real pages and 500 procedural pages;
- 2 untouched real validation pages;
- 4 untouched real test pages;
- 20,124 annotations across all splits;
- matching `images` and `images_mask` folders;
- a package manifest containing class counts and SHA-256 checksums.

The package is the baseline before adding geometry-aware variants of the seven
real training pages.

## Final Colab-ready Dataset v1

`08_colab_packages/pp_doclayout_v3_final_647_v1` contains:

- 647 training pages:
  - 7 validated real pages;
  - 500 deterministic procedural pages;
  - 140 geometry-aware real-page variants;
- 2 untouched real validation pages;
- 4 untouched real test pages;
- 40,144 annotations across all splits;
- 653 verified image/mask pairs;
- no filename or form-family leakage across splits.

The package is approximately 402 MiB uncompressed. Its
`package_manifest.json` records split counts, class counts, provenance, and
SHA-256 hashes for every image/mask pair.

## Colab training notebook

`colab/PP_DocLayoutV3_FineTuning_T4.ipynb` provides the complete T4 workflow:

- dataset ZIP extraction and SHA-256 verification;
- pinned PaddlePaddle/PaddleX installation;
- official PaddleX `check_dataset`;
- guarded smoke and full training profiles;
- checkpoint resume support;
- validation and untouched Health test evaluation;
- inference overlay generation;
- compact release-model packaging.
