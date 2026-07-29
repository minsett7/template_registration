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
`-- 07_reports/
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

## Current stage

Source inventory and quality control are complete. Nine form versions are
frozen. Fourteen pages are selected for the dataset, while the sparse overflow
page 2 of Community Accident and page 2 of Travel Delay are explicitly
excluded.

The next step is standardized whole-page rendering. Rendering must honor the
registry's `selected_pages` values.
