# Dataset v1 synthetic training-data plan

Synthetic and augmented pages are training-only derivatives. The frozen Fire
validation pages and Health test pages remain unchanged.

## Target size

The first full training set will contain approximately 650 pages:

| Source | Pages | Purpose |
|---|---:|---|
| Original validated training pages | 7 | Ground-truth anchors |
| Geometry-aware variants of real training pages | 140 | Scan and capture robustness |
| Procedurally generated form pages | 500 | Layout and class diversity |
| **Total training pages** | **647** | Initial full fine-tuning dataset |

The generator will accept configurable counts, so later experiments can expand
the procedural portion toward 850 pages without changing validation or test.

## Real-page augmentation

Create 20 variants of each of the seven training pages. Every geometric
transformation must also transform boxes and polygons.

Allowed transformations:

- rotation up to approximately 2 degrees;
- small perspective and scale changes with white page padding;
- brightness, contrast, shadow, blur, pixel noise, and JPEG artifacts;
- mild line fading and uneven illumination;
- resolution changes followed by restoration to the standard output size.

The operation must preserve every category and consecutive `read_order`.
Validation and test pages are never augmented.

## Procedural generation

Generate complete blank forms directly from code. Drawing operations create the
COCO boxes and polygons at the same time, so generated pages require no manual
box annotation.

The generator must vary structure, not only appearance:

- single-column, two-column, checklist-first, table-heavy, and mixed layouts;
- section count, section order, column count, and spacing;
- field-label lengths and English/Burmese placement;
- input-line lengths and input-box sizes;
- checkbox and radio-button counts and arrangements;
- table row counts, column counts, and column widths;
- signature and stamp placement;
- borders, heading styles, fonts, colors, and page density.

All output categories must use
`configs/pp_doclayout_v3/class_map.v1.json`. Semantic text regions such as
`form_title`, `section_header`, `field_label`, `instruction`, and
`table_header` must be written directly into the PP-DocLayoutV3 COCO file, not
only into a separate semantic file.

## Rare-class targets

The real training split contains only four tables, six signature areas, and
four stamp areas. Procedural generation should produce at least:

| Class | Minimum additional instances |
|---|---:|
| `table` | 150 |
| `signature_area` | 250 |
| `stamp_area` | 100 |

The generator should report the final per-class distribution and fail if a
configured minimum is not reached.

## Dataset assembly

1. Generate augmented real training pages.
2. Generate procedural form pages.
3. Validate each source COCO file independently.
4. Merge original, augmented, and procedural training records with new IDs.
5. Copy every training image into both `images` and `images_mask`.
6. Preserve the existing `instance_val.json` and `instance_test.json`.
7. Validate IDs, bounds, polygons, category IDs, class counts, and consecutive
   reading order.
8. Render a deterministic review sample containing every layout family and
   every rare class.

All eight assembly steps are complete in
`data/pp_doclayout_v3/08_colab_packages/pp_doclayout_v3_final_647_v1`.

## Real-page augmentation status

`scripts/augment_pp_doclayout_v3_real_training.py` generated 20 variants of
each of the seven real training pages:

- 140 augmented pages;
- 20,020 transformed annotations;
- all source class counts preserved exactly at 20 times their original count;
- recorded homography per page;
- byte-identical `images` and `images_mask` copies;
- deterministic page seeds and appearance settings.

The augmenter changes only training data. Fire validation and Health test
pages are never passed through it.

## Procedural generator status

`synthetic_form_generator/generate_pp_doclayout_v3_dataset.py` now implements
the production procedural export:

- uses the frozen 13-class map;
- includes visual widgets and semantic label regions in one COCO file;
- normalizes pages to the Dataset v1 width;
- draws valid Unicode Myanmar strings with a Myanmar-capable font;
- creates five layout archetypes and reports per-class counts;
- supports configured rare-class minimums;
- creates byte-identical `images_mask` copies;
- emits a deterministic manifest with page seeds and group IDs.

Run a small review batch before the full generation:

```powershell
python synthetic_form_generator\generate_pp_doclayout_v3_dataset.py `
  --output tmp\pp_doclayout_synthetic_smoke `
  --count 15 `
  --overwrite
```

After reviewing the smoke-test overlays, generate the planned 500 training-only
pages:

```powershell
python synthetic_form_generator\generate_pp_doclayout_v3_dataset.py `
  --count 500 `
  --minimum-class-count table=150 `
  --minimum-class-count signature_area=250 `
  --minimum-class-count stamp_area=100
```

This output is not merged into validation or test.
