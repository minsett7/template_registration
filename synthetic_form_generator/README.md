# Synthetic Burmese Insurance Form Generator

This generator creates full-page blank insurance forms and automatically writes two annotation outputs:

- `annotations/instances_all.json`: COCO instance-segmentation annotations for PP-DocLayoutV3.
- `annotations/semantic_ground_truth.json`: bilingual label, semantic-class, and label-to-region relationship ground truth for the later template-registration modules.

It uses the visual and semantic classes defined in `annotation_guidelines.md`.

## What is generated

Each synthetic page belongs to one of four distinct layout families: classic claim form, two-column card form, checklist-first form, or table-heavy assessment form. Within each family it also varies styles, field ordering, borders, and scan appearance.

Each synthetic page contains a different combination and styling of:

- `INPUT_LINE`, `TEXT_INPUT_BOX`, `MULTILINE_BOX`, and `SIGNATURE_AREA`
- `CHECKBOX` and `RADIO_BUTTON`
- optional `TABLE` and `TABLE_CELL` regions
- English and Burmese labels
- semantic labels such as `FIELD_LABEL`, `SECTION_HEADER`, `CHECKBOX_LABEL`, `RADIO_LABEL`, `SIGNATURE_LABEL`, and `TABLE_HEADER`
- relationships including `RIGHT_OF`, `BELOW`, `CHECKBOX_BEFORE`, `RADIO_BEFORE`, `GROUP_BELOW`, `TABLE_BELOW`, and `SIGNATURE_BELOW`

The pipeline creates whole pages, not cropped controls. No manual annotation is required for generated pages.

## Run it

The generator needs Python 3.10+ and Pillow.

```powershell
python generate_dataset.py --output generated_dataset --count 300
```

For a quick test:

```powershell
python generate_dataset.py --output generated_dataset --count 10
```

On Windows, the script automatically uses `C:\Windows\Fonts\mmrtext.ttf` when it is available. To use a different Myanmar-capable font:

```powershell
python generate_dataset.py --output generated_dataset --count 300 --font-path "D:\fonts\MyMyanmarFont.ttf"
```

## Output layout

```text
generated_dataset/
├── images/
│   ├── synthetic_00001.png
│   └── ...
├── annotations/
│   ├── instances_all.json
│   └── semantic_ground_truth.json
└── manifest.json
```

## Use with PP-DocLayoutV3

Use `instances_all.json` as the source COCO dataset. Before model training, make a group-based split into train, validation, and test sets. Do not put visual variants of one layout into different splits.

Validate the generated COCO file:

```powershell
python validate_coco.py generated_dataset\annotations\instances_all.json
```

Create deterministic splits:

```powershell
python split_coco_dataset.py generated_dataset\annotations\instances_all.json --output generated_dataset\splits
```

Render visual bounding-box previews:

```powershell
python visualize_annotations.py generated_dataset\annotations\instances_all.json --output generated_dataset\visualizations --limit 10
```

Use `--polygons` to render segmentation contours, or `--image-id 2` to render one specific page.

## Augment a dataset

Create realistic scan-like copies while automatically keeping boxes and segmentation polygons aligned:

```powershell
python augment_dataset.py generated_dataset\annotations\instances_all.json --output augmented_dataset --copies 3
```

The pipeline applies a small rotation, brightness and contrast changes, shadows, blur, pixel noise, and JPEG compression. It writes `annotations/instances_augmented.json` and an `augmentation_manifest.json` that records the settings for every generated copy.

Do not distribute augmented copies of one source layout across training, validation, and test sets. They share a `group_id` so the splitter can keep them together.

For manually annotated real two-page forms, add the same `group_id` value to both page records before running the splitter. This prevents one page from entering training and the other page from entering validation or test.

The generated PNG files remain in `images/`; the three split JSON files only select the appropriate image IDs.

Recommended starting mix:

```text
10 manually annotated real pages
+ 200–300 generated synthetic pages
+ later, real scan/photo augmentations
```

The synthetic data is for bootstrapping visual-region detection. The real forms remain the source of truth for whether the model generalizes to Burmese insurance documents.

## Important limits

- The script intentionally does not generate completed forms or customer data.
- It does not replace review of real annotations.
- It does not train PP-DocLayoutV3 by itself; it produces the image and annotation data required for training.
