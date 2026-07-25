# YOLO Visual-Region Training Plan

## Decision

Pause new baseline feature development while building a YOLO data-export and
training pilot. Do not delete or change the baseline: it is the benchmark and
low-confidence fallback until a detector proves better on unseen form families.

## Scope

The first detector finds seven visual classes: `INPUT_LINE`,
`TEXT_INPUT_BOX`, `MULTILINE_BOX`, `CHECKBOX`, `RADIO_BUTTON`, `TABLE`, and
`SIGNATURE_AREA`. It does not replace OCR, LayoutLM, label-to-field matching,
or table-cell extraction.

## Data plan

1. Finish review of the current forms in Label Studio.
2. Export visual-only labels with `scripts/export_yolo_visual_regions.py`.
3. Use whole form families for `train`, `val`, and `test` splits.
4. Begin with a pilot to validate the export and integration, not to claim
   generalization. Four families/eight pages are too few for a robust detector.
5. Collect 15–30 distinct blank form families before relying on the detector.
   Include different printers, DPIs, table styles, checkbox/radio styles, and
   scan quality. Augmentation helps robustness but does not create new layouts.
6. Keep a frozen unseen-family test set. Never retrain on it; create another
   held-out set when it becomes necessary to inspect or correct its labels.

## Export commands

The default mapping is `development -> train` and `held_out -> test`. Choose
whole families explicitly when you are ready to create validation data:

```powershell
.\.venv\Scripts\python.exe scripts\export_yolo_visual_regions.py `
  --train-form-id vehicle_damage_claim `
  --train-form-id fire_insurance_claim `
  --val-form-id life_insurance_death_claim `
  --test-form-id health_insurance_claim `
  --test-form-id health_insurance_claim_v2
```

The export is written to `data/yolo_visual_regions` by default. Review its
`export_report.json` before training, particularly skipped regions and counts
by class and split.

## Pilot training

Install Ultralytics in the project environment, then start with pretrained
weights rather than training from scratch:

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics

.\.venv\Scripts\yolo.exe detect train `
  model=yolo11n.pt `
  data=data\yolo_visual_regions\dataset.yaml `
  epochs=100 `
  imgsz=1280 `
  batch=4 `
  project=artifacts\yolo `
  name=visual_regions_v1
```

Or use the project wrapper, which validates the class order and confirms that
both training and validation images exist before starting:

```powershell
.\.venv\Scripts\python.exe scripts\train_yolo_visual_regions.py `
  --epochs 100 `
  --imgsz 1280 `
  --batch 4 `
  --evaluate-test
```

`imgsz=1280` is a sensible starting point for thin lines and small checkboxes.
Adjust batch size for GPU memory. Start with `yolo11n`; evaluate a larger model
only after the labels and split are trustworthy.

## Evaluation and promotion

Evaluate by class on the frozen test families. Track recall for `INPUT_LINE`,
`CHECKBOX`, and `RADIO_BUTTON`, plus precision/recall for `TABLE`. Save visual
overlays for false positives and missed regions. Compare the model with the
existing OpenCV baseline on the same pages.

Deploy a model only when it improves the agreed unseen-family metrics and does
not create an unacceptable regression for small controls. Keep the baseline
available for low-confidence detections.

## Continuous improvement

After a reviewer approves a template, retain its reviewed Label Studio export,
approved template JSON, source image hashes, reviewer/version metadata, and
model version used for the draft. Re-export approved visual rectangles in
batches and retrain offline. Promote only after the fixed evaluation process
passes; never automatically replace production weights from a single review.
