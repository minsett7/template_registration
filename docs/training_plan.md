You are partly right, but fine-tuning is not necessarily “surface learning.” Fine-tuning can update the entire deep network.

| Approach | What happens | Suitable here? |
|---|---|---|
| Training from scratch | All weights start randomly | No—requires thousands of diverse pages |
| Head-only tuning | Backbone is frozen; only final layers learn | Useful as a quick experiment, but probably too limited |
| Full fine-tuning | Start from pretrained weights and update the full trainable model using a small learning rate | Yes—this is our planned approach |

## What PP-DocLayoutV3 will learn

PP-DocLayoutV3 uses a PPHGNetV2-L visual backbone with a DETR-based architecture. It learns four things jointly:

1. Which regions exist on the page.
2. Each region’s class.
3. Its bounding box and segmentation mask.
4. Its reading-order position.

The official training format is COCO instance segmentation plus `read_order`. [PaddleX PP-DocLayoutV3 documentation](https://paddlepaddle.github.io/PaddleX/latest/en/module_usage/tutorials/ocr_modules/layout_analysis.html)

It learns visual and spatial patterns such as:

- Titles appearing prominently near the top.
- Field labels occurring beside input lines.
- Small square checkboxes.
- Circular radio buttons.
- Tables containing repeated rows and columns.
- Signature areas near declarations or page bottoms.
- Relative sizes and positions across the complete page.

It does not learn OCR text recognition or your custom Label Studio relationship types. Relationships such as `RIGHT_OF` and `INSIDE` will later be reconstructed using geometry rules.

## Our training approach

### 1. Start from official pretrained weights

We will not initialize the model randomly. The official PaddleX configuration provides pretrained PP-DocLayoutV3 weights.

The published configuration currently uses:

```yaml
Train:
  num_classes: 11
  epochs_iters: 100
  batch_size: 4
  learning_rate: 0.0001
  pretrain_weight_path: PP-DocLayoutV3_pretrained.pdparams
  warmup_steps: 100
  eval_interval: 1
```

We will override the number of classes and GPU-dependent parameters. [Official PP-DocLayoutV3 configuration](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/configs/modules/layout_analysis/PP-DocLayoutV3.yaml)

The published configuration does not expose a frozen-backbone setting, so the normal plan is end-to-end fine-tuning from pretrained weights—not merely replacing a shallow classifier.

### 2. Use the 13 real pages as ground-truth anchors

Your current pages are enough to prove the pipeline but not enough to teach reliable generalization.

If we repeatedly train on only those 13 pages, the model will likely memorize:

- Exact line positions
- Exact section locations
- Exact table dimensions
- Specific fonts and spacing

It could score highly on augmented copies while failing on a genuinely new form.

### 3. Split before generating anything

We have seven independent form families:

- Training: 5 families
- Validation: 1 family
- Test: 1 family

Health v1 and Health v2 must stay together.

The test family will never be used for:

- Training
- Augmentation
- Hyperparameter selection
- Choosing the best checkpoint

### 4. Expand training diversity

From the five training families, we will create approximately 500–1,000 training pages.

Two kinds of variation are needed:

- Appearance variation: rotation, scan noise, blur, brightness, compression, perspective and resolution.
- Layout variation: different field positions, section spacing, table row counts, column widths, label lengths and page density.

Layout variation is more important than making hundreds of nearly identical noisy copies.

Rare classes need deliberate expansion. Currently, classes such as `signature_area`, `table`, and `stamp_area` have very few real examples. We should aim for at least 50–100 training instances of each important class.

### 5. Run a small pipeline test first

Before the real experiment, we intentionally run a short training job to verify:

- COCO annotations load correctly.
- Masks align with the page.
- Class IDs are correct.
- `read_order` values are valid.
- Loss decreases.
- Evaluation and checkpoint export work.

This smoke test is not considered the final model.

### 6. Full fine-tuning on the Colab T4

A sensible starting configuration for the 15 GB T4 is:

```text
Device:             gpu:0
Batch size:         1 initially
Starting LR trials: 0.00001, 0.000025, 0.00005
Epoch trials:       30, then 50–100 if validation improves
Warm-up:            approximately 100 steps
Evaluation:         every epoch
Checkpoint:         best validation result
```

These are starting experiments, not fixed final values. The official configuration exposes `num_classes`, epochs, batch size, learning rate, pretrained-weight path, warm-up and resume settings. [PaddleX common training parameters](https://paddlepaddle.github.io/PaddleX/latest/en/module_usage/instructions/config_parameters_common.html)

### 7. Determine whether it learned properly

We will compare:

- Training loss versus validation loss
- Bounding-box mAP
- Segmentation-mask mAP
- Precision and recall per class
- Reading-order accuracy
- Performance on the untouched test family
- Visual overlays of false positives and missed regions

Interpretation:

- High training, poor validation performance means memorization.
- Poor training and validation performance suggests class mapping, annotation or learning-rate problems.
- Poor results only for rare classes mean more targeted examples are needed.
- Good augmented validation but poor unseen-family performance means layout diversity is insufficient.

So the plan is **full deep fine-tuning from pretrained PP-DocLayoutV3 weights**, with controlled data expansion and family-level evaluation—not shallow “surface” training and not training from scratch.