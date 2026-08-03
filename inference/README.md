# PP-DocLayoutV3 CPU inference

This module runs the selected epoch-29 PP-DocLayoutV3 model on a Windows
CPU. It accepts a complete PDF or page image and processes one page at a
time.

## Model

The expected model directory is:

```text
inference/models/pp_doclayout_v3_epoch29_deployment_v1/
```

The imported release is verified by SHA-256:

```text
ef54b84b38d0a45d51f2d8b14624b63d2a5b73d15acfe99f3ff70a5e2092299b
```

Selected checkpoint and measured results:

| Item | Value |
|---|---:|
| Selected checkpoint | Epoch 29 (`28/28.pdparams`) |
| Fire validation COCO AP | 0.367 |
| Health test COCO AP | 0.418 |
| Trained classes | 13 |

The four-page Health test is small, so the test metric is preliminary.

## One-time Windows setup

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File inference\setup_cpu.ps1
```

The script creates `inference/.venv`, installs PaddlePaddle 3.3.0 CPU and
PaddleX 3.6.1, verifies the release checksum, extracts the imported ZIP
when necessary, and verifies the model files. It does not install or use
CUDA.

## Run one PDF

```powershell
inference\.venv\Scripts\python.exe inference\predict_layout.py `
  "data\health_insurance_claim_form(new).pdf"
```

Run one image:

```powershell
inference\.venv\Scripts\python.exe inference\predict_layout.py `
  "data\claim_0001_page_1.png"
```

Useful options:

```text
--threshold 0.5
--dpi 144
--cpu-threads 8
--run-mode auto
--output-root inference/outputs
--document-id custom_document_id
```

Start with `--run-mode auto`. If needed, benchmark `paddle` and `mkldnn`
on the same page; keep the mode that is stable and fastest on the laptop.

## Output

Each run creates a new document directory rather than overwriting an
earlier result:

```text
inference/outputs/<document_id>/
├── pages/
│   └── page_001.png
├── overlays/
│   └── page_001_overlay.png
├── model_predictions.json
└── layout_output.json
```

`model_predictions.json` preserves all 13 trained classes:

```text
form_title
section_header
field_label
instruction
input_line
text_input_box
checkbox
radio_button
table
table_header
table_cell
signature_area
stamp_area
```

`layout_output.json` contains only fillable geometry and validates against
`configs/template_registration_contracts/layout-output.schema.json`.
Semantic predictions such as titles and printed labels are not silently
discarded; they remain in `model_predictions.json`.

Both JSON files include page hashes, pixel coordinates, confidence,
polygons, and the model-provided reading order. The PDF renderer uses 144
DPI by default so OCR can later consume the exact same rendered page and
image hash.

## Performance

The first page includes model initialization and CPU cache warm-up. Use
the per-page `inference_seconds` values in `model_predictions.json` for
repeatable measurements. Process pages sequentially with batch size 1.

## Current limitation

This release is a reviewer-assisted baseline. Inspect the overlay before
accepting geometry. Known errors include occasional confusion between a
form title and section header and weaker radio-button detection.
