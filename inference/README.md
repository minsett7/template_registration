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

## Run the enriched OCR and table-cell pipeline

The enriched command preserves the original layout output, runs Tesseract OCR
with the installed English and Myanmar models, sends every detected `table`
crop through the specialized wired table-cell detector, and creates a
VLM-ready JSON file:

```powershell
inference\.venv\Scripts\python.exe inference\run_document_pipeline.py `
  "data\OPD-RE-096-AYA-Health-Insurance-Claim-Request-Form.pdf"
```

To enrich an existing layout run without repeating PP-DocLayoutV3 inference:

```powershell
inference\.venv\Scripts\python.exe inference\run_document_pipeline.py `
  --layout-run "inference\outputs\OPD-RE-096-AYA-Health-Insurance-Claim-Request-Form"
```

Use `--table-model wireless` for borderless tables or `--table-model none` to
disable table-cell detection. The default is the wired model. Table row and
column indices are zero-based geometric estimates; merged-cell structure still
requires table-structure logic or reviewer/VLM verification.

The table-cell network is the official
`RT-DETR-L_wired_table_cell_det` model. It is instantiated through PaddleX so
this environment can retain the layout model's verified PaddleX 3.6.1 runtime
and explicitly avoid a PaddlePaddle 3.3.0 Windows CPU oneDNN regression. Do not
install PaddleOCR 3.3.2 into this same environment: its dependency resolver
attempts to downgrade PaddleX below 3.4.

The added stage is written under the layout run as:

```text
pipeline/
├── document_pipeline_output.json
├── overlays/
└── table_crops/
```

## Evaluate against registered ground truth

The blue HICF-001 Health v2 acceptance run is mapped to the existing Health v2
COCO test annotations. Run:

```powershell
inference\.venv\Scripts\python.exe inference\evaluate_document_pipeline.py `
  "inference\outputs\cpu_pdf_acceptance_test_run_02\pipeline\document_pipeline_output.json"
```

The evaluator compares the original PP-DocLayoutV3 detections with a hybrid
version in which table cells come from the wired RT-DETR-L detector. It reports
per-class AP, precision, recall, and F1 at IoU 0.50 and 0.75, pairwise reading
order accuracy, and error-only overlays. These operational metrics evaluate
already-filtered predictions and are not the same as training-time COCO
AP@[0.50:0.95]. Page-to-ground-truth mappings are stored in
`inference/evaluation_page_maps.json`.

AYA SOPMO and Community Accident are currently marked as missing ground truth;
they must not be evaluated against the HICF-001 annotations merely because all
three are health/claim documents.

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
