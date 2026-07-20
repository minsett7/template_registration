# Template geometry testing

Use the geometry tester after a blank template has been annotated and converted
to the registered template JSON. The test aligns completed samples to their blank
reference pages and verifies that every saved input region produces a usable crop.

From `D:\template_registration`, run:

```powershell
& .\.venv\Scripts\python.exe .\scripts\test_template_geometry.py
```

The default command tests:

- `data\claim_0001_page_1.png`
- `data\claim_0001_page_2.png`

against the corresponding blank pages declared in
`examples\vehicle_damage_claim_template.json`.

Results are written under `artifacts\template_test`:

- `aligned`: completed pages aligned to the blank-template coordinate system.
- `overlays`: blank and completed pages with all registered regions drawn.
- `crops`: paired blank/completed crops for each field and each radio option.
- `contact_sheets`: quick side-by-side crop review for each page.
- `geometry_report.json` and `.csv`: alignment and bounding-box diagnostics.
- `extraction_results.json`: preliminary OCR and mark/presence detections.

Tesseract results are preliminary. It can provide a baseline for machine-printed
or clean synthetic text, but handwritten field values must remain review-required
until a handwriting-capable recognition model is integrated.

To test another completed document whose pages follow a consistent filename
pattern:

```powershell
& .\.venv\Scripts\python.exe .\scripts\test_template_geometry.py `
  --completed-pattern "another_claim_page_{page}.png" `
  --output ".\artifacts\another_claim_test"
```

Use `--skip-ocr` for a faster geometry-only run. If checkbox detection is too
sensitive after visual review, adjust `--mark-threshold` from its default `0.025`.
Radio buttons use a separate center-fill test controlled by
`--radio-fill-threshold` (default `0.15`).
