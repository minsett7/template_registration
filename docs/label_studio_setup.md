# Label Studio Setup for Template Registration

## Start Label Studio

From PowerShell in the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
$env:DEBUG = "false"
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "D:\template_registration"
label-studio start
```

If activation is blocked:

```powershell
$env:DEBUG = "false"
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "D:\template_registration"
& .\.venv\Scripts\label-studio.exe start
```

Open `http://localhost:8080`.

## Create the pilot project

1. Select **Create Project**.
2. Name it `Vehicle Damage Claim — Template Registration`.
3. Import the two blank form images first.
4. Open **Labeling Setup** and choose **Custom template**.
5. Copy the complete contents of `configs/label_studio/template_registration.xml` into the configuration editor.
6. Select **Save**.

The image data key must be `image`. Direct image uploads through the Label Studio interface normally create this key automatically.

## Import Tesseract pre-labels

Generate the predictions from the repository root:

```powershell
.\.venv\Scripts\python.exe .\scripts\generate_tesseract_prelabels.py
```

Before importing the JSON, register its image directory with the project:

1. Open **Project Settings**.
2. Open **Cloud Storage** and select **Add Source Storage**.
3. Choose **Local Files**.
4. Set the absolute local path to
   `D:\template_registration\data\label_studio_images`.
5. Set the file filter regex to `.*\\.png` if the UI requests one.
6. Save the storage entry. Do not press **Sync Storage**, because the prediction
   JSON will create the tasks.

Then import `data/prelabels/tesseract_blank_pages.json` through **Data Import**.
The JSON already contains both blank-page tasks and their Tesseract predictions.
Do not separately upload the same two images into this pilot project, because that
would create duplicate tasks.

When opening a task, copy the prediction into an editable annotation. Correct the
transcription and change every temporary `OCR_TEXT` label to its proper semantic
class. Tesseract does not assign semantic classes.

## Annotate a page

1. Select a semantic or visual label.
2. Draw a tight rectangle around exactly one logical object.
3. Enter exact visible text in the region transcription for printed labels and completed values.
4. Leave transcription empty for blank boxes, lines, and controls.
5. Create directional relationships by selecting the source region first and target region second.

Examples:

```text
Name label -> name input box = BELOW
Vehicle Drivable? -> Yes/No group = GROUP_BELOW
Yes radio circle -> Yes option text = RADIO_BEFORE
Policy Copy checkbox -> Policy Copy text = CHECKBOX_BEFORE
Insured Signature label -> signature area = SIGNATURE_BELOW
```

Follow `docs/annotation_guidelines.md` for the authoritative class definitions and form-specific decisions.

## Recommended pilot order

1. Blank page 1: semantic printed text.
2. Blank page 1: visual input regions.
3. Blank page 1: relationships.
4. Repeat the three passes for blank page 2.
5. Review both pages before importing completed samples.
6. Export the completed annotations as raw **JSON**.

Do not export only COCO or YOLO for this project. Those formats preserve bounding boxes but do not preserve all transcription and relationship information needed by template registration.
