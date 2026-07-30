# PP-DocLayoutV3 Dataset v1 class schema

Dataset v1 exports 13 classes from the validated Label Studio annotations.
The source annotations remain unchanged; class merging and exclusions happen
only in the generated COCO export.

| ID | Output class | Source labels | Instances |
|---:|---|---|---:|
| 1 | `form_title` | `FORM_TITLE` | 21 |
| 2 | `section_header` | `SECTION_HEADER` | 114 |
| 3 | `field_label` | `FIELD_LABEL`, `CHECKBOX_LABEL`, `RADIO_LABEL`, `SIGNATURE_LABEL` | 713 |
| 4 | `instruction` | `INSTRUCTION` | 33 |
| 5 | `input_line` | `INPUT_LINE` | 141 |
| 6 | `text_input_box` | `TEXT_INPUT_BOX`, `MULTILINE_BOX` | 74 |
| 7 | `checkbox` | `CHECKBOX` | 68 |
| 8 | `radio_button` | `RADIO_BUTTON` | 64 |
| 9 | `table` | `TABLE` | 7 |
| 10 | `table_header` | `TABLE_HEADER` | 128 |
| 11 | `table_cell` | `TABLE_CELL` | 226 |
| 12 | `signature_area` | `SIGNATURE_AREA` | 9 |
| 13 | `stamp_area` | `STAMP_AREA` | 4 |

The export contains 1,602 selected regions. The rare `table`,
`signature_area`, and `stamp_area` classes require targeted synthetic examples
before the main fine-tuning run.

## Excluded labels

- `CHECKBOX_GROUP` and `RADIO_GROUP`: overlapping grouping boxes that can be
  reconstructed from detected controls.
- `FOOTER` and `PAGE_NUMBER`: outside the first form-field model's required
  output.
- `OTHER`: ambiguous catch-all class.

## Conversion rules

- Export rectangle-label results only; paired textarea results are not separate
  instances.
- Convert each rectangle to a pixel-space COCO `bbox` and four-corner polygon.
- Do not export Label Studio relationship records as PP-DocLayoutV3 targets.
- Assign every exported region a consecutive zero-based `read_order`.
- Preserve full-page images; do not crop individual fields.
