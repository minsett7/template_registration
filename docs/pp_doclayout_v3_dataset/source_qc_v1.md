# PP-DocLayoutV3 Source QC - v1

Review date: 2026-07-28

## Outcome

All nine registered form versions were copied byte-for-byte into
`data/pp_doclayout_v3/00_frozen_sources`. The copies were verified against
their original SHA-256 hashes.

Fourteen pages are selected for the dataset. Page 2 of Community Accident and
page 2 of Travel Delay are explicitly excluded because they are accidental
sparse browser-print overflow.

## Accepted sources

| Form | Pages | Review result |
|---|---:|---|
| Vehicle Damage Claim v1 | 2 | Complete pages; controls and bilingual labels render clearly. |
| Fire Insurance Claim v1 | 2 | Complete form; page 2 is intentionally lower-density and contains declaration, signatures, and supporting-document instructions. |
| Life Insurance Death Claim v1 | 2 | Complete form; page 2 is intentionally lower-density and contains continuation fields, declaration, and signatures. |
| Health Insurance Claim v1 | 2 | Complete pages; input boxes, controls, tables, and labels render clearly. |
| Health Insurance Claim v2 | 2 | Complete pages; line-style fields, controls, table, and labels render clearly. |
| Equipment Damage Claim v1 | 1 | Complete table-heavy page with no accidental overflow. |
| Public Utility Service Compensation v1 | 1 | Complete line-heavy page with controls, declaration, and office-use section. |
| Community Accident Claim v1 | 1 of 2 | Page 1 accepted; sparse overflow page 2 excluded. |
| Travel Delay Claim v1 | 1 of 2 | Page 1 accepted; sparse overflow page 2 excluded. |

## Explicitly excluded pages

### Community Accident Claim v1

Page 1 is selected. Page 2 contains only a narrow Office Use Only row at the
top and otherwise blank space. Page 2 is excluded from annotation, export,
splitting, augmentation, evaluation, and training.

### Travel Delay Claim v1

Page 1 is selected. Page 2 contains only an applicant signature and footer
strip at the top and otherwise blank space. Page 2 is excluded from annotation,
export, splitting, augmentation, evaluation, and training.

## Exclusions confirmed by the user

- `data/001_CLM-2026-877572.pdf`: completed Health claim, not a blank template.
- `data/OPD-RE-096-AYA-Health-Insurance-Claim-Request-Form.pdf`: outside the
  current nine-form dataset.

## Next gate

Render standardized page images from all frozen sources, honoring each form's
`selected_pages` setting and never rendering an excluded page into the dataset.
