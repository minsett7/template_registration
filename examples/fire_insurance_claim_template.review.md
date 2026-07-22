# Fire & Allied Perils Insurance Claim Form ground-truth review

Review these business keys and field types before treating the file as frozen ground truth.

| Page | Label | Key | Field type | Region type | Relationship |
|---:|---|---|---|---|---|
| 1 | Full Name of Insured | `insured_name` | `person_name` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Policy Number | `policy_number` | `policy_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | National Reg. Card (NRC) | `insured_nrc_number` | `nrc_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Period of Insurance | `insurance_period` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Email Address | `insured_email` | `email` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Contact Phone Number | `insured_phone_number` | `phone_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Address of Damaged Property | `damaged_property_address` | `address` | `MULTILINE_BOX` | `RIGHT_OF` |
| 1 | Warehouse | `occupancy_warehouse` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Shop/Retail | `occupancy_shop_retail` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Private Dwelling | `occupancy_private_dwelling` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Factory/Industrial | `occupancy_factory_industrial` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Exact Time of Loss | `loss_time` | `time` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Date of Occurrence | `loss_date` | `date` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Lightning | `cause_lightning` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Fire | `cause_fire` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Earthquake | `cause_earthquake` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Flood | `cause_flood` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Windstorm | `cause_windstorm` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Detailed Narrative of Event | `event_narrative` | `long_text` | `MULTILINE_BOX` | `RIGHT_OF` |
| 1 | Station/Station Report No: | `authority_report_number` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Fire Brigade | `authority_fire_brigade_contacted` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Police | `authority_police_contacted` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | 3. DETAILS OF CLAIM AMOUNT | `claim_amount_table` | `table` | `TABLE` | `TABLE_BELOW` |
| 2 | Date | `declaration_date` | `date` | `INPUT_LINE` | `BELOW` |
| 2 | Signature of Insured / Claimant | `insured_claimant_signature` | `signature` | `SIGNATURE_AREA` | `SIGNATURE_BELOW` |
