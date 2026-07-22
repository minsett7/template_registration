# Life Insurance Death Claim Form ground-truth review

Review these business keys and field types before treating the file as frozen ground truth.

| Page | Label | Key | Field type | Region type | Relationship |
|---:|---|---|---|---|---|
| 1 | Policy Number | `policy_number` | `policy_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Claim Number | `claim_number` | `claim_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Life Insured Name | `life_insured_name` | `person_name` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Sum Insured | `sum_insured` | `currency` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Insured NRC / National ID | `life_insured_nrc_national_id` | `nrc_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Insured Date of Birth / Age | `life_insured_date_of_birth_age` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Time of Death | `time_of_death` | `time` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Date of Death | `date_of_death` | `date` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | (Hospital) | `place_of_death_hospital` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | (Home) | `place_of_death_home` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 1 | Death Registration Place | `death_registration_place` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Specify Cause of Death | `cause_of_death` | `long_text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Hospital Name | `hospital_name` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Admission Date/Time | `hospital_admission_date_time` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Attending Doctor Details | `attending_doctor_details` | `long_text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | In Case of Death at Hospital | `hospital_death_details` | `long_text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | In Case of Death at Home | `home_death_details` | `long_text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Claimant Name | `claimant_name` | `person_name` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Claimant NRC | `claimant_nrc` | `nrc_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Claimant Relationship | `claimant_relationship` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Contact Number | `claimant_contact_number` | `phone_number` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Claimant Address | `claimant_address` | `address` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Bank Account No | `bank_account_number` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Bank Name | `bank_name` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 2 | Account Holder Name | `bank_account_holder_name` | `person_name` | `INPUT_LINE` | `RIGHT_OF` |
| 2 | (Date) | `declaration_date` | `date` | `INPUT_LINE` | `BELOW` |
| 2 | (Claimant Signature) | `claimant_signature` | `signature` | `SIGNATURE_AREA` | `SIGNATURE_BELOW` |
| 2 | (Claimant Name) | `declaration_claimant_name` | `person_name` | `INPUT_LINE` | `BELOW` |
