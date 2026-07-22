# Health Insurance Claim Form v2 ground-truth review

Review these business keys and field types before treating the file as frozen ground truth.

| Page | Label | Key | Field type | Region type | Relationship |
|---:|---|---|---|---|---|
| 1 | Submission Date တင်သွင်းသောနေ့စွဲ | `submission_date` | `date` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | FORM REF | `form_reference` | `text` | `INPUT_LINE` | `RIGHT_OF` |
| 1 | Policy Number | `policy_number` | `policy_number` | `INPUT_LINE` | `BELOW` |
| 1 | Claim Number | `claim_number` | `claim_number` | `INPUT_LINE` | `BELOW` |
| 1 | Insurance Product | `insurance_product` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Claim Type | `claim_type` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Reference Number | `reference_number` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Policyholder Name | `policyholder_name` | `person_name` | `INPUT_LINE` | `BELOW` |
| 1 | Claimant Name | `claimant_name` | `person_name` | `INPUT_LINE` | `BELOW` |
| 1 | Relationship to Policyholder | `claimant_relationship_to_policyholder` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | NRC / Passport Number | `claimant_nrc_passport_number` | `nrc_number` | `INPUT_LINE` | `BELOW` |
| 1 | Date of Birth | `claimant_date_of_birth` | `date` | `INPUT_LINE` | `BELOW` |
| 1 | Gender | `claimant_gender` | `radio_group` | `RADIO_GROUP` | `GROUP_BELOW` |
| 1 | Email Address | `claimant_email` | `email` | `INPUT_LINE` | `BELOW` |
| 1 | Phone Number | `claimant_phone_number` | `phone_number` | `INPUT_LINE` | `BELOW` |
| 1 | Residential Address | `claimant_residential_address` | `address` | `TEXT_INPUT_BOX` | `BELOW` |
| 1 | Hospital Name | `hospital_name` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Department | `hospital_department` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Admission Date | `admission_date` | `date` | `INPUT_LINE` | `BELOW` |
| 1 | Discharge Date | `discharge_date` | `date` | `INPUT_LINE` | `BELOW` |
| 1 | Doctor Name | `doctor_name` | `person_name` | `INPUT_LINE` | `BELOW` |
| 1 | Medical Registration No. | `medical_registration_number` | `text` | `INPUT_LINE` | `BELOW` |
| 1 | Diagnosis | `diagnosis` | `long_text` | `TEXT_INPUT_BOX` | `BELOW` |
| 1 | CLAIM DETAILS | `claim_details_table` | `table` | `TABLE` | `TABLE_BELOW` |
| 2 | CLAIM NO. | `continuation_claim_number` | `claim_number` | `TEXT_INPUT_BOX` | `BELOW` |
| 2 | POLICY NO. | `continuation_policy_number` | `policy_number` | `TEXT_INPUT_BOX` | `BELOW` |
| 2 | Did the treatment occur outside Myanmar? | `treatment_outside_myanmar` | `radio_group` | `RADIO_GROUP` | `GROUP_BELOW` |
| 2 | Is this claim related to an accident? | `claim_accident_related` | `radio_group` | `RADIO_GROUP` | `GROUP_BELOW` |
| 2 | Was this treatment covered by another insurance? | `covered_by_other_insurance` | `radio_group` | `RADIO_GROUP` | `GROUP_BELOW` |
| 2 | Was the patient admitted overnight? | `admitted_overnight` | `radio_group` | `RADIO_GROUP` | `GROUP_BELOW` |
| 2 | Explanation / ရှင်းလင်းချက် | `declaration_explanation` | `long_text` | `INPUT_LINE` | `BELOW` |
| 2 | Medical Certificate | `document_medical_certificate` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Hospital Invoice | `document_hospital_invoice` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Prescription | `document_prescription` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Medical Report | `document_medical_report` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Laboratory Report | `document_laboratory_report` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | X-Ray | `document_x_ray` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | CT Scan | `document_ct_scan` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | MRI | `document_mri` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Other | `document_other` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Identity Verified | `checklist_identity_verified` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Policy Verified | `checklist_policy_verified` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Medical Documents Received | `checklist_medical_documents_received` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Invoice Received | `checklist_invoice_received` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Payment Approved | `checklist_payment_approved` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Doctor Signature Received | `checklist_doctor_signature_received` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | Claim Completed | `checklist_claim_completed` | `checkbox` | `CHECKBOX` | `CHECKBOX_BEFORE` |
| 2 | CLAIMANT SIGNATURE | `claimant_signature` | `signature` | `SIGNATURE_AREA` | `SIGNATURE_BELOW` |
| 2 | Printed Name | `claimant_printed_name` | `person_name` | `INPUT_LINE` | `BELOW` |
| 2 | Date | `declaration_date` | `date` | `INPUT_LINE` | `BELOW` |
