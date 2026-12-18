# Feature lineage review: application-time availability

## Scope

This review covers selected applicant-profile and credit-bureau fields in the accepted LendingClub 2007–2018Q4 schema. It is a preliminary documentary review, not proof of the exact values available to an underwriter at a particular decision timestamp.

The accepted dataset is used for supervised development. The rejected dataset remains excluded from training, tuning, calibration, threshold selection, and model selection.

## Evidence standard

A field is eligible for the application-time model only when all of the following are established:

1. **Definition:** what the field measures and its source.
2. **Capture time:** when the value was collected or calculated.
3. **Decision availability:** evidence that the value existed before the relevant credit decision, not merely before loan funding or in a later downloaded extract.
4. **Population compatibility:** if used to score rejected applicants, the rejected data must contain a semantically equivalent field measured at a comparable point in the application process.
5. **Version/period stability:** source definitions and collection practices must be checked across the historical period.

A field dictionary establishes the first item in some cases. It generally does not establish items 2–5.

## Applicant-profile fields

| Field | Dictionary-level evidence | Preliminary assessment | Current modelling status |
|---|---|---|---|
| `annual_inc` | Self-reported annual income provided during borrower registration | Likely applicant-supplied and plausibly available before decision. Registration timing, subsequent edits, and accepted/rejected counterpart still need evidence. | Candidate for accepted-only experiment after lineage check |
| `home_ownership` | Provided by borrower during registration **or** obtained from credit report | Two possible source pathways. Cannot infer which pathway produced each historical value or when it was refreshed. | Hold pending source/timestamp evidence |
| `purpose` | Category provided by borrower for loan request | Strong application-time candidate by definition, but no direct counterpart is established in the rejected schema. | Candidate for accepted-only experiment after lineage check |

## Credit-bureau fields

| Field | What it represents | Required evidence before approval |
|---|---|---|
| `delinq_2yrs` | 30+ day delinquency incidences in credit file over prior two years | Credit-bureau pull timestamp and evidence that this snapshot preceded the decision |
| `earliest_cr_line` | Month earliest reported credit line was opened | Bureau snapshot timestamp and data vintage |
| `fico_range_low`, `fico_range_high` | FICO score range associated with loan origination in the field descriptions | Historical score vintage at application/decision; do not assume the value is the original underwriting score |
| `inq_last_6mths` | Credit inquiries over preceding six months (with exclusions described in the dictionary) | Bureau pull timestamp, query window, and consistent treatment across periods |
| `mths_since_last_delinq` | Months since last delinquency | Bureau snapshot timestamp and missing-value semantics |
| `open_acc` | Open credit lines in credit file | Bureau snapshot timestamp |
| `pub_rec` | Derogatory public records in credit file | Bureau snapshot timestamp |
| `revol_bal` | Total revolving balance | Bureau snapshot timestamp and reporting lag |
| `revol_util` | Revolving balance relative to available revolving credit | Bureau snapshot timestamp, calculation definition, and reporting lag |
| `total_acc` | Total credit lines in credit file | Bureau snapshot timestamp |

### Specific FICO caution

The field descriptions associate `fico_range_low` and `fico_range_high` with origination. That wording alone does not prove the value was captured at the original application or underwriting decision. A LendingClub case handout explicitly raises the possibility that a FICO value in a historical download may differ in vintage from the value at loan issuance. Therefore these fields remain on hold until a contemporaneous data snapshot or reliable timestamp lineage is available.

## Decision for the current model

- Keep the six-feature baseline unchanged.
- Do not add `annual_inc`, `home_ownership`, `purpose`, or bureau fields to `APPLICATION_FEATURES yet.
- `annual_inc` and `purpose` are promising accepted-only candidates, not verified features.
- `home_ownership` is held because its source may be borrower registration or credit-report-derived.
- Bureau-derived fields remain held until pull-time lineage is established.
- Do not use `last_fico_range_low` or `last_fico_range_high`; they are later FICO fields and remain excluded.
- Do not treat the rejected dataset's `Risk_Score` as a substitute for accepted FICO fields.

## Sources and limitations

The field descriptions were cross-checked against publicly accessible reproductions of LendingClub data documentation:

- Kaggle Lending Club data page: https://www.kaggle.com/competitions/lending-club/data
- Reproduced accepted-loan field descriptions: https://github.com/michelkana/lendingclub/blob/master/CS109aLendingClub_Data.md
- LendingClub case handout discussing historical FICO vintage: https://daniel.guetta.com/files/cases/lc/lc_student_handout.pdf

These are documentation reproductions and educational materials, not an authoritative underwriting event log or original per-loan credit bureau snapshot. This review therefore records candidates and unresolved lineage, not verified decision-time fields.

## Next evidence needed

The strongest evidence would be an original application/underwriting data dictionary with field timestamps, a point-in-time feature extract, credit bureau pull metadata, or a source-system lineage specification. If these are unavailable, retain the current baseline and describe the expanded candidates as unverified rather than claiming an application-time model.
