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
- Do not add `annual_inc`, `home_ownership`, `purpose`, or bureau fields to `APPLICATION_FEATURES` yet.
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

## Formal decision and current gate

**Decision: freeze the six-feature baseline.** No expanded accepted-only experiment is authorised until the evidence gate below is satisfied. This is a deliberate leakage-control decision, not a claim that the candidate fields have no predictive value.

The public historical files and reproduced dictionaries currently available to this project do not establish, at loan/application level:

- the original application submission timestamp;
- the original credit-bureau pull timestamp or the exact bureau snapshot used;
- the underwriting decision timestamp; or
- a field-level link showing each candidate value was captured before that decision.

The `last_credit_pull_d` description refers to the most recent month LendingClub pulled credit for the loan; it is not evidence of the original underwriting pull. `issue_d` is the month funded and cannot stand in for application submission or decision time. Published case material also warns that downloadable historical fields can be updated after issuance, and that historical versions are needed to identify changes. See the source list below.

### Evidence gate to reopen feature expansion

All of the following are required:

1. **Application event:** source record or data dictionary identifying application-created/submitted timestamp, timezone, precision, and stable application/loan join key.
2. **Credit-bureau event:** original pull timestamp, bureau/vendor or snapshot identifier, and a reliable join to the accepted-loan record.
3. **Decision event:** underwriting decision timestamp, timezone, decision version/status, and stable join key.
4. **Feature lineage:** field-level source, capture/refresh timestamp, transformation history, and evidence that the value used was available before the decision.
5. **Historical/version coverage:** evidence that definitions and collection processes are valid across the evaluated years, or a documented restriction to the years for which lineage is proven.

A timestamp alone is insufficient if it cannot be joined to the exact feature snapshot. A month-only date is insufficient where event ordering within that month matters. If a candidate is sourced from a bureau report, the pull/snapshot must precede the decision; if it is applicant supplied, the submitted value/version must be identifiable.

### Experiment protocol after the gate passes

- Keep the current six-feature model, data, split, preprocessing, and metrics frozen as the comparator.
- Create a separate accepted-only experiment branch/configuration; do not overwrite the baseline feature contract or artefacts.
- Include only candidates with documented pre-decision availability. Record exclusions and missingness before fitting.
- Use the same target definition and chronological partitions where the verified timestamp coverage permits a fair comparison. If coverage changes the cohort, report a matched-cohort baseline as well as the original baseline so feature effects are not confused with sample effects.
- Fit preprocessing on training data only; tune only on validation data; keep the test set untouched until the experiment is locked.
- Compare ROC-AUC, average precision, Brier score, calibration, precision, recall, and threshold-independent/threshold-dependent results. Report confidence intervals or bootstrap uncertainty where practical.
- Treat the expanded model as accepted-population research only. It cannot be scored on rejected applications unless equivalent rejected-side fields and timing are independently established. Do not infer rejected outcomes from score distributions.

### Current status

**BLOCKED — source event-level timestamp and point-in-time feature evidence not present.** Keep `APPLICATION_FEATURES` unchanged. Do not retrain the baseline merely to reflect this documentation decision. Do not claim the candidate fields are verified application-time predictors.

## Next evidence needed

Request the original application/underwriting event export, credit-bureau pull metadata, point-in-time feature snapshot, and source-system lineage specification from LendingClub or a licensed data provider. If these cannot be obtained, retain the six-feature baseline and state the limitation explicitly.
