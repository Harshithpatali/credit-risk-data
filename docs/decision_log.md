# Modelling decision log

## 2026-12-19 — Freeze baseline pending point-in-time lineage evidence

**Decision:** Retain the existing six-feature Logistic Regression model as the frozen reference baseline. Do not expand the production feature allowlist or retrain using additional applicant-profile or credit-bureau fields until original event-level timestamp and feature-snapshot evidence is available.

### Rationale

The historical accepted-loan extract is a retrospective loan-level dataset, not a demonstrated point-in-time underwriting snapshot. Public field dictionaries describe fields but do not establish when each value was captured relative to the actual credit decision. In particular:

- `issue_d` represents the month the loan was funded, not the application submission or underwriting decision timestamp.
- `last_credit_pull_d` is described as the most recent month credit was pulled for the loan, not necessarily the original underwriting pull.
- `fico_range_low` and `fico_range_high` cannot be assumed to represent the exact FICO snapshot used at application/decision.
- `home_ownership` has ambiguous source provenance (borrower registration or credit report).
- `annual_inc` and `purpose` are plausible applicant-supplied candidates, but their exact value/version at decision time is not established.
- Accepted-only candidate fields do not automatically support scoring the rejected population.

A published LendingClub teaching case explains that historical downloads can contain values updated after loan issuance and that earlier data versions are needed to identify such changes:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6154448/

A reproduced LendingClub dictionary describes `last_credit_pull_d` as the most recent credit-pull month and `issue_d` as the month funded:
https://github.com/michelkana/lendingclub/blob/master/CS109aLendingClub_Data.md

These sources support caution; they do not provide the missing original per-loan underwriting event records.

### Frozen baseline

- Feature allowlist: `loan_amnt`, `dti`, `emp_length`, `zip_code`, `addr_state`, `title`.
- Target and temporal split remain unchanged.
- Existing baseline metrics and artefacts remain the reference; no new training run is implied by this decision.
- Rejected-loan data remains outside supervised training, tuning, calibration, threshold selection, and model selection.

### Reopening criteria

Feature expansion requires all of the following:

1. Application submission event timestamp, timezone, precision, and stable join key.
2. Original bureau pull timestamp or exact point-in-time bureau snapshot identifier.
3. Underwriting decision event timestamp, timezone, decision status/version, and stable join key.
4. Field-level lineage linking each proposed predictor to its source, capture/refresh time, transformations, and exact snapshot.
5. Evidence that each predictor value was available before the decision for the relevant historical period.

A timestamp that cannot be joined to the feature snapshot is insufficient. A month-level date is insufficient when event order within the month is material.

### Experiment plan after approval

1. Preserve the six-feature baseline unchanged.
2. Create a separate accepted-only experiment with only verified pre-decision fields.
3. Use the same target, temporal split, preprocessing discipline, and metrics where cohort coverage allows.
4. If timestamp evidence restricts the cohort, compare both on a matched cohort and against the original baseline; disclose sample differences.
5. Fit preprocessing on training data only, tune on validation, and keep test untouched until final evaluation.
6. Compare ROC-AUC, average precision, Brier score, calibration, precision, and recall; quantify uncertainty where practical.
7. Keep rejected-applicant scoring out of scope unless rejected-side feature equivalence and timing are independently established.

### Status

**BLOCKED — original application, bureau-pull, underwriting-decision, and point-in-time feature evidence has not been obtained.**

This is a leakage-control decision. It does not imply that the held candidate fields lack predictive value.
