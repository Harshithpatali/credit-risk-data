# LendingClub Credit Risk Modelling

A reproducible credit-risk modelling pipeline using the LendingClub accepted-loan dataset. The rejected-loan dataset is reserved for post-finalisation score distribution analysis and is never used to train, tune, calibrate, or select the model.

## Data storage

Raw source files are stored outside Git in the private Hugging Face Storage Bucket.

| Object | Purpose |
|---|---|
| `lendingclub/raw/accepted_2007_to_2018Q4.csv.gz` | Model development data |
| `lendingclub/raw/rejected_2007_to_2018Q4.csv.gz` | External scoring population |
| `lendingclub/raw/SHA256SUMS` | Source file checksums |
| `lendingclub/raw/dataset_manifest.json` | Dataset provenance and file metadata |

## Project layout

```
.github/workflows/
  ci.yml
  linear-ensemble-experiment.yml
  huggingface-storage-test.yml
  lendingclub-kaggle-to-hf.yml
src/lendingclub/
  config.py
  data.py
  features.py
  model.py
  ensemble.py
  score_rejected.py
  split.py
  train.py
  train_ensemble.py
tests/
  test_features.py
  test_model.py
  test_ensemble.py
  test_split.py
```

## Raw schema audit

Run the manual **LendingClub Raw Schema Audit** workflow from the Actions tab. It downloads both raw files from the private Hugging Face bucket and profiles their headers plus a configurable sample of rows for missingness. The workflow publishes `raw_schema_profile.json` as an Actions artifact. This is a profiling-only use of rejected records; rejected outcomes are not used for training, tuning, calibration, threshold selection, or model selection.

The audit script can also be run locally:

```bash
python scripts/profile_raw_schemas.py \
  --accepted data/raw/accepted_2007_to_2018Q4.csv.gz \
  --rejected data/raw/rejected_2007_to_2018Q4.csv.gz \
  --sample-rows 50000 \
  --output artifacts/raw_schema_profile.json
```

## Target definition

The binary target is derived from the accepted-loan `loan_status` field:

- Positive class: `Charged Off`, `Default`, and the charged-off credit-policy status.
- Negative class: `Fully Paid` and the fully-paid credit-policy status.
- Other statuses are excluded from supervised binary training.

This is a historical outcome model, not a complete probability-of-default model for every application state. The observed label definition and excluded statuses must be reported with every experiment.

## Feature availability and leakage controls

The model now uses an explicit application-time feature allowlist:

- `loan_amnt`
- `dti`
- `emp_length`
- `zip_code`
- `addr_state`
- `title`

All other columns are excluded by default. In particular, the model does not use assigned loan pricing or underwriting outputs (`int_rate`, `grade`, `sub_grade`, `installment`, `funded_amnt`), payment history, recoveries, collections, settlement fields, hardship outcomes, post-origination dates, or the outcome itself.

The allowlist is deliberately limited to fields with corresponding rejected-application fields. Rejected columns are normalised to the accepted-data names before scoring. The accepted-data dictionary describes `loan_amnt` as the listed amount applied for, but notes that it can reflect a credit-department reduction; rejected `Amount Requested` is the requested amount. This semantic difference must be considered when interpreting rejected-applicant scores. The `dti`, employment, geography and title fields also require a source-version and timing review before production use.

The accepted dataset's `issue_d` is used only for chronological splitting, not as a model feature. Its definition as the month funded is not interchangeable with the rejected dataset's application date.

The available LendingClub data dictionary is a field-description reference, not proof that every field was known at the exact underwriting decision point. Treat this model as an experimental application-time proxy until field lineage and timestamp availability are verified. The current six-feature baseline is formally frozen as the reference model; feature expansion is blocked pending original application, credit-bureau pull, and underwriting-decision timestamp evidence. See [`docs/feature_lineage_review.md`](docs/feature_lineage_review.md) and [`docs/decision_log.md`](docs/decision_log.md).

A preliminary register covering all 151 accepted-loan columns is maintained in [`docs/feature_audit_register.csv`](docs/feature_audit_register.csv). A field-level preliminary review of selected applicant-profile and credit-bureau candidates is documented in [`docs/feature_lineage_review.md`](docs/feature_lineage_review.md). The review does not approve new predictors: `annual_inc` and `purpose` are accepted-only candidates, `home_ownership` is held for source ambiguity, and bureau fields are held pending point-in-time pull evidence. The uploaded schema profile observed all 151 accepted columns and all 9 rejected columns in a 50,000-row sample; sample missingness is recorded in the profile artifact, not treated as full-dataset prevalence. The register distinguishes schema presence from decision-time approval: every candidate remains unverified until source lineage and timestamp evidence support it. `CONDITIONAL` does not mean approved for modelling.

Feature selection fails closed: `build_features` raises a `ValueError` if any configured feature is absent, rather than silently training or scoring with a reduced set. Extra source columns remain ignored. Tests cover both accepted and rejected input schemas.

## Temporal evaluation

The default split is chronological:

- Train: issue dates before 2016-01-01.
- Validation: 2016-01-01 through 2016-12-31.
- Test: 2017-01-01 onward.

The test partition is held out from model fitting. The current baseline is logistic regression with class weighting, median/mode imputation, scaling, and one-hot encoding. Metrics include ROC AUC, average precision, Brier score, and threshold-based classification metrics.

The default threshold of 0.5 is a reporting reference, not an approved lending decision threshold. Threshold selection requires a documented validation procedure and business cost assumptions.

## Run locally

```bash
python -m pip install -e ".[dev]"
ruff check src tests
pytest -q
python -m lendingclub.train --input data/accepted_2007_to_2018Q4.csv.gz --output artifacts
```

## Perceptron + Logistic Regression ensemble experiment

A separate stacking experiment is implemented in [docs/linear_ensemble_experiment.md](docs/linear_ensemble_experiment.md). It trains Logistic Regression and Perceptron base learners on the same feature table and combines their out-of-fold scores with a Logistic Regression meta-estimator. The Perceptron decision margin is not treated as a probability.

The first run deliberately uses the frozen six-feature contract to isolate the algorithm comparison. It reports validation metrics only and leaves the temporal test partition untouched. Run the manual **Linear Ensemble Experiment** workflow from the Actions tab. Experiment artefacts are stored separately from the baseline under `lendingclub/experiments/linear-ensemble/`.

This experiment does not approve additional features. Applicant income, occupation, purpose, home ownership, credit-bureau fields, and installment must pass the existing point-in-time lineage review before they can be added. An expected contractual installment available before a decision is distinct from actual post-origination payment behaviour.

## GitHub Actions

- `Credit Risk CI` runs linting and unit tests on pushes and pull requests.
- `Linear Ensemble Experiment` manually trains and validates the separate Perceptron + Logistic Regression stack; it does not score the held-out test partition.
- Manually dispatch `Credit Risk CI` to download accepted data, train the temporal baseline, and upload model artefacts.
- `Download LendingClub and Upload to Hugging Face` downloads the two source files from Kaggle and uploads them to the private Hugging Face bucket.

Required repository secrets:

- `HF_S3_ACCESS_KEY_ID`
- `HF_S3_SECRET_ACCESS_KEY`
- `HF_S3_REGION`
- `HF_S3_ENDPOINT_URL`
- `HF_S3_BUCKET`
- `KAGGLE_API_TOKEN` for the Kaggle ingestion workflow

## Rejected-loan analysis

Rejected applications have no observed repayment outcome in this dataset. Their model scores are extrapolations from a model trained on accepted applicants. The proportion above a score threshold describes model classification under that threshold; it does not establish the proportion that would default, nor prove that all rejected applications should be rejected. Selection bias and population shift must be assessed before drawing conclusions.

## Reproducibility

The ingestion workflow records source checksums and a manifest. Model outputs include a serialized pipeline, feature schema, and evaluation metrics. The model should be treated as an experimental baseline until the feature availability, temporal stability, calibration, fairness, and decision-cost analyses are completed.


## CredWise XGBoost replication

A separate CredWise-style XGBoost experiment is implemented in [docs/credwise_replication.md](docs/credwise_replication.md). It uses the 2007–2016 / 2017 / 2018 temporal split, positive-class weighting, validation early stopping, sigmoid calibration on validation predictions, and the paper's fixed 0.23 classification threshold. It reports raw and calibrated test metrics separately.

**Feature-manifest caveat:** the accessible paper text does not enumerate all 15 Feature Set A columns. The implementation therefore uses a documented reconstructed 18-feature list and is not an exact feature-level replication yet. It also reproduces an historical loan-origination risk model, not a verified pre-underwriting applicant-only model. The 2018 test results are not used for fitting or calibration.

Run manually using the **CredWise XGBoost Replication** workflow. Artefacts are stored separately at `lendingclub/experiments/credwise-replication/` in the private Hugging Face bucket.
