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
  huggingface-storage-test.yml
  lendingclub-kaggle-to-hf.yml
src/lendingclub/
  config.py
  data.py
  features.py
  model.py
  score_rejected.py
  split.py
  train.py
tests/
  test_features.py
  test_model.py
  test_split.py
```

## Target definition

The binary target is derived from the accepted-loan `loan_status` field:

- Positive class: `Charged Off`, `Default`, and the charged-off credit-policy status.
- Negative class: `Fully Paid` and the fully-paid credit-policy status.
- Other statuses are excluded from supervised binary training.

This is a historical outcome model, not a complete probability-of-default model for every application state. The observed label definition and excluded statuses must be reported with every experiment.

## Leakage controls

The feature pipeline excludes the loan outcome, identifiers, payment outcomes, recoveries, collections, settlement fields, hardship outcomes, and post-origination payment dates. The issue month and year are retained as origination-time features.

The feature list should be reviewed against the dataset's data dictionary before interpreting model performance. Features that are only known after underwriting or origination must not be used for an application-time decision model.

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

## GitHub Actions

- `Credit Risk CI` runs linting and unit tests on pushes and pull requests.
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
