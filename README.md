# RetailGrowth Intelligence

**E-commerce Customer, Revenue & Retention Intelligence**

A reproducible Data Science platform built around the UCI Online Retail II transaction dataset. It covers transaction quality, exploratory analysis, customer analytics, temporal prediction, product affinity and a Streamlit decision-support dashboard.

> **Evidence policy:** performance metrics are generated from the actual temporal holdout run. No placeholder scores, simulated campaign lift or unsupported causal claims are presented as results.

## Current implementation

- **Data ingestion:** download the versioned workbook from the Hugging Face S3-compatible bucket using environment-based credentials.
- **Preprocessing:** schema normalisation, type conversion, duplicate handling, cancellation/return and invalid-value audit, positive-sales modelling table.
- **EDA:** monthly revenue, invoice/customer/product/country summaries and Plotly HTML charts.
- **Feature engineering:** recency, frequency, monetary value, customer age, average order value, units per invoice and purchase rate.
- **Temporal targets:** future 90-day repeat purchase and future revenue, with feature history strictly before each cutoff.
- **Segmentation:** standardised, log-transformed RFM K-means and segment profiles.
- **Product intelligence:** invoice-level product co-occurrence baseline.
- **Predictive baselines:** logistic regression for repeat purchase and Ridge regression for future revenue, with chronological holdout metrics and persisted models.
- **Dashboard:** Streamlit overview, quality audit, customer segments, product affinity and model evaluation.
- **Engineering:** tests, GitHub Actions CI and a manual end-to-end pipeline workflow.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
```

Configure the following environment variables for the private Hugging Face bucket. Do not commit their values.

```text
HF_S3_ACCESS_KEY_ID
HF_S3_SECRET_ACCESS_KEY
HF_S3_ENDPOINT_URL
HF_S3_BUCKET=credit-risk-storage
HF_S3_REGION=us-east-1
HF_S3_PREFIX=retailgrowth/uci-online-retail-ii
```

Run the complete pipeline and dashboard:

```bash
python -m retailgrowth.pipeline
streamlit run app/streamlit_app.py
```

You may also pass a local workbook with `python -m retailgrowth.pipeline --source path/to/online_retail_II.xlsx`.

## Data and storage

The raw workbook is stored outside Git in Hugging Face Bucket:

`Harshith003/credit-risk-storage/retailgrowth/uci-online-retail-ii/`

The existing `lendingclub/` prefix is not modified. See [data storage](docs/DATA_STORAGE.md) and the [production runbook](docs/PRODUCTION_RUNBOOK.md).

## Outputs

- `data/interim/clean_transactions.parquet`
- `data/interim/quality_audit.json`
- `reports/eda/` with summary, tables and charts
- `data/processed/customer_features.parquet`
- `data/processed/customer_segments.parquet`
- `reports/segment_profiles.csv`
- `reports/product_affinity.csv`
- `models/repeat_purchase.joblib`, `models/future_revenue.joblib`, `models/evaluation.json`

Data and model artefacts are excluded from Git. The manual GitHub Actions pipeline uploads reproducible run outputs as a 30-day workflow artifact.

## Modelling and governance

1. Define the unit of analysis and temporal cutoff before creating labels.
2. Exclude all post-cutoff data from feature construction.
3. Use chronological evaluation and transparent baselines.
4. Audit cancellations, returns, missing customer identifiers, duplicates and invalid prices/quantities.
5. Preserve source currency; no FX conversion is assumed.
6. Transaction data is observational. Product co-occurrence and customer scores are associations, not causal effects.
7. Treat the current models as portfolio baselines. Validate stability, calibration, threshold economics, subgroup performance and monitoring before operational use.

## Roadmap to production-grade decision support

- [ ] Multi-cutoff backtesting and bootstrap confidence intervals
- [ ] Probabilistic CLV (BG/NBD + Gamma-Gamma) and comparison to supervised revenue models
- [ ] Churn/survival analysis with censoring-aware evaluation
- [ ] Recommendation ranking with Precision@K, Recall@K and NDCG@K
- [ ] Segment stability and business-readable segment naming
- [ ] Model calibration, threshold selection and explainability
- [ ] Data/model drift monitoring and reproducible model registry
- [ ] Dashboard filters, customer drill-down and scenario assumptions
- [ ] Deployment hardening, access control and observability

## Source

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Dataset licence: CC BY 4.0. Source terms are separate from this project's code licence.
