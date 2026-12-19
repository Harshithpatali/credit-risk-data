# RetailGrowth Intelligence

**Evidence-led e-commerce customer, retention and product analytics**

A reproducible Data Science platform built on UCI Online Retail II. The pipeline covers quality auditing, country-aware descriptive analysis, customer features, temporal modelling, probabilistic CLV diagnostics, survival analysis, cohort retention, explainability and monitoring.

## Implemented analytics

- **Data quality:** schema checks, duplicate/return/cancellation audit, missing customer IDs and invalid values.
- **Currency-safe reporting:** monetary values are explicitly labelled source units. Country-level reporting is separated; no cross-country monetary ranking or aggregate is treated as a common currency.
- **Customer features:** recency, frequency, purchase rate, units, customer age and within-country monetary percentile. Raw monetary values and customer IDs are excluded from predictive features.
- **Temporal validation:** rolling-origin evaluation; each training row is admitted only after its full 90-day outcome horizon has matured.
- **Repeat purchase:** logistic regression and HistGradientBoosting benchmarks, with average precision, ROC-AUC and Brier score.
- **Boosted models:** LightGBM and XGBoost evaluated on the same matured temporal folds; SHAP feature attributions are exported when the packages and fit permit.
- **CLV diagnostics:** BG/NBD purchase-frequency model, holdout order-count MAE and Gamma-Gamma assumption checks. Gamma-Gamma monetary fitting is deliberately skipped when multiple countries are pooled; separate country-specific monetary models are required before producing monetary CLV.
- **Churn and survival:** 90-day inactivity event definition, right-censored Kaplan-Meier curve and latest-snapshot no-purchase summary.
- **Cohorts:** monthly customer retention matrix and retention-by-cohort-age baseline profile.
- **Monitoring:** data-quality rates, feature population-stability diagnostics and per-origin model metrics.
- **Dashboard:** executive overview, country filter, data quality, customer-level explorer, CLV/survival, cohorts, model benchmarks and monitoring.

## Run locally

```bash
python -m venv .venv
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
python -m retailgrowth.pipeline
streamlit run app/streamlit_app.py
```

Configure the Hugging Face S3-compatible bucket credentials using environment variables. Never commit secret values:
`HF_S3_ACCESS_KEY_ID`, `HF_S3_SECRET_ACCESS_KEY`, `HF_S3_ENDPOINT_URL`, `HF_S3_BUCKET`, `HF_S3_REGION`, `HF_S3_PREFIX`.

## Outputs

- `data/interim/quality_audit.json`, `clean_transactions.parquet`
- `data/processed/customer_features.parquet`, `customer_segments.parquet`
- `models/evaluation.json`, `models/repeat_purchase.joblib` (if fitted by the baseline pipeline)
- `reports/rolling_backtest.json`, `boosted_model_benchmarks.json`
- `reports/clv_diagnostics.json`, `survival_diagnostics.json`, `customer_survival_curve.csv`
- `reports/cohort_retention.csv`, `cohort_retention_long.csv`, `monitoring_report.json`
- `reports/segment_profiles.csv`, `product_affinity.csv`, country-level EDA outputs

GitHub Actions runs tests and the complete analytics pipeline on relevant pushes and manual dispatch. Run outputs are retained as a 30-day workflow artifact.

## Interpretation safeguards

- Source currency is not identified and FX conversion is not performed. Monetary values are not comparable across countries.
- BG/NBD estimates expected transaction counts, not profit. Gamma-Gamma monetary modelling requires its assumptions to pass diagnostics and should be fitted within a verified currency group.
- The 90-day inactivity rule is an operational definition, not a universal truth about churn.
- Kaplan-Meier estimates account for right-censoring; the dataset's short observation period limits long-horizon inference.
- SHAP describes model attribution, not causal effects.
- Cohort-age retention averages are a baseline, not evidence of a validated business forecast.
- Transaction data is observational and does not establish campaign lift or causal impact.

## Source

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0.


Flagship analytics implementation is being validated by the branch workflow.


Validation fixes committed: corrected customer feature construction and explicit exclusion of raw monetary fields from predictive inputs.
