# Production runbook

## Architecture

- **Backend:** Django read-only JSON API served by Gunicorn.
- **Frontend:** Streamlit dashboard; it calls the Django API over HTTP.
- **Persistent analytics storage:** Hugging Face S3-compatible bucket.
- **Analytics generation:** Python pipeline and five executed Jupyter notebooks in GitHub Actions.

The backend hydrates generated reports, curated customer datasets and model artefacts from Hugging Face at process startup. Raw source data remains in its separate source prefix.

## Reproduce locally

```bash
pip install -r requirements.txt
pip install -e .
# Generate outputs locally if required:
python -m retailgrowth.pipeline
# Configure HF_S3_* environment variables to hydrate persisted results.
gunicorn retailgrowth_django.wsgi:application --bind 0.0.0.0:8000
# In another terminal:
RETAILGROWTH_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

Django endpoints:
- `GET /`
- `GET /health`
- `GET /ready`
- `GET /api/v1/overview`
- `GET /api/v1/quality`
- `GET /api/v1/trends`
- `GET /api/v1/segments`
- `GET /api/v1/customers`
- `GET /api/v1/customers/{customer_id}`
- `GET /api/v1/models`
- `GET /api/v1/clv`
- `GET /api/v1/survival`
- `GET /api/v1/cohorts`
- `GET /api/v1/monitoring`
- `GET /api/v1/products`
- `GET /api/v1/metadata`

The API is read-only. It does not expose training or data mutation endpoints. `/health` is a liveness check; `/ready` reports whether the required analytics files have been hydrated and whether the local manifest identifies Hugging Face as the source.

## Pipeline outputs

- `data/interim/clean_transactions.parquet`: cleaned positive-sales transaction lines.
- `data/interim/quality_audit.json`: source quality counts and exclusion audit.
- `reports/eda/`: EDA summary, monthly/country/product tables and Plotly HTML.
- `data/processed/customer_features.parquet`: temporal customer features and 90-day outcomes.
- `data/processed/customer_segments.parquet`: latest snapshot segment assignments.
- `reports/segment_profiles.csv` and `reports/product_affinity.csv`: descriptive outputs.
- `models/*.joblib` and `models/evaluation.json`: fitted baseline models and holdout metrics.

## Persistent Hugging Face analytics storage

The source workbook remains under `retailgrowth/uci-online-retail-ii/`. Generated analytics are uploaded to:

`hf://buckets/Harshith003/credit-risk-storage/retailgrowth/analytics/latest/`

The upload step verifies each object's byte size and writes a SHA-256 manifest. Django downloads the manifest and each listed file at startup, verifies sizes and checksums, and persists the manifest locally. This is required because Render's filesystem is ephemeral.

### Render backend environment variables

Set these on the Django/Gunicorn Render service:

- `DJANGO_SECRET_KEY`: a strong, unique secret.
- `DJANGO_DEBUG=false`
- `DJANGO_ALLOWED_HOSTS=YOUR-RENDER-SERVICE.onrender.com`
- `HF_S3_ENDPOINT_URL`
- `HF_S3_ACCESS_KEY_ID`
- `HF_S3_SECRET_ACCESS_KEY`
- `HF_S3_BUCKET=credit-risk-storage`
- `HF_S3_REGION=us-east-1`
- `HF_S3_ANALYTICS_PREFIX=retailgrowth/analytics/latest`
- `HF_S3_SYNC_ON_STARTUP=true`

Render start command:

```bash
gunicorn retailgrowth_django.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

The Streamlit Community Cloud app only needs `RETAILGROWTH_API_URL`, set to the public Render service URL. Do not put Hugging Face credentials in Streamlit secrets.

## Verification

GitHub Actions runs:
1. Unit tests.
2. Full analytics pipeline and notebook execution.
3. Analytics upload to Hugging Face.
4. Clean-directory download and SHA-256 verification.
5. Django test-client smoke checks for readiness, all dashboard endpoints and customer detail.

Run the end-to-end check manually in an environment with the Hugging Face S3 variables:

```bash
python scripts/verify_hf_api_hydration.py
```

## Safeguards and limitations

- Raw and processed data stay outside Git; workflow outputs are also retained as expiring Actions artifacts for reproducibility.
- Credentials are read from environment variables or Actions secrets, never source code.
- Missing customer IDs remain in transaction-level analysis but are excluded from customer modelling.
- Returns, cancellation invoices, non-positive quantities/prices and invalid dates are audited and excluded from positive-sales modelling.
- Revenue remains in source currency; do not aggregate currencies without an explicit conversion policy.
- Model evaluation uses chronological cutoffs. Reassess stability over additional cutoffs before operational decisions.
- Transaction history is observational. Do not claim campaign incrementality or causal lift.
- This is a portfolio research pipeline, not a production revenue decision service. Add access controls, monitoring, drift checks, approval and rollback before business deployment.
