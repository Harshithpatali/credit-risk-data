# Production runbook

## Reproduce locally
1. Install: pip install -r requirements.txt && pip install -e .
2. Configure Hugging Face S3-compatible credentials as environment variables.
3. Test: pytest -q
4. Run: python -m retailgrowth.pipeline
5. Launch: streamlit run app/streamlit_app.py

## Pipeline outputs
- data/interim/clean_transactions.parquet: cleaned positive-sales transaction lines.
- data/interim/quality_audit.json: source quality counts and exclusion audit.
- reports/eda/: EDA summary, monthly/country/product tables and Plotly HTML.
- data/processed/customer_features.parquet: temporal customer features and 90-day outcomes.
- data/processed/customer_segments.parquet: latest snapshot segment assignments.
- reports/segment_profiles.csv and reports/product_affinity.csv: descriptive outputs.
- models/*.joblib and models/evaluation.json: fitted baseline models and holdout metrics.

## Safeguards and limitations
- Raw and processed data stay outside Git; workflow outputs are expiring Actions artifacts.
- Credentials are read from environment variables or Actions secrets, never source code.
- Missing customer IDs remain in transaction-level analysis but are excluded from customer modelling.
- Returns, cancellation invoices, non-positive quantities/prices and invalid dates are audited and excluded from positive-sales modelling.
- Revenue remains in source currency; do not aggregate currencies without an explicit conversion policy.
- Model evaluation uses chronological cutoffs. Reassess stability over additional cutoffs before operational decisions.
- Transaction history is observational. Do not claim campaign incrementality or causal lift.
- This is a portfolio research pipeline, not a production revenue decision service. Add access controls, monitoring, drift checks, approval and rollback before business deployment.


## API and dashboard

The application is split into a read-only FastAPI backend and a Streamlit frontend.

### Run locally

```bash
pip install -r requirements.txt
pip install -e .
# Generate the analytics outputs first (requires the HF S3 environment variables):
python -m retailgrowth.pipeline
# Terminal 1: backend
uvicorn retailgrowth.api:app --host 0.0.0.0 --port 8000
# Terminal 2: frontend
RETAILGROWTH_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

Backend health: `GET /health`; readiness: `GET /ready`; interactive API docs: `/docs`.
The dashboard reads analytics through `/api/v1/*`. Configure `RETAILGROWTH_API_URL` on the Streamlit deployment and `RETAILGROWTH_DATA_ROOT` on the API deployment if outputs are stored outside the repository root.

The API is read-only. It does not expose training or data mutation endpoints. Keep Hugging Face credentials on the backend only; never add them to Streamlit secrets or browser-visible settings. Set `CORS_ORIGINS` to the deployed frontend origin when deploying.


## Persistent Hugging Face analytics storage

The source workbook remains under `retailgrowth/uci-online-retail-ii/`. Every successful analytics workflow now also uploads the generated EDA tables, cleaned/interim quality audit, customer features and segments, model evaluation, CLV/survival/cohort/monitoring reports and model files to:

`hf://buckets/Harshith003/credit-risk-storage/retailgrowth/analytics/latest/`

The upload step verifies each object's byte size and writes a SHA-256 manifest. The API downloads and checksum-verifies this manifest on startup because Render's local filesystem is ephemeral. It never uploads raw source rows to GitHub.

### Render backend environment variables

Set these on the FastAPI Render service (use the same existing Hugging Face S3 credentials as GitHub Actions):

- `HF_S3_ENDPOINT_URL`
- `HF_S3_ACCESS_KEY_ID`
- `HF_S3_SECRET_ACCESS_KEY`
- `HF_S3_BUCKET=credit-risk-storage`
- `HF_S3_REGION=us-east-1`
- `HF_S3_ANALYTICS_PREFIX=retailgrowth/analytics/latest`
- `HF_S3_SYNC_ON_STARTUP=true`
- `CORS_ORIGINS=https://YOUR-STREAMLIT-APP.streamlit.app`

Do not put these credentials in Streamlit Cloud. The frontend only needs `RETAILGROWTH_API_URL`, set to the public FastAPI service URL. The API's `/ready` endpoint reports whether the required EDA and customer outputs have been hydrated.
