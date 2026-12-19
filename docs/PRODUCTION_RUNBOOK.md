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
