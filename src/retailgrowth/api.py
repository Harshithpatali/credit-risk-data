"""Read-only FastAPI service for the RetailGrowth Intelligence dashboard."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from retailgrowth.data.storage import download_analytics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.getenv("RETAILGROWTH_DATA_ROOT", PROJECT_ROOT))
app = FastAPI(
    title="RetailGrowth Intelligence API",
    description="Read-only analytics API for customer, retention, product and model insights.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _path(relative: str) -> Path:
    return DATA_ROOT / relative


def _json(relative: str, *, required: bool = False) -> dict[str, Any]:
    path = _path(relative)
    if not path.exists():
        if required:
            raise HTTPException(status_code=503, detail=f"Analytics output not available: {relative}")
        return {"status": "not_available", "message": f"Run the analytics pipeline to generate {relative}."}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read {relative}: {exc}") from exc


def _frame(relative: str, *, required: bool = False) -> pd.DataFrame:
    path = _path(relative)
    if not path.exists():
        if required:
            raise HTTPException(status_code=503, detail=f"Analytics output not available: {relative}")
        return pd.DataFrame()
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read {relative}: {exc}") from exc


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.astype(object).where(pd.notna(frame), None)
    return safe.to_dict(orient="records")


@app.on_event("startup")
def load_persisted_analytics() -> None:
    """Hydrate Render's ephemeral filesystem from the persistent Hugging Face bucket."""
    enabled = os.getenv("HF_S3_SYNC_ON_STARTUP", "true").lower() in {"1", "true", "yes"}
    credentials_present = all(os.getenv(key) for key in (
        "HF_S3_ENDPOINT_URL", "HF_S3_ACCESS_KEY_ID",
        "HF_S3_SECRET_ACCESS_KEY", "HF_S3_BUCKET"
    ))
    if enabled and credentials_present:
        try:
            result = download_analytics(DATA_ROOT)
            print(f"Hugging Face analytics hydration: {result}")
        except Exception as exc:
            # Keep health endpoints available; /ready will report missing outputs.
            print(f"Hugging Face analytics hydration failed: {type(exc).__name__}: {exc}")


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "RetailGrowth Intelligence API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "retailgrowth-api"}


@app.get("/ready")
def readiness() -> dict[str, Any]:
    required = [
        "reports/eda/eda_summary.json",
        "reports/eda/monthly_trends_by_country.csv",
        "reports/segment_profiles.csv",
        "data/interim/quality_audit.json",
        "data/processed/customer_segments.parquet",
        "models/evaluation.json",
    ]
    missing = [item for item in required if not _path(item).exists()]
    manifest = _json("reports/hf_analytics_manifest.json")
    return {
        "status": "ready" if not missing else "not_ready",
        "missing_outputs": missing,
        "storage": "huggingface" if manifest.get("files") else "local_or_unverified",
        "analytics_files": len(manifest.get("files", [])),
    }


@app.get("/api/v1/overview")
def overview() -> dict[str, Any]:
    return {
        "eda": _json("reports/eda/eda_summary.json", required=True),
        "quality": _json("data/interim/quality_audit.json"),
        "segment_profiles": _records(_frame("reports/segment_profiles.csv")),
        "country_summary": _records(_frame("reports/eda/country_sales_value_not_comparable.csv")),
        "sales_value_note": (
            "Monetary values are source units. Currency is not verified; do not compare "
            "or aggregate across countries."
        ),
    }


@app.get("/api/v1/quality")
def quality() -> dict[str, Any]:
    return _json("data/interim/quality_audit.json", required=True)


@app.get("/api/v1/trends")
def trends(country: str | None = None) -> dict[str, Any]:
    frame = _frame("reports/eda/monthly_trends_by_country.csv", required=True)
    if country:
        frame = frame.loc[frame["Country"].astype(str) == country]
    return {"countries": sorted(frame["Country"].dropna().astype(str).unique().tolist()),
            "data": _records(frame.sort_values(["Country", "year_month"]))}


@app.get("/api/v1/segments")
def segments() -> dict[str, Any]:
    return {"profiles": _records(_frame("reports/segment_profiles.csv", required=True)),
            "customers": int(_frame("data/processed/customer_segments.parquet").shape[0])}


@app.get("/api/v1/customers")
def customers(
    q: str | None = None,
    country: str | None = None,
    segment_id: int | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    if q:
        frame = frame.loc[frame["Customer ID"].astype(str).str.contains(q, case=False, regex=False)]
    if country:
        frame = frame.loc[frame["country"].astype(str) == country]
    if segment_id is not None:
        frame = frame.loc[frame["segment_id"] == segment_id]
    total = len(frame)
    columns = [c for c in [
        "Customer ID", "country", "segment_id", "recency_days", "frequency_invoices",
        "monetary_percentile_country", "unique_products", "repeat_purchase_90d"
    ] if c in frame.columns]
    return {"total": total, "offset": offset, "limit": limit,
            "data": _records(frame[columns].iloc[offset:offset + limit])}


@app.get("/api/v1/customers/{customer_id}")
def customer_detail(customer_id: str) -> dict[str, Any]:
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    selected = frame.loc[frame["Customer ID"].astype(str) == customer_id]
    if selected.empty:
        raise HTTPException(status_code=404, detail="Customer not found.")
    return {"customer": _records(selected.tail(1))[0]}


@app.get("/api/v1/models")
def models() -> dict[str, Any]:
    return {
        "evaluation": _json("models/evaluation.json"),
        "rolling_backtest": _json("reports/rolling_backtest.json"),
        "boosted_models": _json("reports/boosted_model_benchmarks.json"),
    }


@app.get("/api/v1/clv")
def clv() -> dict[str, Any]:
    return _json("reports/clv_diagnostics.json")


@app.get("/api/v1/survival")
def survival() -> dict[str, Any]:
    return {"diagnostics": _json("reports/survival_diagnostics.json"),
            "curve": _records(_frame("reports/customer_survival_curve.csv"))}


@app.get("/api/v1/cohorts")
def cohorts() -> dict[str, Any]:
    return {"summary": _json("reports/cohort_summary.json"),
            "retention": _records(_frame("reports/cohort_retention_long.csv"))}


@app.get("/api/v1/monitoring")
def monitoring() -> dict[str, Any]:
    return _json("reports/monitoring_report.json")


@app.get("/api/v1/products")
def products(limit: int = Query(25, ge=1, le=100)) -> dict[str, Any]:
    frame = _frame("reports/product_affinity.csv")
    return {"data": _records(frame.head(limit))}


@app.get("/api/v1/metadata")
def metadata() -> dict[str, Any]:
    return {
        "project": "RetailGrowth Intelligence",
        "dataset": "UCI Online Retail II",
        "currency_policy": "Unverified source currency; monetary values are not cross-country comparable.",
        "prediction_horizon_days": 90,
        "model_scope": "Observational repeat-purchase prediction; not causal campaign lift.",
        "api_version": app.version,
    }
