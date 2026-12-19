"""Read-only Django JSON API over persisted RetailGrowth analytics outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.http import require_GET


def _path(relative: str) -> Path:
    return Path(settings.RETAILGROWTH_DATA_ROOT) / relative


def _json(relative: str, required: bool = False) -> dict[str, Any]:
    path = _path(relative)
    if not path.is_file():
        if required:
            return None
        return {"status": "not_available", "message": f"Analytics output not available: {relative}"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _frame(relative: str, required: bool = False) -> pd.DataFrame | None:
    path = _path(relative)
    if not path.is_file():
        return None if required else pd.DataFrame()
    try:
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    except Exception:
        return None


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    safe = frame.astype(object).where(pd.notna(frame), None)
    return safe.to_dict(orient="records")


def _unavailable(relative: str) -> JsonResponse:
    return JsonResponse({"detail": f"Analytics output not available or unreadable: {relative}"}, status=503)


@require_GET
def root(request):
    return JsonResponse({"service": "RetailGrowth Intelligence API", "docs": None, "health": "/health"})


@require_GET
def health(request):
    return JsonResponse({"status": "ok", "service": "retailgrowth-django-api"})


@require_GET
def readiness(request):
    required = [
        "reports/eda/eda_summary.json", "reports/eda/monthly_trends_by_country.csv",
        "reports/segment_profiles.csv", "data/interim/quality_audit.json",
        "data/processed/customer_segments.parquet", "models/evaluation.json",
    ]
    missing = [item for item in required if not _path(item).is_file()]
    manifest = _json("reports/hf_analytics_manifest.json") or {}
    files = manifest.get("files", [])
    return JsonResponse({
        "status": "ready" if not missing else "not_ready",
        "missing_outputs": missing,
        "storage": "huggingface" if files else "local_or_unverified",
        "analytics_files": len(files),
    })


@require_GET
def overview(request):
    eda = _json("reports/eda/eda_summary.json", required=True)
    if eda is None:
        return _unavailable("reports/eda/eda_summary.json")
    quality = _json("data/interim/quality_audit.json") or {}
    profiles = _frame("reports/segment_profiles.csv")
    countries = _frame("reports/eda/country_sales_value_not_comparable.csv")
    if profiles is None or countries is None:
        return _unavailable("overview report tables")
    return JsonResponse({
        "eda": eda, "quality": quality,
        "segment_profiles": _records(profiles), "country_summary": _records(countries),
        "sales_value_note": "Monetary values are source units. Currency is not verified; do not compare or aggregate across countries.",
    })


@require_GET
def quality(request):
    data = _json("data/interim/quality_audit.json", required=True)
    return _unavailable("data/interim/quality_audit.json") if data is None else JsonResponse(data)


@require_GET
def trends(request):
    frame = _frame("reports/eda/monthly_trends_by_country.csv", required=True)
    if frame is None:
        return _unavailable("reports/eda/monthly_trends_by_country.csv")
    country = request.GET.get("country")
    if country:
        frame = frame.loc[frame["Country"].astype(str) == country]
    frame = frame.sort_values(["Country", "year_month"])
    return JsonResponse({"countries": sorted(frame["Country"].dropna().astype(str).unique().tolist()), "data": _records(frame)})


@require_GET
def segments(request):
    profiles = _frame("reports/segment_profiles.csv", required=True)
    customers = _frame("data/processed/customer_segments.parquet", required=True)
    if profiles is None or customers is None:
        return _unavailable("segment profiles or customer segments")
    return JsonResponse({"profiles": _records(profiles), "customers": int(customers.shape[0])})


@require_GET
def customers(request):
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    if frame is None:
        return _unavailable("data/processed/customer_segments.parquet")
    q, country = request.GET.get("q"), request.GET.get("country")
    try:
        segment_id = int(request.GET["segment_id"]) if request.GET.get("segment_id") is not None else None
        offset = max(0, int(request.GET.get("offset", 0)))
        limit = int(request.GET.get("limit", 50))
        if not 1 <= limit <= 200:
            raise ValueError
    except ValueError:
        return JsonResponse({"detail": "segment_id, offset or limit is invalid."}, status=400)
    if q:
        frame = frame.loc[frame["Customer ID"].astype(str).str.contains(q, case=False, regex=False)]
    if country:
        frame = frame.loc[frame["country"].astype(str) == country]
    if segment_id is not None:
        frame = frame.loc[frame["segment_id"] == segment_id]
    total = len(frame)
    columns = [c for c in ["Customer ID", "country", "segment_id", "recency_days", "frequency_invoices", "monetary_percentile_country", "unique_products", "repeat_purchase_90d"] if c in frame.columns]
    return JsonResponse({"total": total, "offset": offset, "limit": limit, "data": _records(frame[columns].iloc[offset:offset + limit])})


@require_GET
def customer_detail(request, customer_id: str):
    frame = _frame("data/processed/customer_segments.parquet", required=True)
    if frame is None:
        return _unavailable("data/processed/customer_segments.parquet")
    selected = frame.loc[frame["Customer ID"].astype(str) == customer_id]
    if selected.empty:
        return JsonResponse({"detail": "Customer not found."}, status=404)
    return JsonResponse({"customer": _records(selected.tail(1))[0]})


@require_GET
def models(request):
    return JsonResponse({
        "evaluation": _json("models/evaluation.json"),
        "rolling_backtest": _json("reports/rolling_backtest.json"),
        "boosted_models": _json("reports/boosted_model_benchmarks.json"),
    })


@require_GET
def clv(request):
    return JsonResponse(_json("reports/clv_diagnostics.json"))


@require_GET
def survival(request):
    diagnostics = _json("reports/survival_diagnostics.json")
    curve = _frame("reports/customer_survival_curve.csv")
    if curve is None:
        return _unavailable("reports/customer_survival_curve.csv")
    return JsonResponse({"diagnostics": diagnostics, "curve": _records(curve)})


@require_GET
def cohorts(request):
    summary = _json("reports/cohort_summary.json")
    retention = _frame("reports/cohort_retention_long.csv")
    if retention is None:
        return _unavailable("reports/cohort_retention_long.csv")
    return JsonResponse({"summary": summary, "retention": _records(retention)})


@require_GET
def monitoring(request):
    return JsonResponse(_json("reports/monitoring_report.json"))


@require_GET
def products(request):
    try:
        limit = int(request.GET.get("limit", 25))
        if not 1 <= limit <= 100:
            raise ValueError
    except ValueError:
        return JsonResponse({"detail": "limit must be between 1 and 100."}, status=400)
    frame = _frame("reports/product_affinity.csv")
    if frame is None:
        return _unavailable("reports/product_affinity.csv")
    return JsonResponse({"data": _records(frame.head(limit))})


@require_GET
def metadata(request):
    return JsonResponse({
        "project": "RetailGrowth Intelligence", "dataset": "UCI Online Retail II",
        "currency_policy": "Unverified source currency; monetary values are not cross-country comparable.",
        "prediction_horizon_days": 90,
        "model_scope": "Observational repeat-purchase prediction; not causal campaign lift.",
        "api_version": "1.0.0",
    })
