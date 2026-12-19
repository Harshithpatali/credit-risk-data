"""Streamlit client for the RetailGrowth Intelligence FastAPI service."""
from __future__ import annotations

import os
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RetailGrowth Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)
API_URL = os.getenv("RETAILGROWTH_API_URL", "https://retailgrowth-intelligence-fastapi.onrender.com").rstrip("/")
TIMEOUT = 20


@st.cache_data(ttl=120, show_spinner=False)
def api_get(path: str, params: dict | None = None):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def show_api_error(exc: Exception) -> None:
    st.error("The analytics API is not reachable or the requested output is unavailable.")
    st.caption(f"API: {API_URL} · {exc}")
    st.code(
        "uvicorn retailgrowth.api:app --host 0.0.0.0 --port 8000",
        language="bash",
    )
    st.info("Start the FastAPI service and set RETAILGROWTH_API_URL to its public URL.")


st.title("RetailGrowth Intelligence")
st.caption("Customer growth · repeat purchase · retention · product intelligence")
try:
    overview = api_get("/api/v1/overview")
except Exception as exc:
    show_api_error(exc)
    st.stop()

eda = overview["eda"]
quality = overview.get("quality", {})
st.sidebar.markdown("### RetailGrowth")
st.sidebar.caption("UCI Online Retail II · 2009–2011")
st.sidebar.markdown(f"**API:** `{API_URL}`")
page = st.sidebar.radio(
    "Workspace",
    ["Executive overview", "Customer intelligence", "Retention & CLV", "Models & monitoring", "Data quality"],
)
st.sidebar.caption("Research and decision-support analytics. Not a causal attribution system.")

if page == "Executive overview":
    st.subheader("Business overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sales transactions", f"{eda.get('rows', 0):,}")
    k2.metric("Identified customers", f"{eda.get('customers', 0):,}")
    k3.metric("Invoices", f"{eda.get('invoices', 0):,}")
    k4.metric("Countries", f"{eda.get('countries', 0):,}")
    st.info(overview.get("sales_value_note", "Currency is not verified."))
    try:
        trends = api_get("/api/v1/trends")
        trend_df = pd.DataFrame(trends["data"])
        if not trend_df.empty:
            countries = trends["countries"]
            selected = st.selectbox("Market", countries, index=0)
            view = trend_df.loc[trend_df["Country"] == selected]
            st.plotly_chart(
                px.line(view, x="year_month", y="invoices", markers=True,
                        title=f"Monthly invoice activity · {selected}"),
                use_container_width=True,
            )
            st.plotly_chart(
                px.line(view, x="year_month", y="customers", markers=True,
                        title=f"Monthly active customers · {selected}"),
                use_container_width=True,
            )
    except Exception as exc:
        st.warning(f"Trend data unavailable: {exc}")
    profiles = pd.DataFrame(overview.get("segment_profiles", []))
    if not profiles.empty:
        st.subheader("Customer segment profiles")
        st.dataframe(profiles, use_container_width=True, hide_index=True)
    countries = pd.DataFrame(overview.get("country_summary", []))
    if not countries.empty:
        st.subheader("Market activity")
        st.caption("Sales values are shown in source units and must not be compared across countries.")
        st.dataframe(countries.sort_values("invoices", ascending=False), use_container_width=True, hide_index=True)

elif page == "Customer intelligence":
    st.subheader("Customer explorer")
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Customer ID contains", placeholder="Search by customer ID")
    country = c2.text_input("Country filter", placeholder="Optional country name")
    segment = st.selectbox("Segment", ["All"] + [str(i) for i in range(5)] + ["-1"])
    params = {"limit": 200}
    if query:
        params["q"] = query
    if country:
        params["country"] = country
    if segment != "All":
        params["segment_id"] = int(segment)
    try:
        result = api_get("/api/v1/customers", params)
        customers = pd.DataFrame(result["data"])
        st.caption(f"{result['total']:,} matching customers · showing up to 200")
        if not customers.empty:
            st.dataframe(customers, use_container_width=True, hide_index=True)
            ids = customers["Customer ID"].astype(str).tolist()
            selected_id = st.selectbox("Inspect customer", ids)
            detail = api_get(f"/api/v1/customers/{selected_id}")["customer"]
            st.json(detail)
        else:
            st.info("No customers match these filters.")
    except Exception as exc:
        show_api_error(exc)

elif page == "Retention & CLV":
    st.subheader("Customer retention and value diagnostics")
    left, right = st.columns(2)
    try:
        clv = api_get("/api/v1/clv")
        with left:
            st.markdown("#### BG/NBD purchase-frequency model")
            st.metric("Holdout MAE", f"{clv['holdout_purchase_day_mae']:.3f}"
                      if clv.get("holdout_purchase_day_mae") is not None else "N/A")
            st.metric("Customers scored", f"{clv.get('holdout_customers_scored', 0):,}")
            st.json(clv)
    except Exception as exc:
        with left:
            st.warning(f"CLV diagnostics unavailable: {exc}")
    try:
        survival = api_get("/api/v1/survival")
        with right:
            st.markdown("#### Purchase-active survival")
            st.json(survival["diagnostics"])
        curve = pd.DataFrame(survival["curve"])
        if not curve.empty:
            st.plotly_chart(
                px.line(curve, x="duration_days", y="survival_probability",
                        title="Kaplan–Meier purchase-active survival"),
                use_container_width=True,
            )
    except Exception as exc:
        with right:
            st.warning(f"Survival output unavailable: {exc}")
    try:
        cohorts = api_get("/api/v1/cohorts")
        st.markdown("#### Cohort retention")
        st.json(cohorts["summary"])
        cohort_df = pd.DataFrame(cohorts["retention"])
        if not cohort_df.empty:
            st.plotly_chart(
                px.line(cohort_df, x="cohort_age_month", y="retention", color="cohort_month",
                        title="Observed retention by cohort age"),
                use_container_width=True,
            )
    except Exception as exc:
        st.warning(f"Cohort data unavailable: {exc}")
    st.caption("BG/NBD predicts purchase occasions, not revenue or profit. Monetary estimates are not currency-normalised.")

elif page == "Models & monitoring":
    st.subheader("Predictive performance")
    try:
        models = api_get("/api/v1/models")
        st.markdown("#### Rolling temporal evaluation")
        st.json(models.get("rolling_backtest", {}))
        st.markdown("#### Boosted model benchmarks")
        st.json(models.get("boosted_models", {}))
    except Exception as exc:
        st.warning(f"Model reports unavailable: {exc}")
    try:
        monitor = api_get("/api/v1/monitoring")
        st.markdown("#### Data and feature monitoring")
        drift = monitor.get("feature_drift", {})
        if drift:
            st.dataframe(pd.DataFrame(drift).T, use_container_width=True)
        st.json(monitor.get("recency_drift_guidance", {}))
    except Exception as exc:
        st.warning(f"Monitoring report unavailable: {exc}")
    st.warning("Temporal validation is observational. Model performance does not establish causal campaign impact.")

elif page == "Data quality":
    st.subheader("Source and processing quality")
    st.json(quality)
    try:
        metadata = api_get("/api/v1/metadata")
        st.markdown("#### Definitions and safeguards")
        st.json(metadata)
    except Exception as exc:
        st.warning(f"Metadata unavailable: {exc}")

st.divider()
st.caption("RetailGrowth Intelligence · Portfolio research application · UCI Online Retail II")
