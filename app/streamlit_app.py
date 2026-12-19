"""Interactive dashboard for generated RetailGrowth artefacts."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="RetailGrowth Intelligence",page_icon="🛍️",layout="wide")
st.title("RetailGrowth Intelligence")
st.caption("Customer, revenue, retention and product intelligence | UCI Online Retail II")

def read_json(path:Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

quality=read_json(Path("data/interim/quality_audit.json"))
eda=read_json(Path("reports/eda/eda_summary.json"))
evaluation=read_json(Path("models/evaluation.json"))
if eda is None:
    st.warning("No pipeline outputs found. Configure bucket credentials and run the pipeline.")
    st.code("python -m retailgrowth.pipeline",language="bash")
    st.stop()
a,b,c,d=st.columns(4)
a.metric("Sales lines",f"{eda['rows']:,}")
b.metric("Customers",f"{eda['customers']:,}")
c.metric("Invoices",f"{eda['invoices']:,}")
d.metric("Gross sales value",f"{eda['gross_sales_value']:,.2f}")
st.caption(f"Observed dates: {eda['date_min']} to {eda['date_max']}. Source currency is unchanged; no FX conversion.")
overview,quality_tab,segments,baskets,models=st.tabs(["Overview","Data quality","Customer segments","Product affinity","Model evaluation"])
with overview:
    path=Path("reports/eda/monthly_trends.csv")
    if path.exists():
        frame=pd.read_csv(path)
        st.plotly_chart(px.line(frame,x="year_month",y="revenue",title="Monthly sales value"),use_container_width=True)
    path=Path("reports/eda/top_countries.csv")
    if path.exists():
        frame=pd.read_csv(path)
        st.plotly_chart(px.bar(frame,x="Country",y="revenue",title="Top countries by sales"),use_container_width=True)
with quality_tab:
    st.json(quality or {"status":"quality audit unavailable"})
with segments:
    path=Path("reports/segment_profiles.csv")
    if path.exists():
        frame=pd.read_csv(path)
        st.dataframe(frame,use_container_width=True)
        st.plotly_chart(px.scatter(frame,x="median_recency_days",y="mean_revenue",size="customers",color="segment_id"),use_container_width=True)
    else:
        st.info("Run the pipeline to generate customer segments.")
with baskets:
    path=Path("reports/product_affinity.csv")
    if path.exists():
        st.dataframe(pd.read_csv(path).head(50),use_container_width=True)
    else:
        st.info("Run the pipeline to generate product affinity.")
with models:
    st.json(evaluation or {"status":"model evaluation unavailable"})
    st.warning("Interpret metrics with the temporal cutoff, class balance and baseline comparison. This is not causal evidence.")
st.caption("Observational transactions support descriptive and predictive analysis, not causal campaign claims.")
