"""Exploratory analysis with currency-safe sales reporting."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px

def run_eda(transactions: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = transactions.copy()
    data["year_month"] = data["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = data.groupby(["Country", "year_month"], dropna=False, as_index=False).agg(
        sales_value_source_units=("LineRevenue", "sum"),
        invoices=("Invoice", "nunique"), customers=("Customer ID", "nunique"),
        units=("Quantity", "sum"))
    country = data.groupby("Country", dropna=False, as_index=False).agg(
        sales_value_source_units=("LineRevenue", "sum"),
        customers=("Customer ID", "nunique"), invoices=("Invoice", "nunique"))
    product = data.groupby("Description", as_index=False).agg(
        sales_value_source_units=("LineRevenue", "sum"), units=("Quantity", "sum")
    ).sort_values("units", ascending=False).head(20)
    monthly.to_csv(output_dir / "monthly_trends_by_country.csv", index=False)
    country.to_csv(output_dir / "country_sales_value_not_comparable.csv", index=False)
    product.to_csv(output_dir / "top_products_by_units.csv", index=False)
    px.line(monthly, x="year_month", y="invoices", color="Country",
            title="Monthly invoices by country").write_html(output_dir / "monthly_invoices.html")
    report = {"rows": int(len(data)), "date_min": str(data["InvoiceDate"].min()),
        "date_max": str(data["InvoiceDate"].max()), "customers": int(data["Customer ID"].nunique()),
        "invoices": int(data["Invoice"].nunique()), "products": int(data["StockCode"].nunique()),
        "countries": int(data["Country"].nunique()),
        "sales_value_note": "LineRevenue is retained in source units; currencies are not identified or FX-normalised. Do not sum or compare monetary values across countries.",
        "sales_value_source_units_total_not_comparable": float(data["LineRevenue"].sum()),
        "median_line_value_source_units": float(data["LineRevenue"].median())}
    (output_dir / "eda_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
