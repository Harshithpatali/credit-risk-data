"""Automated, reproducible exploratory data analysis."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px

def run_eda(transactions:pd.DataFrame,output_dir:Path)->dict:
    output_dir.mkdir(parents=True,exist_ok=True)
    data=transactions.copy()
    data["year_month"]=data["InvoiceDate"].dt.to_period("M").astype(str)
    monthly=data.groupby("year_month",as_index=False).agg(revenue=("LineRevenue","sum"),
      invoices=("Invoice","nunique"),customers=("Customer ID","nunique"),units=("Quantity","sum"))
    country=data.groupby("Country",as_index=False).agg(revenue=("LineRevenue","sum"),
      customers=("Customer ID","nunique")).sort_values("revenue",ascending=False).head(20) if "Country" in data else pd.DataFrame()
    product=data.groupby("Description",as_index=False).agg(revenue=("LineRevenue","sum"),
      units=("Quantity","sum")).sort_values("revenue",ascending=False).head(20)
    monthly.to_csv(output_dir/"monthly_trends.csv",index=False)
    country.to_csv(output_dir/"top_countries.csv",index=False)
    product.to_csv(output_dir/"top_products.csv",index=False)
    px.line(monthly,x="year_month",y="revenue",title="Monthly sales value").write_html(output_dir/"monthly_revenue.html")
    if not country.empty:
        px.bar(country,x="Country",y="revenue",title="Top countries by sales").write_html(output_dir/"country_revenue.html")
    report={"rows":int(len(data)),"date_min":str(data["InvoiceDate"].min()),
      "date_max":str(data["InvoiceDate"].max()),"customers":int(data["Customer ID"].nunique()),
      "invoices":int(data["Invoice"].nunique()),"products":int(data["StockCode"].nunique()),
      "countries":int(data["Country"].nunique()) if "Country" in data else None,
      "gross_sales_value":float(data["LineRevenue"].sum()),
      "median_line_revenue":float(data["LineRevenue"].median())}
    (output_dir/"eda_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
