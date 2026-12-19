"""Schema-aware cleaning for UCI Online Retail II transactions."""
from __future__ import annotations
import pandas as pd
from retailgrowth.data.validation import validate_transaction_columns

ALIASES = {"Invoice":("Invoice","InvoiceNo"),"StockCode":("StockCode",),
"Description":("Description",),"Quantity":("Quantity",),"InvoiceDate":("InvoiceDate",),
"Price":("Price","UnitPrice"),"Customer ID":("Customer ID","CustomerID"),"Country":("Country",)}

def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame=frame.copy()
    rename={}
    for canonical,candidates in ALIASES.items():
        for candidate in candidates:
            if candidate in frame.columns:
                rename[candidate]=canonical
                break
    return frame.rename(columns=rename)

def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame,dict]:
    data=normalise_columns(frame)
    validate_transaction_columns(data)
    before=len(data)
    data["InvoiceDate"]=pd.to_datetime(data["InvoiceDate"],errors="coerce")
    data["Quantity"]=pd.to_numeric(data["Quantity"],errors="coerce")
    data["Price"]=pd.to_numeric(data["Price"],errors="coerce")
    data["Invoice"]=data["Invoice"].astype("string").str.strip()
    data["StockCode"]=data["StockCode"].astype("string").str.strip()
    data["Description"]=data["Description"].astype("string").str.strip()
    if "Customer ID" in data:
        data["Customer ID"]=pd.to_numeric(data["Customer ID"],errors="coerce").astype("Int64")
    data["LineRevenue"]=data["Quantity"]*data["Price"]
    duplicate_mask = data.duplicated()
    invoice_customer_counts = (
        data.dropna(subset=["Invoice", "Customer ID"])
        .groupby("Invoice")["Customer ID"].nunique()
    )
    positive_revenue = data.loc[
        data["Quantity"].gt(0) & data["Price"].gt(0), "Quantity"
    ] * data.loc[data["Quantity"].gt(0) & data["Price"].gt(0), "Price"]
    revenue_q99 = float(positive_revenue.quantile(0.99)) if len(positive_revenue) else None
    audit={"rows_input":int(before),"duplicate_rows":int(duplicate_mask.sum()),
      "duplicate_rate":float(duplicate_mask.mean()) if before else 0.0,
      "missing_invoice":int(data["Invoice"].isna().sum()),
      "missing_stock_code":int(data["StockCode"].isna().sum()),
      "missing_description":int(data["Description"].isna().sum()),
      "missing_quantity":int(data["Quantity"].isna().sum()),
      "missing_price":int(data["Price"].isna().sum()),
      "missing_invoice_date":int(data["InvoiceDate"].isna().sum()),
      "missing_customer_id":int(data["Customer ID"].isna().sum()) if "Customer ID" in data else before,
      "cancelled_invoice_rows":int(data["Invoice"].str.startswith("C",na=False).sum()),
      "nonpositive_quantity_rows":int((data["Quantity"]<=0).sum()),
      "nonpositive_price_rows":int((data["Price"]<=0).sum()),
      "invoices_with_multiple_customer_ids":int((invoice_customer_counts > 1).sum()),
      "positive_line_revenue_p99_source_units":revenue_q99,
      "positive_line_revenue_above_p99_rows":int((positive_revenue > revenue_q99).sum()) if revenue_q99 is not None else 0,
      "outlier_policy":"Flagged for investigation; positive high-value lines are not automatically removed."}
    data=data.drop_duplicates()
    valid=(data["InvoiceDate"].notna() & data["Invoice"].notna() & data["StockCode"].notna()
      & data["Quantity"].gt(0) & data["Price"].gt(0) & ~data["Invoice"].str.startswith("C",na=False))
    sales=data.loc[valid].copy()
    sales["LineRevenue"]=sales["Quantity"]*sales["Price"]
    sales["InvoiceDate"]=sales["InvoiceDate"].dt.tz_localize(None)
    audit["rows_sales_retained"]=int(len(sales))
    audit["rows_excluded"]=int(len(data)-len(sales))
    audit["retained_customer_rows"]=int(sales["Customer ID"].notna().sum()) if "Customer ID" in sales else 0
    return sales,audit
