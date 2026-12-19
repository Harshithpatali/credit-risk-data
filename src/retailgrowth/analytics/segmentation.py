"""RFM customer segmentation and interpretable cluster profiles."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def segment_customers(snapshot:pd.DataFrame,clusters:int=5)->pd.DataFrame:
    cols=["recency_days","frequency_invoices","monetary_revenue"]
    data=snapshot.copy()
    if len(data)<clusters:
        raise ValueError("Customer count must be at least the requested cluster count.")
    values=data[cols].clip(lower=0).copy()
    for col in ("frequency_invoices","monetary_revenue"):
        values[col]=values[col].clip(upper=values[col].quantile(.99))
        values[col]=np.log1p(values[col])
    matrix=StandardScaler().fit_transform(values)
    data["segment_id"]=KMeans(n_clusters=clusters,n_init=20,random_state=42).fit_predict(matrix)
    return data

def segment_profiles(segmented:pd.DataFrame)->pd.DataFrame:
    return segmented.groupby("segment_id",as_index=False).agg(
      customers=("Customer ID","nunique"),median_recency_days=("recency_days","median"),
      mean_orders=("frequency_invoices","mean"),mean_revenue=("monetary_revenue","mean"),
      repeat_rate_90d=("repeat_purchase_90d","mean"))
