"""Country-aware RFM segmentation using within-country monetary percentiles."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def segment_customers(snapshot: pd.DataFrame, clusters: int = 5) -> pd.DataFrame:
    data=snapshot.copy()
    data["segment_id"]=-1
    for country, idx in data.groupby("country", dropna=False).groups.items():
        part=data.loc[idx]
        k=min(clusters, len(part))
        if k < 2:
            continue
        values=part[["recency_days","frequency_invoices","monetary_percentile_country"]].clip(lower=0)
        values=values.copy()
        values["frequency_invoices"]=np.log1p(values["frequency_invoices"])
        matrix=StandardScaler().fit_transform(values)
        data.loc[idx,"segment_id"]=KMeans(n_clusters=k,n_init=20,random_state=42).fit_predict(matrix)
    return data

def segment_profiles(segmented: pd.DataFrame) -> pd.DataFrame:
    return segmented.groupby(["country","segment_id"],as_index=False).agg(
        customers=("Customer ID","nunique"),median_recency_days=("recency_days","median"),
        mean_orders=("frequency_invoices","mean"),
        median_monetary_percentile=("monetary_percentile_country","median"),
        repeat_rate_90d=("repeat_purchase_90d","mean"))
