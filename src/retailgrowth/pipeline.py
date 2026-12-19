"""End-to-end RetailGrowth pipeline entry point."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from retailgrowth.analytics.basket import product_affinity
from retailgrowth.analytics.eda import run_eda
from retailgrowth.analytics.segmentation import segment_customers,segment_profiles
from retailgrowth.config import INTERIM_DATA_DIR,PROCESSED_DATA_DIR,RAW_DATA_DIR
from retailgrowth.data.preprocessing import clean_transactions
from retailgrowth.data.source import download_source
from retailgrowth.features.customer import build_customer_snapshot
from retailgrowth.models.customer_models import train_customer_models

def load_workbook(path:Path)->pd.DataFrame:
    workbook=pd.ExcelFile(path)
    return pd.concat([pd.read_excel(path,sheet_name=s) for s in workbook.sheet_names],ignore_index=True)

def run_pipeline(source_path:Path|None=None)->dict:
    for folder in (RAW_DATA_DIR,INTERIM_DATA_DIR,PROCESSED_DATA_DIR,Path("reports"),Path("models")):
        folder.mkdir(parents=True,exist_ok=True)
    source_path=source_path or download_source()
    raw=load_workbook(source_path)
    clean,audit=clean_transactions(raw)
    clean.to_parquet(INTERIM_DATA_DIR/"clean_transactions.parquet",index=False)
    (INTERIM_DATA_DIR/"quality_audit.json").write_text(json.dumps(audit,indent=2))
    eda=run_eda(clean,Path("reports/eda"))
    latest=clean["InvoiceDate"].max().normalize()
    cutoffs=[latest-pd.Timedelta(days=d) for d in (365,275,185)]
    snapshots=[build_customer_snapshot(clean,c,90) for c in cutoffs
      if (clean["InvoiceDate"]<=c).any() and (clean["InvoiceDate"]>c).any()]
    if len(snapshots)<2:
        raise ValueError("Insufficient date coverage for multiple temporal snapshots.")
    snapshot=pd.concat(snapshots,ignore_index=True)
    snapshot.to_parquet(PROCESSED_DATA_DIR/"customer_features.parquet",index=False)
    latest_snapshot=snapshot.loc[snapshot["cutoff_date"]==max(snapshot["cutoff_date"])]
    segmented=segment_customers(latest_snapshot)
    segmented.to_parquet(PROCESSED_DATA_DIR/"customer_segments.parquet",index=False)
    segment_profiles(segmented).to_csv(Path("reports/segment_profiles.csv"),index=False)
    product_affinity(clean).to_csv(Path("reports/product_affinity.csv"),index=False)
    evaluation=train_customer_models(snapshot,Path("models"))
    return {"quality":audit,"eda":eda,"evaluation":evaluation}

def main()->None:
    parser=argparse.ArgumentParser(description="Run RetailGrowth Intelligence pipeline.")
    parser.add_argument("--source",type=Path,help="Local Online Retail II workbook path.")
    args=parser.parse_args()
    print(json.dumps(run_pipeline(args.source),indent=2))

if __name__=="__main__":
    main()
