"""FastAPI read-only analytics API for RetailGrowth Intelligence."""
from __future__ import annotations
import json, logging, os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from retailgrowth.data.storage import download_analytics

logger=logging.getLogger("retailgrowth.api")
DATA_ROOT=Path(os.getenv("RETAILGROWTH_DATA_ROOT",".")).resolve()
def _path(relative:str)->Path: return DATA_ROOT/relative
def _json(relative:str,required:bool=False)->dict[str,Any]|None:
 p=_path(relative)
 if not p.is_file():
  if required: raise HTTPException(503,detail=f"Analytics output not available: {relative}")
  return {"status":"not_available","message":f"Analytics output not available: {relative}"}
 try: return json.loads(p.read_text(encoding="utf-8"))
 except (OSError,json.JSONDecodeError) as exc:
  if required: raise HTTPException(503,detail=f"Analytics output unreadable: {relative}") from exc
  return None
def _frame(relative:str,required:bool=False)->pd.DataFrame|None:
 p=_path(relative)
 if not p.is_file():
  if required: raise HTTPException(503,detail=f"Analytics output not available: {relative}")
  return pd.DataFrame()
 try: return pd.read_parquet(p) if p.suffix==".parquet" else pd.read_csv(p)
 except Exception as exc: raise HTTPException(503,detail=f"Analytics output unreadable: {relative}") from exc
def _records(frame:pd.DataFrame)->list[dict[str,Any]]:
 if frame.empty:return []
 return frame.astype(object).where(pd.notna(frame),None).to_dict(orient="records")
@asynccontextmanager
async def lifespan(_:FastAPI):
 if os.getenv("HF_S3_SYNC_ON_STARTUP","true").lower() in {"1","true","yes"}:
  try: logger.info("Hugging Face analytics hydration: %s",download_analytics(DATA_ROOT))
  except Exception: logger.exception("Hugging Face analytics hydration failed")
 yield
app=FastAPI(title="RetailGrowth Intelligence API",version="1.0.0",lifespan=lifespan)
origins=[x.strip() for x in os.getenv("CORS_ORIGINS","*").split(",") if x.strip()]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=origins!=["*"],allow_methods=["GET"],allow_headers=["*"])
@app.get("/")
def root(): return {"service":"RetailGrowth Intelligence API","docs":"/docs","health":"/health"}
@app.get("/health")
def health(): return {"status":"ok","service":"retailgrowth-fastapi"}
@app.get("/ready")
def readiness():
 required=["reports/eda/eda_summary.json","reports/eda/monthly_trends_by_country.csv","reports/segment_profiles.csv","data/interim/quality_audit.json","data/processed/customer_segments.parquet","models/evaluation.json"]
 missing=[x for x in required if not _path(x).is_file()]
 manifest=_json("reports/hf_analytics_manifest.json") or {}; files=manifest.get("files",[])
 return {"status":"ready" if not missing and files else "not_ready","missing_outputs":missing,"storage":"huggingface" if files else "local_or_unverified","analytics_files":len(files)}
@app.get("/api/v1/overview")
def overview():
 eda=_json("reports/eda/eda_summary.json",True); quality=_json("data/interim/quality_audit.json") or {}
 return {"eda":eda,"quality":quality,"segment_profiles":_records(_frame("reports/segment_profiles.csv")),"country_summary":_records(_frame("reports/eda/country_sales_value_not_comparable.csv")),"sales_value_note":"Monetary values are source units. Currency is not verified; do not compare or aggregate across countries."}
@app.get("/api/v1/quality")
def quality(): return _json("data/interim/quality_audit.json",True)
@app.get("/api/v1/trends")
def trends(country:str|None=None):
 f=_frame("reports/eda/monthly_trends_by_country.csv",True)
 if country:f=f.loc[f["Country"].astype(str)==country]
 f=f.sort_values(["Country","year_month"])
 return {"countries":sorted(f["Country"].dropna().astype(str).unique().tolist()),"data":_records(f)}
@app.get("/api/v1/segments")
def segments():
 p=_frame("reports/segment_profiles.csv",True); c=_frame("data/processed/customer_segments.parquet",True)
 return {"profiles":_records(p),"customers":int(c.shape[0])}
@app.get("/api/v1/customers")
def customers(q:str|None=None,country:str|None=None,segment_id:int|None=None,offset:int=Query(0,ge=0),limit:int=Query(50,ge=1,le=200)):
 f=_frame("data/processed/customer_segments.parquet",True)
 if q:f=f.loc[f["Customer ID"].astype(str).str.contains(q,case=False,regex=False)]
 if country:f=f.loc[f["country"].astype(str)==country]
 if segment_id is not None:f=f.loc[f["segment_id"]==segment_id]
 total=len(f); cols=[c for c in ["Customer ID","country","segment_id","recency_days","frequency_invoices","monetary_percentile_country","unique_products","repeat_purchase_90d"] if c in f.columns]
 return {"total":total,"offset":offset,"limit":limit,"data":_records(f[cols].iloc[offset:offset+limit])}
@app.get("/api/v1/customers/{customer_id}")
def customer_detail(customer_id:str):
 f=_frame("data/processed/customer_segments.parquet",True); selected=f.loc[f["Customer ID"].astype(str)==customer_id]
 if selected.empty:raise HTTPException(404,detail="Customer not found.")
 return {"customer":_records(selected.tail(1))[0]}
@app.get("/api/v1/models")
def models():return {"evaluation":_json("models/evaluation.json"),"rolling_backtest":_json("reports/rolling_backtest.json"),"boosted_models":_json("reports/boosted_model_benchmarks.json")}
@app.get("/api/v1/clv")
def clv():return _json("reports/clv_diagnostics.json")
@app.get("/api/v1/survival")
def survival():return {"diagnostics":_json("reports/survival_diagnostics.json"),"curve":_records(_frame("reports/customer_survival_curve.csv",True))}
@app.get("/api/v1/cohorts")
def cohorts():return {"summary":_json("reports/cohort_summary.json"),"retention":_records(_frame("reports/cohort_retention_long.csv",True))}
@app.get("/api/v1/monitoring")
def monitoring():return _json("reports/monitoring_report.json")
@app.get("/api/v1/products")
def products(limit:int=Query(25,ge=1,le=100)):return {"data":_records(_frame("reports/product_affinity.csv").head(limit))}
@app.get("/api/v1/metadata")
def metadata():return {"project":"RetailGrowth Intelligence","dataset":"UCI Online Retail II","currency_policy":"Unverified source currency; monetary values are not cross-country comparable.","prediction_horizon_days":90,"model_scope":"Observational repeat-purchase prediction; not causal campaign lift.","api_version":"1.0.0"}
