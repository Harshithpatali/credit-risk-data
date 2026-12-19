"""Hydrate Hugging Face analytics and smoke-test FastAPI endpoints."""
import os,tempfile
from pathlib import Path
os.environ["HF_S3_SYNC_ON_STARTUP"]="false"
from fastapi.testclient import TestClient
from retailgrowth.data.storage import download_analytics
from retailgrowth import api

def main():
 with tempfile.TemporaryDirectory(prefix="retailgrowth-hf-fastapi-") as d:
  root=Path(d); result=download_analytics(root)
  assert result["status"]=="downloaded_and_verified" and result["files_downloaded"]>=1,result
  required=["reports/eda/eda_summary.json","reports/eda/monthly_trends_by_country.csv","reports/segment_profiles.csv","data/interim/quality_audit.json","data/processed/customer_segments.parquet","models/evaluation.json","reports/hf_analytics_manifest.json"]
  missing=[p for p in required if not (root/p).is_file()]
  assert not missing,f"Hydration missing: {missing}"
  api.DATA_ROOT=root
  checks=[("/health",{}),("/ready",{}),("/api/v1/overview",{}),("/api/v1/quality",{}),("/api/v1/trends",{}),("/api/v1/segments",{}),("/api/v1/customers",{"limit":5}),("/api/v1/models",{}),("/api/v1/clv",{}),("/api/v1/survival",{}),("/api/v1/cohorts",{}),("/api/v1/monitoring",{}),("/api/v1/products",{"limit":5}),("/api/v1/metadata",{})]
  with TestClient(api.app) as c:
   ready=c.get("/ready"); assert ready.status_code==200 and ready.json()["status"]=="ready",ready.text
   assert ready.json()["storage"]=="huggingface"
   for path,params in checks:
    r=c.get(path,params=params); assert r.status_code==200,f"{path}: {r.status_code}: {r.text[:1000]}"
    print(f"FastAPI verified: GET {path} -> {r.status_code}")
   rows=c.get("/api/v1/customers",params={"limit":1}).json()["data"]; assert rows
   cid=str(rows[0]["Customer ID"]); r=c.get(f"/api/v1/customers/{cid}"); assert r.status_code==200,r.text
  print({"status":"fastapi_hydration_and_api_verified","files_downloaded":result["files_downloaded"],"api_endpoints_verified":14})
if __name__=="__main__":main()
