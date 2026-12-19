import pandas as pd
from fastapi.testclient import TestClient
from retailgrowth import api

def client_at(tmp_path,monkeypatch):
 monkeypatch.setattr(api,"DATA_ROOT",tmp_path); monkeypatch.setenv("HF_S3_SYNC_ON_STARTUP","false")
 return TestClient(api.app)
def test_health_and_metadata(tmp_path,monkeypatch):
 with client_at(tmp_path,monkeypatch) as c:
  assert c.get("/health").json()["status"]=="ok"
  b=c.get("/api/v1/metadata").json(); assert b["prediction_horizon_days"]==90 and "not causal" in b["model_scope"]
def test_readiness_not_ready_without_files(tmp_path,monkeypatch):
 with client_at(tmp_path,monkeypatch) as c: assert c.get("/ready").json()["status"]=="not_ready"
def test_customer_routes_keep_contract(tmp_path,monkeypatch):
 p=tmp_path/"data/processed/customer_segments.parquet";p.parent.mkdir(parents=True)
 pd.DataFrame([{"Customer ID":123,"country":"UK","segment_id":1,"recency_days":4,"frequency_invoices":3,"monetary_percentile_country":.8,"unique_products":5,"repeat_purchase_90d":1}]).to_parquet(p,index=False)
 with client_at(tmp_path,monkeypatch) as c:
  assert c.get("/api/v1/customers",params={"country":"UK"}).json()["total"]==1
  assert c.get("/api/v1/customers/123").json()["customer"]["country"]=="UK"
  assert c.get("/api/v1/customers/999").status_code==404
def test_products_limit_validation(tmp_path,monkeypatch):
 with client_at(tmp_path,monkeypatch) as c: assert c.get("/api/v1/products?limit=101").status_code==422
def test_overview_requires_eda(tmp_path,monkeypatch):
 with client_at(tmp_path,monkeypatch) as c: assert c.get("/api/v1/overview").status_code==503
