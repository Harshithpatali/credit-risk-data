from fastapi.testclient import TestClient

from retailgrowth.api import app


def test_health_endpoint():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metadata_endpoint_documents_scope():
    response = TestClient(app).get("/api/v1/metadata")
    assert response.status_code == 200
    body = response.json()
    assert body["prediction_horizon_days"] == 90
    assert "not causal" in body["model_scope"].lower()
