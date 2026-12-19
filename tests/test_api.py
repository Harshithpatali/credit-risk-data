from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from retailgrowth import api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(api, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(api, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(api, "HYDRATE_ON_STARTUP", False)
    for name, path in api.DASHBOARD_ARTIFACTS.items():
        # DASHBOARD_ARTIFACTS is rebound below, preserving the production mapping.
        pass
    monkeypatch.setattr(
        api,
        "DASHBOARD_ARTIFACTS",
        {
            "quality": api.DATA_DIR / "interim" / "quality_audit.json",
            "eda": api.REPORTS_DIR / "eda" / "eda_summary.json",
            "monthly_trends": api.REPORTS_DIR / "eda" / "monthly_trends.csv",
            "top_countries": api.REPORTS_DIR / "eda" / "top_countries.csv",
            "top_products": api.REPORTS_DIR / "eda" / "top_products.csv",
            "segment_profiles": api.REPORTS_DIR / "segment_profiles.csv",
            "product_affinity": api.REPORTS_DIR / "product_affinity.csv",
            "evaluation": api.MODELS_DIR / "evaluation.json",
        },
    )
    for name, path in api.DASHBOARD_ARTIFACTS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text(json.dumps({"source": name}), encoding="utf-8")
        else:
            path.write_text("column,value\nexample,1\n", encoding="utf-8")
    return TestClient(api.app)


def test_health_is_available_without_artifacts(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_checks_all_dashboard_artifacts(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_readiness_fails_when_artifact_is_missing(client):
    api.DASHBOARD_ARTIFACTS["eda"].unlink()
    response = client.get("/ready")
    assert response.status_code == 503
    assert "eda" in response.json()["missing_artifacts"]


def test_json_routes_preserve_json_object_payloads(client):
    for route, key in (
        ("/api/v1/quality", "quality"),
        ("/api/v1/eda", "eda"),
        ("/api/v1/evaluation", "evaluation"),
    ):
        response = client.get(route)
        assert response.status_code == 200
        assert response.json() == {"source": key}


def test_csv_routes_return_list_of_row_objects(client):
    for route in (
        "/api/v1/monthly-trends",
        "/api/v1/top-countries",
        "/api/v1/top-products",
        "/api/v1/segment-profiles",
        "/api/v1/product-affinity",
    ):
        response = client.get(route)
        assert response.status_code == 200
        assert response.json() == [{"column": "example", "value": 1}]


def test_dashboard_aggregate_contract(client):
    response = client.get("/api/v1/dashboard")
    assert response.status_code == 200
    assert set(response.json()) == set(api.DASHBOARD_ARTIFACTS)


def test_manifest_hydration_verifies_checksum_and_size(tmp_path, monkeypatch):
    payload = b'{"hello":"retailgrowth"}'
    expected_hash = hashlib.sha256(payload).hexdigest()
    manifest = {
        "artifacts": {
            "eda": {
                "path": "reports/eda/eda_summary.json",
                "key": "prefix/reports/eda/eda_summary.json",
                "sha256": expected_hash,
                "size": len(payload),
            }
        }
    }
    calls = []

    class Body:
        def read(self):
            return json.dumps(manifest).encode()

    class FakeS3:
        def get_object(self, **kwargs):
            return {"Body": Body()}

        def download_file(self, bucket, key, destination):
            calls.append((bucket, key))
            from pathlib import Path

            Path(destination).write_bytes(payload)

    monkeypatch.setattr(api, "_s3_client", lambda: FakeS3())
    monkeypatch.setenv("HF_S3_BUCKET", "test-bucket")
    monkeypatch.setenv("HF_S3_PREFIX", "prefix")
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    result = api.hydrate_artifacts()
    output = tmp_path / "reports/eda/eda_summary.json"
    assert output.read_bytes() == payload
    assert result["verified"]["eda"]["sha256"] == expected_hash
    assert result["verified"]["eda"]["verified"] is True
    assert calls == [("test-bucket", "prefix/reports/eda/eda_summary.json")]


def test_manifest_rejects_checksum_mismatch(tmp_path, monkeypatch):
    payload = b"wrong bytes"
    manifest = {
        "artifacts": {
            "eda": {
                "path": "reports/eda/eda_summary.json",
                "key": "prefix/eda.json",
                "sha256": "0" * 64,
                "size": len(payload),
            }
        }
    }

    class Body:
        def read(self):
            return json.dumps(manifest).encode()

    class FakeS3:
        def get_object(self, **kwargs):
            return {"Body": Body()}

        def download_file(self, bucket, key, destination):
            from pathlib import Path

            Path(destination).write_bytes(payload)

    monkeypatch.setattr(api, "_s3_client", lambda: FakeS3())
    monkeypatch.setenv("HF_S3_BUCKET", "test-bucket")
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        api.hydrate_artifacts()
