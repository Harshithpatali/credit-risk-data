"""Hydrate Hugging Face analytics and smoke-test the Django dashboard API."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Explicitly hydrate into a clean temporary directory before Django starts.
os.environ["HF_S3_SYNC_ON_STARTUP"] = "false"
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "retailgrowth_django.settings")

import django
django.setup()
from django.test import Client, override_settings

from retailgrowth.data.storage import download_analytics


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="retailgrowth-hf-django-") as directory:
        root = Path(directory)
        result = download_analytics(root)
        assert result["status"] == "downloaded_and_verified", result
        assert result["files_downloaded"] >= 1, result

        required = [
            "reports/eda/eda_summary.json",
            "reports/eda/monthly_trends_by_country.csv",
            "reports/segment_profiles.csv",
            "data/interim/quality_audit.json",
            "data/processed/customer_segments.parquet",
            "models/evaluation.json",
            "reports/hf_analytics_manifest.json",
        ]
        missing = [item for item in required if not (root / item).is_file()]
        assert not missing, f"Hydration missing required files: {missing}"

        endpoints = [
            ("/health", {}), ("/ready", {}), ("/api/v1/overview", {}),
            ("/api/v1/quality", {}), ("/api/v1/trends", {}),
            ("/api/v1/segments", {}), ("/api/v1/customers", {"limit": 5}),
            ("/api/v1/models", {}), ("/api/v1/clv", {}),
            ("/api/v1/survival", {}), ("/api/v1/cohorts", {}),
            ("/api/v1/monitoring", {}), ("/api/v1/products", {"limit": 5}),
            ("/api/v1/metadata", {}),
        ]
        with override_settings(RETAILGROWTH_DATA_ROOT=root):
            client = Client()
            ready = client.get("/ready")
            assert ready.status_code == 200, ready.content[:1000]
            ready_body = ready.json()
            assert ready_body["status"] == "ready", ready_body
            assert ready_body["storage"] == "huggingface", ready_body
            assert ready_body["analytics_files"] >= 1, ready_body

            for path, params in endpoints:
                response = client.get(path, params)
                assert response.status_code == 200, (
                    f"{path} returned {response.status_code}: {response.content[:1000]!r}"
                )
                print(f"Django API verified: GET {path} -> {response.status_code}")

            customers = client.get("/api/v1/customers", {"limit": 1}).json()["data"]
            assert customers, "Customer endpoint returned no rows after hydration."
            customer_id = str(customers[0]["Customer ID"])
            detail = client.get(f"/api/v1/customers/{customer_id}")
            assert detail.status_code == 200, detail.content[:1000]
            print(f"Django API verified: GET /api/v1/customers/{customer_id} -> 200")

        print({
            "status": "django_hydration_and_api_verified",
            "files_downloaded": result["files_downloaded"],
            "storage": "huggingface",
            "api_endpoints_verified": 14,
        })


if __name__ == "__main__":
    main()
