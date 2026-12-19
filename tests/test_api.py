import os
import tempfile
from pathlib import Path

os.environ.setdefault("HF_S3_SYNC_ON_STARTUP", "false")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "retailgrowth_django.settings")

import django
django.setup()

from django.test import Client, SimpleTestCase, override_settings


class DjangoApiTests(SimpleTestCase):
    def setUp(self):
        self.client = Client()

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_metadata_endpoint_documents_scope(self):
        response = self.client.get("/api/v1/metadata")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["prediction_horizon_days"], 90)
        self.assertIn("not causal", body["model_scope"].lower())

    def test_customer_limit_validation(self):
        response = self.client.get("/api/v1/products?limit=101")
        self.assertEqual(response.status_code, 400)
