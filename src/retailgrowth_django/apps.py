from django.apps import AppConfig
import os


class RetailGrowthConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "retailgrowth_django"

    def ready(self):
        enabled = os.getenv("HF_S3_SYNC_ON_STARTUP", "true").lower() in {"1", "true", "yes"}
        credentials = all(os.getenv(key) for key in (
            "HF_S3_ENDPOINT_URL", "HF_S3_ACCESS_KEY_ID",
            "HF_S3_SECRET_ACCESS_KEY", "HF_S3_BUCKET",
        ))
        if enabled and credentials:
            from pathlib import Path
            from retailgrowth.data.storage import download_analytics
            from django.conf import settings
            try:
                result = download_analytics(Path(settings.RETAILGROWTH_DATA_ROOT))
                print(f"Hugging Face analytics hydration: {result}")
            except Exception as exc:
                # Keep liveness available; /ready reports missing files if hydration failed.
                print(f"Hugging Face analytics hydration failed: {type(exc).__name__}: {exc}")
