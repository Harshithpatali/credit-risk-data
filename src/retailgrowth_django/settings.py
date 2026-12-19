"""Minimal production settings for the read-only analytics API."""
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[2]
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "retailgrowth-local-development-only-change-me")
DEBUG = os.getenv("DJANGO_DEBUG", "false").lower() in {"1", "true", "yes"}
ALLOWED_HOSTS = [host.strip() for host in os.getenv("DJANGO_ALLOWED_HOSTS", "*").split(",") if host.strip()]
ROOT_URLCONF = "retailgrowth_django.urls"
WSGI_APPLICATION = "retailgrowth_django.wsgi.application"
ASGI_APPLICATION = "retailgrowth_django.asgi.application"
INSTALLED_APPS = ["django.contrib.contenttypes", "retailgrowth_django.apps.RetailGrowthConfig"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
]
TEMPLATES = []
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
RETAILGROWTH_DATA_ROOT = Path(os.getenv("RETAILGROWTH_DATA_ROOT", str(BASE_DIR))).resolve()
