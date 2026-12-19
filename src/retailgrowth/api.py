"""FastAPI read-only service for RetailGrowth dashboard artefacts."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from retailgrowth.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
MANIFEST_NAME = os.getenv("RETAILGROWTH_MANIFEST", "manifest.json")
MANIFEST_KEY = os.getenv("HF_S3_MANIFEST_KEY", "").strip()
HYDRATE_ON_STARTUP = os.getenv("HYDRATE_ARTIFACTS_ON_STARTUP", "true").lower() in {
    "1", "true", "yes"
}

# Keep the dashboard's existing artifact names and JSON/row response shapes.
DASHBOARD_ARTIFACTS: dict[str, Path] = {
    "quality": DATA_DIR / "interim" / "quality_audit.json",
    "eda": REPORTS_DIR / "eda" / "eda_summary.json",
    "monthly_trends": REPORTS_DIR / "eda" / "monthly_trends.csv",
    "top_countries": REPORTS_DIR / "eda" / "top_countries.csv",
    "top_products": REPORTS_DIR / "eda" / "top_products.csv",
    "segment_profiles": REPORTS_DIR / "segment_profiles.csv",
    "product_affinity": REPORTS_DIR / "product_affinity.csv",
    "evaluation": MODELS_DIR / "evaluation.json",
}

ARTIFACT_OBJECT_KEYS: dict[str, str] = {
    "quality": "data/interim/quality_audit.json",
    "eda": "reports/eda/eda_summary.json",
    "monthly_trends": "reports/eda/monthly_trends.csv",
    "top_countries": "reports/eda/top_countries.csv",
    "top_products": "reports/eda/top_products.csv",
    "segment_profiles": "reports/segment_profiles.csv",
    "product_affinity": "reports/product_affinity.csv",
    "evaluation": "models/evaluation.json",
}


def _s3_client():
    endpoint = os.getenv("HF_S3_ENDPOINT_URL")
    access = os.getenv("HF_S3_ACCESS_KEY_ID")
    secret = os.getenv("HF_S3_SECRET_ACCESS_KEY")
    if not all((endpoint, access, secret)):
        raise RuntimeError(
            "Set HF_S3_ENDPOINT_URL, HF_S3_ACCESS_KEY_ID and "
            "HF_S3_SECRET_ACCESS_KEY to enable bucket hydration."
        )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        region_name=os.getenv("HF_S3_REGION", "us-east-1"),
        config=Config(s3={"addressing_style": "path"}),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_artifact_path(relative_path: str) -> Path:
    # Resolve under the configured data/report/model roots so Render can use
    # a writable temporary directory without changing application contracts.
    raw = Path(relative_path)
    if raw.is_absolute():
        candidate = raw.resolve()
    else:
        parts = raw.parts
        if parts and parts[0] == "data":
            candidate = (DATA_DIR / Path(*parts[1:])).resolve()
        elif parts and parts[0] in {"reports", "models"}:
            base = REPORTS_DIR if parts[0] == "reports" else MODELS_DIR
            candidate = (base.parent / raw).resolve() if base.name == parts[0] else (base / Path(*parts[1:])).resolve()
        else:
            candidate = (PROJECT_ROOT / raw).resolve()

    allowed_roots = [PROJECT_ROOT.resolve(), DATA_DIR.resolve(), REPORTS_DIR.resolve(), MODELS_DIR.resolve()]
    if not any(candidate == root or root in candidate.parents for root in allowed_roots):
        raise ValueError(f"Manifest path escapes configured artefact directories: {relative_path}")
    return candidate


def hydrate_artifacts() -> dict[str, Any]:
    """Download manifest-declared files and verify their size and SHA-256."""
    bucket = os.getenv("HF_S3_BUCKET")
    prefix = os.getenv("HF_S3_PREFIX", "retailgrowth/uci-online-retail-ii").strip("/")
    if not bucket:
        raise RuntimeError("HF_S3_BUCKET is required for bucket hydration.")
    client = _s3_client()
    manifest_key = MANIFEST_KEY or f"{prefix}/{MANIFEST_NAME}"
    manifest_obj = client.get_object(Bucket=bucket, Key=manifest_key)
    manifest = json.loads(manifest_obj["Body"].read().decode("utf-8"))
    entries = manifest.get("artifacts", manifest)
    if not isinstance(entries, dict):
        raise ValueError("Manifest must contain an 'artifacts' object.")

    verified: dict[str, Any] = {}
    for name, metadata in entries.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid manifest entry for {name}.")
        relative_path = metadata.get("path") or ARTIFACT_OBJECT_KEYS.get(name)
        object_key = metadata.get("key") or (
            f"{prefix}/{relative_path}" if relative_path else None
        )
        expected_hash = metadata.get("sha256")
        expected_size = metadata.get("size")
        if not relative_path or not object_key or not expected_hash or expected_size is None:
            raise ValueError(
                f"Manifest entry '{name}' requires path, key, sha256 and size."
            )

        destination = _safe_artifact_path(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            client.download_file(bucket, object_key, str(temporary))
            actual_size = temporary.stat().st_size
            actual_hash = _sha256(temporary)
            if actual_size != int(expected_size):
                raise ValueError(
                    f"Size mismatch for {name}: expected {expected_size}, got {actual_size}."
                )
            if actual_hash.lower() != str(expected_hash).lower():
                raise ValueError(f"SHA-256 mismatch for {name}.")
            temporary.replace(destination)
            verified[name] = {
                "path": str(destination),
                "size": actual_size,
                "sha256": actual_hash,
                "verified": True,
            }
        finally:
            temporary.unlink(missing_ok=True)
    return {"manifest_key": manifest_key, "verified": verified}


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Artefact not available: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Unable to read JSON artefact %s", path)
        raise HTTPException(status_code=500, detail=f"Invalid artefact: {path.name}") from exc


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Artefact not available: {path.name}")
    try:
        import pandas as pd

        return json.loads(pd.read_csv(path).to_json(orient="records", date_format="iso"))
    except Exception as exc:
        logger.exception("Unable to read CSV artefact %s", path)
        raise HTTPException(status_code=500, detail=f"Invalid artefact: {path.name}") from exc


def readiness_report() -> dict[str, Any]:
    checks = {
        name: {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
        }
        for name, path in DASHBOARD_ARTIFACTS.items()
    }
    missing = [name for name, result in checks.items() if not result["exists"]]
    credentials_present = all(
        os.getenv(key)
        for key in (
            "HF_S3_ENDPOINT_URL",
            "HF_S3_ACCESS_KEY_ID",
            "HF_S3_SECRET_ACCESS_KEY",
            "HF_S3_BUCKET",
        )
    )
    return {
        "status": "ready" if not missing else "not_ready",
        "artifacts": checks,
        "missing_artifacts": missing,
        "bucket_credentials_configured": credentials_present,
        "manifest_configured": bool(MANIFEST_KEY or MANIFEST_NAME),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    if HYDRATE_ON_STARTUP and os.getenv("HF_S3_BUCKET"):
        try:
            result = hydrate_artifacts()
            logger.info("Hydrated and verified %d artefacts", len(result["verified"]))
        except Exception:
            # Keep health/readiness reachable and expose incomplete hydration in /ready.
            logger.exception("Startup artefact hydration failed")
    yield


app = FastAPI(
    title="RetailGrowth Intelligence API",
    version="0.1.0",
    description="Read-only JSON API for the RetailGrowth Streamlit dashboard.",
    lifespan=lifespan,
)


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", tags=["operations"])
def ready():
    report = readiness_report()
    if report["status"] != "ready":
        return JSONResponse(status_code=503, content=report)
    return report


@app.get("/api/v1/quality", tags=["dashboard"])
def quality():
    return _read_json(DASHBOARD_ARTIFACTS["quality"])


@app.get("/api/v1/eda", tags=["dashboard"])
def eda():
    return _read_json(DASHBOARD_ARTIFACTS["eda"])


@app.get("/api/v1/evaluation", tags=["dashboard"])
def evaluation():
    return _read_json(DASHBOARD_ARTIFACTS["evaluation"])


@app.get("/api/v1/monthly-trends", tags=["dashboard"])
def monthly_trends():
    return _read_csv(DASHBOARD_ARTIFACTS["monthly_trends"])


@app.get("/api/v1/top-countries", tags=["dashboard"])
def top_countries():
    return _read_csv(DASHBOARD_ARTIFACTS["top_countries"])


@app.get("/api/v1/top-products", tags=["dashboard"])
def top_products():
    return _read_csv(DASHBOARD_ARTIFACTS["top_products"])


@app.get("/api/v1/segment-profiles", tags=["dashboard"])
def segment_profiles():
    return _read_csv(DASHBOARD_ARTIFACTS["segment_profiles"])


@app.get("/api/v1/product-affinity", tags=["dashboard"])
def product_affinity():
    return _read_csv(DASHBOARD_ARTIFACTS["product_affinity"])


@app.get("/api/v1/dashboard", tags=["dashboard"])
def dashboard():
    return {
        "quality": _read_json(DASHBOARD_ARTIFACTS["quality"]),
        "eda": _read_json(DASHBOARD_ARTIFACTS["eda"]),
        "evaluation": _read_json(DASHBOARD_ARTIFACTS["evaluation"]),
        "monthly_trends": _read_csv(DASHBOARD_ARTIFACTS["monthly_trends"]),
        "top_countries": _read_csv(DASHBOARD_ARTIFACTS["top_countries"]),
        "top_products": _read_csv(DASHBOARD_ARTIFACTS["top_products"]),
        "segment_profiles": _read_csv(DASHBOARD_ARTIFACTS["segment_profiles"]),
        "product_affinity": _read_csv(DASHBOARD_ARTIFACTS["product_affinity"]),
    }


@app.post("/admin/hydrate", tags=["operations"])
def hydrate():
    """Manually hydrate verified files; restrict this endpoint before public exposure."""
    try:
        result = hydrate_artifacts()
    except Exception as exc:
        logger.exception("Manual artefact hydration failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "hydrated", **result}
