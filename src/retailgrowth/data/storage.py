"""Synchronise generated analytics artefacts with the Hugging Face S3 bucket."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import boto3
from botocore.config import Config

DEFAULT_PREFIX = "retailgrowth/analytics/latest"
SYNC_DIRS = ("reports", "models", "data/interim", "data/processed")


def _client():
    endpoint = os.getenv("HF_S3_ENDPOINT_URL")
    access = os.getenv("HF_S3_ACCESS_KEY_ID")
    secret = os.getenv("HF_S3_SECRET_ACCESS_KEY")
    if not all((endpoint, access, secret)):
        raise RuntimeError(
            "HF storage requires HF_S3_ENDPOINT_URL, HF_S3_ACCESS_KEY_ID and "
            "HF_S3_SECRET_ACCESS_KEY."
        )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        region_name=os.getenv("HF_S3_REGION", "us-east-1"),
        config=Config(s3={"addressing_style": "path"}),
    )


def _bucket() -> str:
    value = os.getenv("HF_S3_BUCKET")
    if not value:
        raise RuntimeError("HF_S3_BUCKET is required for analytics artefact storage.")
    return value


def _prefix() -> str:
    return os.getenv("HF_S3_ANALYTICS_PREFIX", DEFAULT_PREFIX).strip("/")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files(root: Path, directories: Iterable[str]) -> list[Path]:
    found: list[Path] = []
    for relative in directories:
        folder = root / relative
        if folder.exists():
            found.extend(path for path in folder.rglob("*") if path.is_file())
    return sorted(found)


def upload_analytics(root: Path) -> dict:
    """Upload reports, fitted models and curated datasets; exclude raw source files."""
    root = root.resolve()
    client, bucket, prefix = _client(), _bucket(), _prefix()
    files = _files(root, SYNC_DIRS)
    if not files:
        raise RuntimeError("No analytics outputs found; run the pipeline before syncing.")
    manifest = {
        "project": "RetailGrowth Intelligence",
        "dataset": "UCI Online Retail II",
        "prefix": prefix,
        "files": [],
    }
    for path in files:
        relative = path.relative_to(root).as_posix()
        key = f"{prefix}/{relative}"
        client.upload_file(str(path), bucket, key)
        head = client.head_object(Bucket=bucket, Key=key)
        size = path.stat().st_size
        if head.get("ContentLength") != size:
            raise RuntimeError(f"Upload verification failed for {relative}.")
        manifest["files"].append({
            "path": relative,
            "key": key,
            "size_bytes": size,
            "sha256": _sha256(path),
        })
        print(f"Verified hf://buckets/{bucket}/{key} ({size:,} bytes)")
    manifest_path = root / "reports" / "hf_analytics_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_key = f"{prefix}/reports/hf_analytics_manifest.json"
    client.upload_file(str(manifest_path), bucket, manifest_key)
    head = client.head_object(Bucket=bucket, Key=manifest_key)
    if head.get("ContentLength") != manifest_path.stat().st_size:
        raise RuntimeError("Analytics manifest upload verification failed.")
    return {"status": "uploaded_and_verified", "bucket": bucket, "prefix": prefix,
            "files_uploaded": len(files) + 1, "manifest_key": manifest_key}


def download_analytics(root: Path) -> dict:
    """Download the latest curated analytics artefacts to the application data root."""
    root = root.resolve()
    client, bucket, prefix = _client(), _bucket(), _prefix()
    manifest_key = f"{prefix}/reports/hf_analytics_manifest.json"
    response = client.get_object(Bucket=bucket, Key=manifest_key)
    manifest = json.loads(response["Body"].read().decode("utf-8"))
    # Persist the manifest locally as well: the API readiness endpoint uses it
    # to distinguish verified Hugging Face hydration from local-only files.
    manifest_path = root / "reports" / "hf_analytics_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    downloaded = 0
    for item in manifest.get("files", []):
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe path in Hugging Face manifest: {relative}")
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, item["key"], str(destination))
        if destination.stat().st_size != int(item["size_bytes"]):
            raise RuntimeError(f"Downloaded size mismatch for {relative}.")
        if _sha256(destination) != item["sha256"]:
            raise RuntimeError(f"Downloaded checksum mismatch for {relative}.")
        downloaded += 1
    return {"status": "downloaded_and_verified", "bucket": bucket, "prefix": prefix,
            "files_downloaded": downloaded}
