"""Download the source workbook from the Hugging Face S3-compatible bucket."""
from __future__ import annotations
import os
from pathlib import Path
import boto3
from botocore.config import Config
from retailgrowth.config import RAW_DATA_DIR

def download_source(destination: Path | None = None) -> Path:
    destination = destination or RAW_DATA_DIR / "online_retail_II.xlsx"
    destination.parent.mkdir(parents=True, exist_ok=True)
    endpoint, access, secret = (os.getenv(k) for k in ("HF_S3_ENDPOINT_URL","HF_S3_ACCESS_KEY_ID","HF_S3_SECRET_ACCESS_KEY"))
    if not all((endpoint, access, secret)):
        raise RuntimeError("Set HF_S3_ENDPOINT_URL, HF_S3_ACCESS_KEY_ID and HF_S3_SECRET_ACCESS_KEY.")
    bucket = os.getenv("HF_S3_BUCKET", "credit-risk-storage")
    prefix = os.getenv("HF_S3_PREFIX", "retailgrowth/uci-online-retail-ii").strip("/")
    client = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=access,
        aws_secret_access_key=secret, region_name=os.getenv("HF_S3_REGION","us-east-1"),
        config=Config(s3={"addressing_style":"path"}))
    client.download_file(bucket, f"{prefix}/online_retail_II.xlsx", str(destination))
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError("Downloaded workbook is missing or empty.")
    return destination
