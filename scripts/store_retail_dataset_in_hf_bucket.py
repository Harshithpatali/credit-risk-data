from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import boto3
from botocore.config import Config

SOURCE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXPECTED_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
BUCKET = os.getenv("HF_S3_BUCKET", "credit-risk-storage")
PREFIX = "retailgrowth/uci-online-retail-ii"
NAMESPACE = os.getenv("HF_S3_NAMESPACE", "Harshith003")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    required = ("HF_S3_ACCESS_KEY_ID", "HF_S3_SECRET_ACCESS_KEY")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing required GitHub Actions secrets: " + ", ".join(missing))

    endpoint = os.getenv("HF_S3_ENDPOINT_URL", f"https://{NAMESPACE.lower()}.s3.hf.co")
    region = os.getenv("HF_S3_REGION", "us-east-1")
    config = Config(
        region_name=region,
        s3={"addressing_style": "path", "multipart_threshold": 256 * 1024 * 1024,
            "multipart_chunksize": 256 * 1024 * 1024},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ["HF_S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["HF_S3_SECRET_ACCESS_KEY"],
        config=config,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        work = Path(temp_dir)
        archive = work / "online_retail_ii.zip"
        request = urllib.request.Request(
            SOURCE_URL, headers={"User-Agent": "RetailGrowth-Intelligence/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)

        actual_hash = sha256(archive)
        if actual_hash != EXPECTED_SHA256:
            raise RuntimeError(
                f"Dataset checksum mismatch: expected {EXPECTED_SHA256}, got {actual_hash}"
            )

        with zipfile.ZipFile(archive) as zipped:
            members = [name for name in zipped.namelist() if not name.endswith("/")]
            if len(members) != 1 or Path(members[0]).name != "online_retail_II.xlsx":
                raise RuntimeError(f"Unexpected archive contents: {members}")
            extracted = work / "online_retail_II.xlsx"
            with zipped.open(members[0]) as source, extracted.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)

        metadata = work / "SOURCE.txt"
        metadata.write_text(
            "Dataset: Online Retail II\n"
            "Creator: Daqing Chen (2012)\n"
            "Source: https://archive.ics.uci.edu/dataset/502/online-retail-ii\n"
            "DOI: https://doi.org/10.24432/C5CG6D\n"
            "Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
            f"Archive SHA-256: {actual_hash}\n"
            "Storage path: hf://buckets/Harshith003/credit-risk-storage/retailgrowth/uci-online-retail-ii/\n",
            encoding="utf-8",
        )

        for local_file, key in (
            (archive, f"{PREFIX}/online_retail_ii.zip"),
            (extracted, f"{PREFIX}/online_retail_II.xlsx"),
            (metadata, f"{PREFIX}/SOURCE.txt"),
        ):
            s3.upload_file(str(local_file), BUCKET, key)
            print(f"Uploaded s3://{BUCKET}/{key} ({local_file.stat().st_size:,} bytes)")

        # Verify that all three objects exist with the expected sizes.
        for local_file, key in (
            (archive, f"{PREFIX}/online_retail_ii.zip"),
            (extracted, f"{PREFIX}/online_retail_II.xlsx"),
            (metadata, f"{PREFIX}/SOURCE.txt"),
        ):
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if head["ContentLength"] != local_file.stat().st_size:
                raise RuntimeError(f"Size verification failed for {key}")
            print(f"Verified {key}: {head['ContentLength']:,} bytes")


if __name__ == "__main__":
    main()
