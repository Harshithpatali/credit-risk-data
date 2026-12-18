from pathlib import Path
import boto3
import pandas as pd
from lendingclub.config import DATE_COLUMN, NEGATIVE_STATUSES, POSITIVE_STATUSES, TARGET

def download_object(key, destination, endpoint, bucket, access_key, secret_key, region="us-east-1"):
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(path))
    return path

def load_accepted(path):
    frame = pd.read_csv(path, compression="infer", low_memory=False)
    required = {TARGET, DATE_COLUMN}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Accepted dataset is missing required columns: {sorted(missing)}")
    frame[TARGET] = frame[TARGET].astype("string").str.strip()
    frame = frame[frame[TARGET].isin(POSITIVE_STATUSES | NEGATIVE_STATUSES)].copy()
    frame["target"] = frame[TARGET].isin(POSITIVE_STATUSES).astype("int8")
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], format="%b-%Y", errors="coerce")
    frame = frame.dropna(subset=[DATE_COLUMN])
    return frame

def load_rejected(path):
    frame = pd.read_csv(path, compression="infer", low_memory=False)
    return frame
