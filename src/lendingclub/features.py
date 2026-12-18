import numpy as np
import pandas as pd
from lendingclub.config import DATE_COLUMN, EXCLUDED_COLUMNS


def build_features(frame):
    data = frame.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    data["issue_year"] = data[DATE_COLUMN].dt.year
    data["issue_month"] = data[DATE_COLUMN].dt.month
    candidates = [c for c in data.columns if c not in EXCLUDED_COLUMNS and c != "target"]
    data = data[candidates]
    for column in data.select_dtypes(include=["object", "string", "category"]).columns:
        values = data[column].astype(object)
        data[column] = values.where(pd.notna(values), np.nan)
        data[column] = data[column].replace({"": np.nan, "nan": np.nan})
    data = data.replace([np.inf, -np.inf], np.nan)
    return data
