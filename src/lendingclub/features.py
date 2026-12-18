import numpy as np
import pandas as pd
from lendingclub.config import DATE_COLUMN, EXCLUDED_COLUMNS

def build_features(frame):
    data = frame.copy()
    data["issue_year"] = data[DATE_COLUMN].dt.year
    data["issue_month"] = data[DATE_COLUMN].dt.month
    candidates = [c for c in data.columns if c not in EXCLUDED_COLUMNS and c != "target"]
    data = data[candidates]
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].astype("string").replace({"": pd.NA, "nan": pd.NA})
    data = data.replace([np.inf, -np.inf], np.nan)
    return data
