import numpy as np
import pandas as pd
from lendingclub.config import APPLICATION_FEATURES


def build_features(frame):
    data = frame.copy()
    available = [column for column in APPLICATION_FEATURES if column in data.columns]
    data = data[available]
    for column in data.select_dtypes(include=["object", "string", "category"]).columns:
        values = data[column].astype(object)
        data[column] = values.where(pd.notna(values), np.nan)
        data[column] = data[column].replace({"": np.nan, "nan": np.nan})
    data = data.replace([np.inf, -np.inf], np.nan)
    return data
