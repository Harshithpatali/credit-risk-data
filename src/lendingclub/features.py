import numpy as np
import pandas as pd

from lendingclub.config import APPLICATION_FEATURES


def build_features(frame):
    """Select the complete configured feature contract and normalise missing values.

    Fail closed when the source schema is incomplete. Silently dropping a column
    can produce a different model input schema without an obvious error.
    """
    missing = [column for column in APPLICATION_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(
            "Input data is missing required application features: "
            + ", ".join(missing)
        )

    data = frame.loc[:, list(APPLICATION_FEATURES)].copy()
    for column in data.select_dtypes(include=["object", "string", "category"]).columns:
        values = data[column].astype(object)
        data[column] = values.where(pd.notna(values), np.nan)
        data[column] = data[column].replace({"": np.nan, "nan": np.nan})
    return data.replace([np.inf, -np.inf], np.nan)
