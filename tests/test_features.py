import numpy as np
import pandas as pd
import pytest

from lendingclub.config import APPLICATION_FEATURES
from lendingclub.data import load_rejected
from lendingclub.features import build_features


def valid_application_frame():
    return pd.DataFrame({
        "loan_amnt": [1000.0],
        "dti": [12.5],
        "emp_length": ["5 years"],
        "zip_code": ["123xx"],
        "addr_state": ["CA"],
        "title": ["debt consolidation"],
    })


def test_only_application_time_features_are_selected():
    frame = valid_application_frame()
    frame["issue_d"] = pd.to_datetime(["2015-01-01"])
    frame["loan_status"] = ["Fully Paid"]
    frame["total_pymnt"] = [100.0]
    frame["recoveries"] = [10.0]
    frame["int_rate"] = [12.5]
    frame["grade"] = ["B"]
    frame["installment"] = [100.0]
    frame["funded_amnt"] = [1000.0]
    frame["fico_range_low"] = [700]

    features = build_features(frame)
    assert features.columns.tolist() == list(APPLICATION_FEATURES)


def test_missing_required_feature_fails_closed():
    frame = valid_application_frame().drop(columns=["dti"])
    with pytest.raises(ValueError, match="dti"):
        build_features(frame)


def test_nullable_string_missing_values_become_numpy_nan():
    frame = valid_application_frame()
    frame["title"] = pd.Series(["debt_consolidation"], dtype="string")
    frame.loc[0, "title"] = pd.NA
    features = build_features(frame)
    assert np.isnan(features.loc[0, "title"])


def test_rejected_columns_are_normalised(tmp_path):
    source = tmp_path / "rejected.csv"
    pd.DataFrame({
        "Amount Requested": [1000.0],
        "Application Date": ["Jan-2015"],
        "Debt-To-Income Ratio": [12.5],
        "Employment Length": ["5 years"],
        "Zip Code": ["123xx"],
        "State": ["CA"],
        "Loan Title": ["debt consolidation"],
    }).to_csv(source, index=False)
    frame = load_rejected(source)
    features = build_features(frame)
    assert features.columns.tolist() == list(APPLICATION_FEATURES)
    assert frame.loc[0, "issue_d"] == "Jan-2015"


def test_rejected_schema_missing_mapped_feature_fails_closed(tmp_path):
    source = tmp_path / "rejected.csv"
    pd.DataFrame({
        "Amount Requested": [1000.0],
        "Application Date": ["Jan-2015"],
        "Debt-To-Income Ratio": [12.5],
        "Employment Length": ["5 years"],
        "Zip Code": ["123xx"],
        "State": ["CA"],
    }).to_csv(source, index=False)
    frame = load_rejected(source)
    with pytest.raises(ValueError, match="title"):
        build_features(frame)
