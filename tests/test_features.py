import numpy as np
import pandas as pd
from lendingclub.data import load_rejected
from lendingclub.features import build_features


def test_only_application_time_features_are_selected():
    frame = pd.DataFrame({
        "issue_d": pd.to_datetime(["2015-01-01"]),
        "loan_status": ["Fully Paid"],
        "total_pymnt": [100.0],
        "recoveries": [10.0],
        "loan_amnt": [1000.0],
        "dti": [12.5],
        "emp_length": ["5 years"],
        "zip_code": ["123xx"],
        "addr_state": ["CA"],
        "title": ["debt consolidation"],
        "int_rate": [12.5],
        "grade": ["B"],
        "installment": [100.0],
        "funded_amnt": [1000.0],
        "fico_range_low": [700],
    })
    features = build_features(frame)
    assert features.columns.tolist() == [
        "loan_amnt",
        "dti",
        "emp_length",
        "zip_code",
        "addr_state",
        "title",
    ]


def test_nullable_string_missing_values_become_numpy_nan():
    frame = pd.DataFrame({
        "purpose": pd.Series(["debt_consolidation", pd.NA], dtype="string"),
        "loan_amnt": [1000.0, 2000.0],
        "dti": [10.0, 20.0],
    })
    features = build_features(frame)
    assert features["dti"].tolist() == [10.0, 20.0]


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
    assert features.columns.tolist() == [
        "loan_amnt",
        "dti",
        "emp_length",
        "zip_code",
        "addr_state",
        "title",
    ]
    assert frame.loc[0, "issue_d"] == "Jan-2015"
