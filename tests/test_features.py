import pandas as pd
from lendingclub.features import build_features

def test_post_outcome_fields_are_excluded():
    frame = pd.DataFrame({
        "issue_d": pd.to_datetime(["2015-01-01"]),
        "loan_status": ["Fully Paid"],
        "total_pymnt": [100.0],
        "recoveries": [10.0],
        "loan_amnt": [1000.0],
        "purpose": ["debt_consolidation"],
    })
    features = build_features(frame)
    assert "loan_amnt" in features
    assert "purpose" in features
    assert "total_pymnt" not in features
    assert "recoveries" not in features
    assert "loan_status" not in features
