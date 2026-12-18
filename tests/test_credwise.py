import numpy as np
import pandas as pd
import pytest

from lendingclub.credwise import (
    FEATURES_B, apply_sigmoid_calibrator, classification_metrics,
    fit_sigmoid_calibrator, prepare_features,
)


def sample_frame(rows=40):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({
        "loan_amnt": rng.integers(1000, 20000, rows),
        "term": rng.choice(["36 months", "60 months"], rows),
        "emp_length": rng.choice(["1 year", "5 years", "< 1 year"], rows),
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], rows),
        "annual_inc": rng.uniform(20000, 150000, rows),
        "verification_status": rng.choice(["Verified", "Not Verified"], rows),
        "purpose": rng.choice(["debt_consolidation", "credit_card"], rows),
        "dti": rng.uniform(0, 40, rows),
        "delinq_2yrs": rng.integers(0, 4, rows),
        "inq_last_6mths": rng.integers(0, 6, rows),
        "open_acc": rng.integers(1, 20, rows),
        "pub_rec": rng.integers(0, 3, rows),
        "revol_bal": rng.integers(0, 50000, rows),
        "revol_util": rng.uniform(0, 100, rows),
        "total_acc": rng.integers(1, 50, rows),
        "int_rate": rng.uniform(5, 30, rows),
        "installment": rng.uniform(50, 1000, rows),
        "sub_grade": rng.choice(list("ABCDEFG"), rows),
    })
    return frame


def test_credwise_feature_contract_and_numeric_coercion():
    frame = sample_frame()
    frame["annual_inc"] = frame["annual_inc"].astype(str)
    result = prepare_features(frame)
    assert tuple(result.columns) == FEATURES_B
    assert pd.api.types.is_numeric_dtype(result["annual_inc"])


def test_credwise_missing_feature_fails_closed():
    frame = sample_frame().drop(columns=["sub_grade"])
    with pytest.raises(ValueError, match="sub_grade"):
        prepare_features(frame)


def test_sigmoid_calibration_and_metrics():
    y = np.array([0, 1] * 20)
    raw = np.linspace(0.05, 0.95, 40)
    calibrator = fit_sigmoid_calibrator(raw, y)
    calibrated = apply_sigmoid_calibrator(calibrator, raw)
    assert np.all((calibrated >= 0) & (calibrated <= 1))
    metrics = classification_metrics(y, calibrated)
    assert 0 <= metrics["brier_score"] <= 1
    assert 0 <= metrics["ece_10_bins"] <= 1
