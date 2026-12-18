"""CredWise-style XGBoost replication pipeline.

The paper's transcript identifies only six of its 15 Feature Set A columns.
The remaining nine below are a documented reconstruction from the paper's
feature-importance/subgroup discussion and common LendingClub application
fields. This is therefore a transparent methodological replication, not an
exact feature-level reproduction until the original 18-column manifest is
verified.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
# Reconstructed Feature Set A (15) + Feature Set B additions (3).
FEATURES_A = (
    "loan_amnt", "term", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "purpose", "dti", "delinq_2yrs",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc",
)
FEATURES_B = FEATURES_A + ("int_rate", "installment", "sub_grade")
THRESHOLD = 0.23
BEST_ITERATION_REPORTED = 187


def build_preprocessor(frame):
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        cat = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)),
        ])
        transformers.append(("categorical", cat, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_features(frame, features=FEATURES_B):
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError("CredWise input is missing required columns: " + ", ".join(missing))
    data = frame.loc[:, list(features)].copy()
    for col in data.select_dtypes(include=["object", "string", "category"]).columns:
        values = data[col].astype(object)\n        data[col] = values.where(pd.notna(values), np.nan)\n        data[col] = data[col].replace({"": np.nan, "nan": np.nan})
    for col in data.columns:
        if col not in data.select_dtypes(include=["object", "string", "category"]).columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.replace([np.inf, -np.inf], np.nan)


def expected_calibration_error(y_true, probabilities, bins=10):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1.0)
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def fit_sigmoid_calibrator(raw_probabilities, y_validation):
    """Platt/sigmoid calibration fitted on validation predictions only."""
    raw = np.clip(np.asarray(raw_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(raw / (1 - raw)).reshape(-1, 1)
    calibrator = LogisticRegression(solver="lbfgs", random_state=RANDOM_STATE)
    calibrator.fit(logits, np.asarray(y_validation, dtype=int))
    return calibrator


def apply_sigmoid_calibrator(calibrator, raw_probabilities):
    raw = np.clip(np.asarray(raw_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(raw / (1 - raw)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def classification_metrics(y_true, probabilities, threshold=THRESHOLD):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype("int8")
    return {
        "rows": int(len(y)),
        "default_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "ece_10_bins": expected_calibration_error(y, p),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def fit_credwise(x_train, y_train, x_validation, y_validation):
    preprocessor = build_preprocessor(x_train)
    train_matrix = preprocessor.fit_transform(x_train)
    validation_matrix = preprocessor.transform(x_validation)
    positives = int(np.sum(y_train))
    negatives = int(len(y_train) - positives)
    if positives == 0:
        raise ValueError("Training partition contains no positive default cases")
    classifier = xgboost.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=negatives / positives,
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    classifier.fit(
        train_matrix, y_train,
        eval_set=[(validation_matrix, y_validation)],
        verbose=False,
    )
    raw_validation = classifier.predict_proba(validation_matrix)[:, 1]
    calibrator = fit_sigmoid_calibrator(raw_validation, y_validation)
    return {
        "preprocessor": preprocessor,
        "classifier": classifier,
        "calibrator": calibrator,
        "features": list(x_train.columns),
    }


def predict_bundle(bundle, frame):
    x = prepare_features(frame, bundle["features"])
    matrix = bundle["preprocessor"].transform(x)
    raw = bundle["classifier"].predict_proba(matrix)[:, 1]
    calibrated = apply_sigmoid_calibrator(bundle["calibrator"], raw)
    return raw, calibrated


def save_bundle(bundle, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / "credwise_xgboost.joblib", compress=3)
    (directory / "feature_schema.json").write_text(
        json.dumps({"features": bundle["features"]}, indent=2)
    )
    metadata = {
        "framework": "CredWise-style LendingClub replication",
        "xgboost_version": xgboost.__version__,
        "features": bundle["features"],
        "reported_best_iteration": BEST_ITERATION_REPORTED,
        "observed_best_iteration": int(bundle["classifier"].best_iteration),
        "threshold": THRESHOLD,
        "feature_list_status": "reconstructed_pending_original_manifest",
        "calibration": "sigmoid_platt_scaling_fit_on_2017_validation_only",
        "test_used_for_fit_or_calibration": False,
    }
    (directory / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
