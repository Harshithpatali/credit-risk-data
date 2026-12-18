import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from lendingclub.config import DATE_COLUMN
from lendingclub.data import load_accepted
from lendingclub.credwise import (
    FEATURES_B, classification_metrics, fit_credwise, predict_bundle,
    prepare_features, save_bundle,
)
from lendingclub.split import temporal_split


def run(input_path, output_dir):
    frame = load_accepted(input_path)
    train, validation, test = temporal_split(frame, "2017-01-01", "2018-01-01")
    x_train = prepare_features(train)
    x_validation = prepare_features(validation)
    x_test = prepare_features(test)
    y_train = train["target"].to_numpy()
    y_validation = validation["target"].to_numpy()
    y_test = test["target"].to_numpy()

    bundle = fit_credwise(x_train, y_train, x_validation, y_validation)
    raw_validation, calibrated_validation = predict_bundle(bundle, validation)
    raw_test, calibrated_test = predict_bundle(bundle, test)

    metrics = {
        "experiment": "credwise_xgboost_temporal_replication",
        "feature_list_status": "reconstructed_pending_original_manifest",
        "feature_set_A": list(FEATURES_B[:-3]),
        "feature_set_B": list(FEATURES_B),
        "validation_2017": {
            "raw": classification_metrics(y_validation, raw_validation),
            "calibrated": classification_metrics(y_validation, calibrated_validation),
        },
        "test_2018": {
            "raw": classification_metrics(y_test, raw_test),
            "calibrated": classification_metrics(y_test, calibrated_test),
            "confusion_matrix_at_0_23": confusion_matrix(
                y_test, (calibrated_test >= 0.23).astype("int8")
            ).tolist(),
        },
        "split": {
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_max_issue_month": str(train[DATE_COLUMN].max()),
            "validation_min_issue_month": str(validation[DATE_COLUMN].min()),
            "validation_max_issue_month": str(validation[DATE_COLUMN].max()),
            "test_min_issue_month": str(test[DATE_COLUMN].min()),
            "train_period": "2007-2016",
            "validation_period": "2017",
            "test_period": "2018",
        },
        "model": {
            "best_iteration": int(bundle["classifier"].best_iteration),
            "reported_best_iteration": 187,
            "early_stopping_rounds": 30,
            "scale_pos_weight": float(
                (len(y_train) - np.sum(y_train)) / np.sum(y_train)
            ),
        },
        "reproduction_notes": [
            "The source transcript does not expose the complete original 15-feature list.",
            "Feature Set A is reconstructed and must not be described as an exact feature match.",
            "Sigmoid calibration is fitted on 2017 validation predictions only.",
            "2018 is evaluated once after model and calibration fitting.",
            "Paper-reported hyperparameters beyond best iteration and scale_pos_weight are not fully specified; documented implementation defaults are used.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({
        "y_true": y_test,
        "raw_probability": raw_test,
        "calibrated_probability": calibrated_test,
        "predicted_default_at_0_23": (calibrated_test >= 0.23).astype("int8"),
    }).to_parquet(out / "test_predictions.parquet", index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts/credwise")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
