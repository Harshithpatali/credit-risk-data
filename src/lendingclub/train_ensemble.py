import argparse
import json
from pathlib import Path

from lendingclub.data import load_accepted
from lendingclub.ensemble import (
    build_ensemble, ensemble_metadata, evaluate_ensemble, save_ensemble,
)
from lendingclub.features import build_features
from lendingclub.split import temporal_split


def run(input_path, output_dir, train_end, validation_end, cv_splits):
    frame = load_accepted(input_path)
    train, validation, test = temporal_split(frame, train_end, validation_end)
    x_train = build_features(train)
    x_validation = build_features(validation).reindex(columns=x_train.columns)
    columns = x_train.columns.tolist()

    model = build_ensemble(x_train, cv_splits=cv_splits)
    model.fit(x_train, train["target"])
    metadata = ensemble_metadata(model, columns, cv_splits=cv_splits)
    metrics = {
        "validation": evaluate_ensemble(model, x_validation, validation["target"]),
        "model": metadata,
        "split": {
            "train_rows": len(train), "validation_rows": len(validation),
            "test_rows_reserved": len(test),
            "train_max_date": str(train["issue_d"].max()),
            "validation_min_date": str(validation["issue_d"].min()),
            "validation_max_date": str(validation["issue_d"].max()),
            "test_min_date": str(test["issue_d"].min()),
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
            "test_evaluated": False,
        },
        "experiment": {
            "name": "perceptron_logistic_stacking",
            "status": "validation_only_pending_review",
            "note": (
                "Test partition was not scored. Keep it reserved until model choice, "
                "feature contract, calibration, and threshold protocol are frozen."
            ),
        },
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    save_ensemble(model, columns, directory)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts/linear-ensemble")
    parser.add_argument("--train-end", default="2016-01-01")
    parser.add_argument("--validation-end", default="2017-01-01")
    parser.add_argument("--cv-splits", type=int, default=3)
    args = parser.parse_args()
    result = run(
        args.input, args.output, args.train_end, args.validation_end, args.cv_splits
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
