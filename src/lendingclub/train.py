import argparse
import json
from pathlib import Path

from lendingclub.data import load_accepted
from lendingclub.features import build_features
from lendingclub.model import build_pipeline, evaluate, model_metadata, save_model
from lendingclub.split import temporal_split


def run(input_path, output_dir, train_end, validation_end):
    frame = load_accepted(input_path)
    train, validation, test = temporal_split(frame, train_end, validation_end)
    x_train = build_features(train)
    x_validation = build_features(validation)
    x_test = build_features(test)
    columns = x_train.columns.tolist()
    x_validation = x_validation.reindex(columns=columns)
    x_test = x_test.reindex(columns=columns)
    model = build_pipeline(x_train)
    model.fit(x_train, train["target"])
    metadata = model_metadata(model, columns)
    metrics = {
        "validation": evaluate(model, x_validation, validation["target"]),
        "test": evaluate(model, x_test, test["target"]),
        "model": metadata,
        "split": {
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_max_date": str(train["issue_d"].max()),
            "validation_min_date": str(validation["issue_d"].min()),
            "validation_max_date": str(validation["issue_d"].max()),
            "test_min_date": str(test["issue_d"].min()),
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
        },
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    save_model(model, columns, directory)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--train-end", default="2016-01-01")
    parser.add_argument("--validation-end", default="2017-01-01")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.train_end, args.validation_end), indent=2))


if __name__ == "__main__":
    main()
