import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from lendingclub.data import load_rejected
from lendingclub.features import build_features

def run(input_path, model_path, schema_path, output_path, batch_size=100000):
    model = joblib.load(model_path)
    schema = json.loads(Path(schema_path).read_text())["features"]
    rejected = load_rejected(input_path)
    if "issue_d" not in rejected.columns:
        raise ValueError("Rejected dataset does not contain issue_d")
    rejected["issue_d"] = pd.to_datetime(rejected["issue_d"], format="%b-%Y", errors="coerce")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    first = True
    for start in range(0, len(rejected), batch_size):
        batch = rejected.iloc[start:start + batch_size].copy()
        features = build_features(batch).reindex(columns=schema)
        probabilities = model.predict_proba(features)[:, 1]
        result = pd.DataFrame({
            "source_row": batch.index,
            "issue_d": batch["issue_d"].values,
            "estimated_default_probability": probabilities,
            "model_decision_at_0_5": (probabilities >= 0.5).astype("int8"),
        })
        result.to_parquet(output, index=False, engine="pyarrow", compression="zstd", append=False) if first else result.to_parquet(output.with_name(output.stem + f"_{start}.parquet"), index=False, engine="pyarrow", compression="zstd")
        first = False
    summary = {
        "rows_scored": int(len(rejected)),
        "threshold": 0.5,
        "share_above_threshold": float((model.predict_proba(build_features(rejected).reindex(columns=schema))[:, 1] >= 0.5).mean()),
        "interpretation": "Scores are model extrapolations for rejected applications, not observed default outcomes or evidence that rejected applicants would default.",
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.model, args.schema, args.output), indent=2))

if __name__ == "__main__":
    main()
