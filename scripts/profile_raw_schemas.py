"""Profile raw LendingClub CSV schemas without using rejected outcomes for modelling."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import pandas as pd


def inspect_csv(path: Path, sample_rows: int) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader)
        sample = []
        for _, row in zip(range(sample_rows), reader):
            sample.append(row)

    frame = pd.DataFrame(sample, columns=columns, dtype="string")
    missing = frame.isna() | frame.apply(lambda col: col.str.strip().eq(""))
    return {
        "file": path.name,
        "column_count": len(columns),
        "columns": columns,
        "sample_rows_profiled": len(frame),
        "sample_missing_count": {
            name: int(missing[name].sum()) for name in columns
        },
        "sample_missing_rate": {
            name: float(missing[name].mean()) if len(frame) else None
            for name in columns
        },
        "sample_dtypes_as_strings": {
            name: str(frame[name].dtype) for name in columns
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted", required=True, type=Path)
    parser.add_argument("--rejected", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-rows", type=int, default=50000)
    args = parser.parse_args()

    report = {
        "notice": (
            "Schema and sample profiling only. Rejected records are not used "
            "for training, tuning, calibration, threshold selection, or model selection."
        ),
        "accepted": inspect_csv(args.accepted, args.sample_rows),
        "rejected": inspect_csv(args.rejected, args.sample_rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "accepted_columns": report["accepted"]["column_count"],
        "rejected_columns": report["rejected"]["column_count"],
        "sample_rows": args.sample_rows,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
