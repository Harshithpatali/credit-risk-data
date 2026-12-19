"""Leakage-aware rolling temporal benchmarks for repeat purchase."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from retailgrowth.analytics.advanced import rolling_backtest

def train_customer_models(snapshot: pd.DataFrame, output_dir: Path) -> dict:
    result = rolling_backtest(snapshot, output_dir)
    (output_dir / "evaluation.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result
