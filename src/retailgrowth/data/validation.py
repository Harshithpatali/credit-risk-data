"""Input validation helpers for transaction data."""
from __future__ import annotations
import pandas as pd

REQUIRED_COLUMNS = {"Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"}

def validate_transaction_columns(frame: pd.DataFrame) -> None:
    """Raise a useful error when expected source columns are missing."""
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Transaction data is missing required columns: {missing}")
