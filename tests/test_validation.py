import pandas as pd
import pytest

from retailgrowth.data.validation import validate_transaction_columns


def test_transaction_schema_accepts_required_columns():
    frame = pd.DataFrame(columns=[
        "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price"
    ])
    validate_transaction_columns(frame)


def test_transaction_schema_reports_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_transaction_columns(pd.DataFrame({"Invoice": []}))
