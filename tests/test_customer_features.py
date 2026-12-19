import pandas as pd
from retailgrowth.features.customer import build_customer_snapshot

def test_future_orders_are_labels_not_historical_features():
    data=pd.DataFrame({"Customer ID":[1,1,2],"Invoice":["a","b","c"],"StockCode":["x","x","y"],
      "InvoiceDate":pd.to_datetime(["2020-01-01","2020-02-01","2020-01-15"]),
      "Quantity":[1,2,1],"LineRevenue":[10.0,20.0,5.0]})
    result=build_customer_snapshot(data,"2020-01-20",30).set_index("Customer ID")
    assert result.loc[1,"frequency_invoices"]==1 and result.loc[1,"monetary_revenue"]==10.0
    assert result.loc[1,"repeat_purchase_90d"]==1 and result.loc[2,"repeat_purchase_90d"]==0


def test_historical_cadence_and_basket_features_are_built_without_future_rows():
    data = pd.DataFrame({
        "Customer ID": [1, 1, 1, 1, 1],
        "Invoice": ["a", "a", "b", "c", "d"],
        "StockCode": ["x", "y", "z", "w", "future"],
        "InvoiceDate": pd.to_datetime([
            "2020-01-01", "2020-01-01", "2020-01-11",
            "2020-01-21", "2020-02-15"
        ]),
        "Quantity": [1, 2, 1, 3, 10],
        "LineRevenue": [10.0, 20.0, 15.0, 30.0, 500.0],
    })
    result = build_customer_snapshot(data, "2020-01-25", 30).set_index("Customer ID")
    row = result.loc[1]
    assert row["median_interpurchase_days"] == 10
    assert row["avg_invoice_lines"] == 4 / 3
    assert row["avg_distinct_products_per_invoice"] == 4 / 3
    assert row["active_months"] == 1
    assert row["future_invoices"] == 1
    assert "MODEL_FEATURE_EXCLUSIONS" in __import__(
        "retailgrowth.features.customer", fromlist=["MODEL_FEATURE_EXCLUSIONS"]
    ).__dict__
