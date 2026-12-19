import pandas as pd
from retailgrowth.features.customer import build_customer_snapshot
from retailgrowth.analytics.advanced import cohort_analysis, rolling_backtest

def test_horizon_is_respected():
    tx = pd.DataFrame({"Customer ID":[1,1], "Invoice":["a","b"], "StockCode":["x","x"],
        "InvoiceDate":pd.to_datetime(["2020-01-01","2020-02-10"]),
        "Quantity":[1,1], "LineRevenue":[10.,12.], "Country":["UK","UK"]})
    s = build_customer_snapshot(tx, "2020-01-20", 30).set_index("Customer ID")
    assert s.loc[1,"repeat_purchase_90d"] == 1
    assert s.loc[1,"horizon_end"] == pd.Timestamp("2020-02-19")

def test_cohort_retention_is_bounded(tmp_path):
    tx = pd.DataFrame({"Customer ID":[1,1,2], "Invoice":["a","b","c"],
        "InvoiceDate":pd.to_datetime(["2020-01-01","2020-02-01","2020-01-15"]),
        "LineRevenue":[1.,2.,3.]})
    out = cohort_analysis(tx,tmp_path)
    assert out["cohorts"] == 1
    result = pd.read_csv(tmp_path/"cohort_retention_long.csv")
    assert result.retention.between(0,1).all()

def test_rolling_backtest_requires_matured_training_data(tmp_path):
    rows=[]
    for cutoff in ["2020-01-01","2020-05-01","2020-09-01"]:
        for i in range(50):
            rows.append({"Customer ID":i,"cutoff_date":pd.Timestamp(cutoff),
                "horizon_end":pd.Timestamp(cutoff)+pd.Timedelta(days=90),
                "recency_days":i,"frequency_invoices":i+1,"monetary_percentile_country":i/50,
                "repeat_purchase_90d":i%2,"future_revenue":i*3})
    result=rolling_backtest(pd.DataFrame(rows),tmp_path)
    assert len(result["folds"]) == 2
    assert result["folds"][0]["train_rows"] == 50
