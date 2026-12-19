import pandas as pd
from retailgrowth.features.customer import build_customer_snapshot
from retailgrowth.analytics.advanced import cohort_analysis, rolling_backtest, monitoring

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
def test_rolling_backtest_reports_uncertainty_across_origins(tmp_path):
    rows=[]
    for cutoff in ["2020-01-01","2020-05-01","2020-09-01","2021-01-01"]:
        for i in range(60):
            rows.append({"Customer ID":i,"cutoff_date":pd.Timestamp(cutoff),
                "horizon_end":pd.Timestamp(cutoff)+pd.Timedelta(days=90),
                "recency_days":i,"frequency_invoices":i+1,"monetary_percentile_country":i/60,
                "repeat_purchase_90d":i%2,"future_revenue":i*3})
    result=rolling_backtest(pd.DataFrame(rows),tmp_path)
    metric=result["uncertainty_across_origins"]["logistic_regression"]["average_precision"]
    assert metric["origins"] == 3
    assert len(metric["mean_95pct_t_interval"]) == 2
    assert metric["mean_95pct_t_interval"][0] <= metric["mean_across_origins"]
    assert metric["mean_95pct_t_interval"][1] >= metric["mean_across_origins"]

def test_monitoring_explains_high_recency_shift(tmp_path):
    early=pd.DataFrame({"cutoff_date":[pd.Timestamp("2020-01-01")]*100,
        "recency_days":list(range(100)),"frequency_invoices":[2]*100,
        "monetary_percentile_country":[.5]*100,"unique_products":[2]*100})
    late=early.copy()
    late["cutoff_date"]=pd.Timestamp("2020-04-30")
    late["recency_days"]=late["recency_days"]+300
    snapshot=pd.concat([early,late],ignore_index=True)
    tx=pd.DataFrame({"Customer ID":[1,2],"Quantity":[1,1],"Price":[1.,1.]})
    report=monitoring(tx,snapshot,tmp_path)
    drift=report["feature_drift"]["recency_days"]
    assert drift["psi"] >= .25
    assert drift["current_median_days"] > drift["reference_median_days"]
    assert "seasonality" in drift["interpretation"]
def test_bgnbd_calibration_summary_enforces_recency_within_observation_time():
    from retailgrowth.analytics.advanced import _bgnbd_calibration_summary
    calibration = pd.DataFrame({
        "Customer ID": [1, 1, 2, 2, 2, 3],
        "InvoiceDate": pd.to_datetime([
            "2020-01-01", "2020-03-01", "2020-02-01",
            "2020-02-10", "2020-04-01", "2020-04-01"
        ]),
    })
    summary = _bgnbd_calibration_summary(calibration, pd.Timestamp("2020-05-01"))
    assert not summary.empty
    assert (summary["frequency"] >= 0).all()
    assert (summary["recency"] >= 0).all()
    assert (summary["T"] > 0).all()
    assert (summary["recency"] <= summary["T"]).all()

