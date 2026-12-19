"""Advanced CLV, churn/survival, cohort and monitoring analyses."""
from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, mean_absolute_error,
                             brier_score_loss)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

EXCLUDED = {"repeat_purchase_90d", "future_revenue", "future_invoices",
            "cutoff_date", "horizon_end", "Customer ID", "monetary_revenue", "avg_order_value"}

def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")

def rolling_backtest(snapshot: pd.DataFrame, output_dir: Path) -> dict:
    """Use only matured training labels at each test cutoff; one independent report per origin."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = snapshot.copy()
    data["cutoff_date"] = pd.to_datetime(data["cutoff_date"])
    data["horizon_end"] = pd.to_datetime(data["horizon_end"])
    cutoffs = sorted(data.cutoff_date.unique())
    features = [c for c in data.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    reports = []
    for cutoff in cutoffs[1:]:
        train = data.loc[data.horizon_end <= cutoff]
        test = data.loc[data.cutoff_date == cutoff]
        if len(train) < 30 or len(test) < 30 or train.repeat_purchase_90d.nunique() < 2:
            reports.append({"test_cutoff": str(cutoff), "status": "skipped_insufficient_matured_training_data",
                            "train_rows": len(train), "test_rows": len(test)})
            continue
        Xtr, Xte = train[features], test[features]
        ytr, yte = train.repeat_purchase_90d.astype(int), test.repeat_purchase_90d.astype(int)
        models = {"logistic_regression": make_pipeline(SimpleImputer(strategy="median"),
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            "hist_gradient_boosting": make_pipeline(SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, l2_regularization=2,
                                            random_state=42))}
        result = {"test_cutoff": str(cutoff), "train_rows": len(train), "test_rows": len(test),
                  "features": features, "models": {}}
        for name, model in models.items():
            model.fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            result["models"][name] = {"average_precision": float(average_precision_score(yte, p)),
                "roc_auc": float(roc_auc_score(yte, p)) if yte.nunique() > 1 else None,
                "brier_score": float(brier_score_loss(yte, p)),
                "prevalence": float(yte.mean())}
        reports.append(result)
    summary = {"method": "rolling-origin; training rows admitted only when their full 90-day label horizon matured by test cutoff",
               "feature_exclusions": sorted(EXCLUDED), "folds": reports,
               "limitations": ["Customers may recur across origins as in a real repeat-customer deployment.",
                 "Monetary features are source units and not currency-normalised.",
                 "A small number of origins limits uncertainty estimates."]}
    _json(output_dir / "rolling_backtest.json", summary)
    return summary

def clv_analysis(transactions: pd.DataFrame, output_dir: Path) -> dict:
    """Fit BG/NBD and Gamma-Gamma when package and model assumptions permit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"status": "not_fitted", "method": "BG/NBD + Gamma-Gamma",
              "monetary_unit": "unverified source units; not currency-normalised"}
    try:
        from lifetimes import BetaGeoFitter, GammaGammaFitter
        from lifetimes.utils import summary_data_from_transaction_data
        cutoff = transactions.InvoiceDate.max().normalize() - pd.Timedelta(days=90)
        cal = transactions.loc[transactions.InvoiceDate <= cutoff].dropna(subset=["Customer ID"]).copy()
        hold = transactions.loc[(transactions.InvoiceDate > cutoff) &
                                (transactions.InvoiceDate <= cutoff + pd.Timedelta(days=90))].copy()
        summary = summary_data_from_transaction_data(cal, "Customer ID", "InvoiceDate",
                    monetary_value_col="LineRevenue", observation_period_end=cutoff, freq="D")
        bg = BetaGeoFitter(penalizer_coef=0.01)
        bg.fit(summary.frequency, summary.recency, summary.T)
        summary["predicted_purchases_90d"] = bg.conditional_expected_number_of_purchases_up_to_time(
            90, summary.frequency, summary.recency, summary.T)
        positive = summary.loc[(summary.frequency > 0) & (summary.monetary_value > 0)].copy()
        corr = float(positive[["frequency", "monetary_value"]].corr().iloc[0, 1]) if len(positive) > 2 else None
        result.update({"status": "bg_nbd_fitted", "customers_calibration": int(len(summary)),
            "customers_holdout": int(hold["Customer ID"].nunique()),
            "bg_nbd_parameters": {k: float(v) for k, v in bg.params_.items()},
            "frequency_monetary_correlation": corr})
        if cal["Country"].nunique() > 1:
            result["gamma_gamma_status"] = "not_fitted_currency_safety_multiple_countries; fit separately by country before monetary CLV"
        elif corr is None or corr >= 0:
            result["gamma_gamma_status"] = "not_fitted_assumption_failed_positive_or_undefined_correlation"
        elif len(positive) > 30:
            gg = GammaGammaFitter(penalizer_coef=0.01)
            gg.fit(positive.frequency, positive.monetary_value)
            positive["expected_average_profit"] = gg.conditional_expected_average_profit(
                positive.frequency, positive.monetary_value)
            result["gamma_gamma_status"] = "fitted"
            result["gamma_gamma_parameters"] = {k: float(v) for k, v in gg.params_.items()}
            positive["clv_90d_proxy_source_units"] = positive.expected_average_profit * positive.predicted_purchases_90d
            positive[["expected_average_profit", "predicted_purchases_90d",
                      "clv_90d_proxy_source_units"]].to_csv(output_dir / "clv_customer_estimates.csv")
        else:
            result["gamma_gamma_status"] = "not_fitted_insufficient_positive_repeat_customers"
        actual = hold.groupby("Customer ID").agg(actual_holdout_orders=("Invoice", "nunique"),
                   actual_holdout_value_source_units=("LineRevenue", "sum"))
        predicted = summary[["predicted_purchases_90d"]].join(actual, how="left").fillna(0)
        result["holdout_order_mae"] = float(mean_absolute_error(
            predicted.actual_holdout_orders, predicted.predicted_purchases_90d))
        result["holdout_customers_scored"] = int(len(predicted))
        result["assumptions"] = ["Repeat purchasing is approximately stationary over the calibration horizon.",
            "Transactions are positive sales only; returns/cancellations were removed upstream.",
            "Gamma-Gamma requires suitable repeat-customer monetary behaviour and negative frequency/value correlation.",
            "CLV proxy is a 90-day source-unit estimate, not lifetime currency value or profit.",
            "Country/currency is not verified; monetary estimates must not be compared across countries."]
        result["status"] = "completed_with_diagnostics"
    except Exception as exc:
        result.update({"status": "unavailable_or_fit_failed", "reason": f"{type(exc).__name__}: {exc}"})
    _json(output_dir / "clv_diagnostics.json", result)
    return result

def churn_survival(transactions: pd.DataFrame, snapshot: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"churn_definition": "customer has no observed purchase for 90 days before the dataset end",
              "survival_method": "Kaplan-Meier with right-censoring at dataset end"}
    try:
        from lifelines import KaplanMeierFitter
        end = transactions.InvoiceDate.max().normalize()
        c = transactions.dropna(subset=["Customer ID"]).groupby("Customer ID").InvoiceDate.agg(
            first_purchase="min", last_purchase="max")
        churn_date = c.last_purchase + pd.Timedelta(days=90)
        observed = churn_date <= end
        duration = (pd.concat([churn_date.where(observed, end), c.first_purchase], axis=1)
                    .iloc[:, 0] - c.first_purchase).dt.days.clip(lower=0)
        km = KaplanMeierFitter().fit(duration, event_observed=observed, label="purchase-active survival")
        surv = km.survival_function_.reset_index()
        surv.columns = ["duration_days", "survival_probability"]
        surv.to_csv(output_dir / "customer_survival_curve.csv", index=False)
        result.update({"status": "completed", "customers": int(len(c)),
            "events_90d_inactive": int(observed.sum()), "right_censored": int((~observed).sum()),
            "median_time_to_90d_inactivity_days": float(km.median_survival_time_),
            "survival_at_90_180_365_days": {str(t): float(km.predict(t)) for t in (90,180,365)}})
    except Exception as exc:
        result.update({"status": "unavailable_or_fit_failed", "reason": f"{type(exc).__name__}: {exc}"})
    _json(output_dir / "survival_diagnostics.json", result)
    # Separate operational churn classifier, evaluated with matured rolling snapshots.
    try:
        latest = snapshot.sort_values("cutoff_date").groupby("Customer ID").tail(1).copy()
        latest["churn_risk_proxy"] = (latest["repeat_purchase_90d"] == 0).astype(int)
        result["latest_snapshot_customers"] = int(len(latest))
        result["latest_snapshot_no_purchase_90d_rate"] = float(latest.churn_risk_proxy.mean())
        latest[["churn_risk_proxy", "recency_days", "frequency_invoices"]].describe().to_csv(
            output_dir / "churn_risk_summary.csv")
    except Exception as exc:
        result["snapshot_churn_note"] = str(exc)
    return result

def cohort_analysis(transactions: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = transactions.dropna(subset=["Customer ID"]).copy()
    data["invoice_month"] = data.InvoiceDate.dt.to_period("M")
    first = data.groupby("Customer ID").invoice_month.min().rename("cohort_month")
    data = data.join(first, on="Customer ID")
    data["cohort_age_month"] = (data.invoice_month.dt.year-data.cohort_month.dt.year)*12 + (
        data.invoice_month.dt.month-data.cohort_month.dt.month)
    counts = data.groupby(["cohort_month","cohort_age_month"]).agg(
        active_customers=("Customer ID","nunique")).reset_index()
    # `first` is a Series indexed by Customer ID; cohort month is its value,
    # not a Series column. Count customers per cohort directly from the values.
    sizes = (first.value_counts()
             .rename_axis("cohort_month")
             .reset_index(name="cohort_size"))
    counts = counts.merge(sizes, on="cohort_month", how="left", validate="many_to_one")
    counts["retention"] = counts.active_customers / counts.cohort_size
    pivot = counts.pivot(index="cohort_month", columns="cohort_age_month", values="retention")
    pivot.to_csv(output_dir / "cohort_retention.csv")
    counts.to_csv(output_dir / "cohort_retention_long.csv", index=False)
    # A transparent naive benchmark: average historical retention by cohort age.
    forecast = counts.groupby("cohort_age_month").retention.agg(["mean","std","count"]).reset_index()
    forecast.to_csv(output_dir / "retention_age_profile_baseline.csv", index=False)
    return {"cohorts": int(len(pivot)), "customers": int(first.size),
            "retention_definition": "share of cohort purchasing in each calendar month",
            "forecast": "historical mean retention by cohort age; descriptive baseline, not a validated future forecast"}

def monitoring(transactions: pd.DataFrame, snapshot: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"data_quality": {"rows": int(len(transactions)),
        "missing_customer_id_rate": float(transactions["Customer ID"].isna().mean()),
        "duplicate_rate": float(transactions.duplicated().mean()),
        "nonpositive_quantity_rate": float((transactions.Quantity <= 0).mean()),
        "nonpositive_price_rate": float((transactions.Price <= 0).mean())},
        "feature_drift": {}, "performance_tracking": "append rolling_backtest.json and compare metrics by cutoff"}
    cutoffs = sorted(pd.to_datetime(snapshot.cutoff_date).unique())
    if len(cutoffs) >= 2:
        a = snapshot.loc[pd.to_datetime(snapshot.cutoff_date)==cutoffs[0]]
        b = snapshot.loc[pd.to_datetime(snapshot.cutoff_date)==cutoffs[-1]]
        for col in ["recency_days","frequency_invoices","monetary_percentile_country","unique_products"]:
            x, y = a[col].dropna(), b[col].dropna()
            if len(x) and len(y):
                bins = np.unique(np.quantile(x, np.linspace(0,1,11)))
                if len(bins) > 2:
                    bins[0], bins[-1] = -np.inf, np.inf
                    p = np.histogram(x, bins=bins)[0] / len(x)
                    q = np.histogram(y, bins=bins)[0] / len(y)
                    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
                    report["feature_drift"][col] = float(np.sum((q-p)*np.log(q/p)))
    _json(output_dir / "monitoring_report.json", report)
    return report
