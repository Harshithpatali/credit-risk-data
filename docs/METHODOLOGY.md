# Methodology and validation safeguards

## Currency
The dataset does not provide an explicit currency field. Keep monetary values in source units, report them by country, and do not compare/sum across countries as a common currency. Customer model inputs use within-country monetary percentile rather than raw monetary amount.

## Temporal targets and leakage
Features use transactions on or before each cutoff. The target covers the following 90 days. Six temporal snapshots are spaced 90 days apart, producing up to five test origins. A training snapshot is eligible for a test origin only after its entire target horizon has ended by that origin. Customer ID, cutoff timestamps, target columns and raw monetary values are excluded from predictive features.

## Uncertainty across origins
Metrics are reported by temporal origin. The pipeline also reports the mean, standard deviation and 95% Student-t interval across usable origins. Origins, rather than customer rows, are treated as the sampling units. Since adjacent origins can share customers and the number of origins is limited, intervals are descriptive and not formal independent-sample guarantees.

## CLV
BG/NBD calibration summaries are constructed explicitly from unique customer purchase dates. Recency is the duration between first and last calibration purchase; T is the duration from first purchase to the common calibration end. The 90-day holdout starts after calibration ends. Holdout purchase-day MAE and RMSE compare predicted purchase occasions with observed distinct purchase dates. BG/NBD predicts purchase frequency, not profit or lifetime value. Gamma-Gamma monetary modelling is only defensible when repeat-customer assumptions and the frequency/monetary relationship are suitable. Monetary CLV must be fitted within a verified currency group; pooled Gamma-Gamma is withheld when multiple countries are present.

## Churn and survival
Operational churn is defined as no purchase for 90 days. Kaplan-Meier time-to-event estimates use right-censoring at the dataset end. The threshold is a modelling choice, not a universal churn definition.

## Model evaluation
Use rolling temporal origins and compare simple and boosted models on identical matured folds. Report average precision, ROC-AUC and Brier score. SHAP is an attribution method, not causal evidence.

## Cohorts and monitoring
Retention is the share of a cohort purchasing in each calendar month. Feature drift uses population stability index (PSI) as a screening statistic, not an automatic retraining trigger. Recency drift includes reference/current medians, means and 90th percentiles plus a business interpretation. A high PSI can reflect seasonality, customer-mix changes, campaign cadence or product availability; validate with performance metrics and country/segment slices before intervention.

## Limitations
Online Retail II is observational and covers a limited period. It cannot identify causal campaign effects. Temporal origins are dependent. Any unavailable/failed model fit must be reported as unavailable, not silently represented as a successful result.
