# Methodology and validation safeguards

## Currency
The dataset does not provide an explicit currency field. Keep monetary values in source units, report them by country, and do not compare/sum across countries as a common currency. Customer model inputs use within-country monetary percentile rather than raw monetary amount.

## Temporal targets and leakage
Features use transactions on or before each cutoff. The target covers the following 90 days. A training snapshot is eligible for a test origin only after its entire target horizon has ended by that origin. Customer ID, cutoff timestamps, target columns and raw monetary values are excluded from predictive features.

## CLV
BG/NBD is fitted to customer transaction frequency. Gamma-Gamma monetary modelling is only defensible when repeat-customer assumptions and the frequency/monetary relationship are suitable. Monetary CLV must be fitted within a verified currency group. The current pipeline deliberately withholds pooled Gamma-Gamma monetary CLV when multiple countries are present.

## Churn and survival
Operational churn is defined as no purchase for 90 days. Kaplan-Meier time-to-event estimates use right-censoring at the dataset end. The threshold is a modelling choice, not a universal churn definition.

## Model evaluation
Use rolling temporal origins and compare simple and boosted models on identical matured folds. Report average precision, ROC-AUC and Brier score. SHAP is an attribution method, not causal evidence.

## Cohorts and monitoring
Retention is the share of a cohort purchasing in each calendar month. Feature drift uses population stability index (PSI) as a screening statistic, not an automatic retraining trigger. Track data quality and model metrics by origin.

## Limitations
Online Retail II is observational and covers a limited period. It cannot identify causal campaign effects. Any unavailable/failed model fit must be reported as unavailable, not silently represented as a successful result.
