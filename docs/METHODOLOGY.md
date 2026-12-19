# Methodology and modelling standards

## Source and data quality
Record the source version, licence/terms, date coverage, schema, missingness, duplicate records,
returns/cancellations, negative quantities/prices and customer identifier coverage.

## Unit of analysis
State whether an analysis is transaction-, invoice-, product- or customer-level. Document all
aggregation rules and currency assumptions.

## Temporal validation
For predictive tasks define an observation window and a future outcome window. Prevent future
transactions from entering historical features. Use chronological holdouts and document cutoff dates.

## Baselines first
Compare advanced methods against transparent heuristics. Record split dates, features, metrics,
random seeds and model versions.

## Causal interpretation
Transaction history is observational. It can support descriptive and predictive analysis, but does
not by itself establish that marketing caused incremental revenue. Use a valid experiment or a
defensible quasi-experimental design. If treatment assignment or effects are simulated, label them
as simulation outputs, not real campaign impact.

## Reporting
State the unit of analysis, prediction horizon, metric definition, uncertainty, assumptions and
limitations. Publish only results reproduced by the project pipeline.
