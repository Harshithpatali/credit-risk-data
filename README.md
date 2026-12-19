# RetailGrowth Intelligence

**E-commerce Customer, Revenue & Retention Intelligence**

A reproducible Data Science platform that turns transaction data into customer, product and commercial insights. The initial implementation uses the UCI Online Retail II dataset and builds progressively from validated analytics to predictive modelling and decision support.

> **Project status:** foundation scaffold. Model scores, business impact and causal effects will only be reported after they are measured, validated and reproducible.

## Product vision

- Customer intelligence: RFM, customer segmentation, cohorts and retention.
- Customer lifetime value: probabilistic CLV baselines and supervised benchmarks.
- Repeat-purchase modelling: time-aware prediction, calibration and customer prioritisation.
- Product intelligence: market-basket analysis and recommendation baselines.
- Marketing measurement: observational analysis kept separate from causal inference.
- Revenue decision support: transparent prioritisation and scenario analysis.

## Dataset

Use the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Review its documentation and terms. Store source files locally in `data/raw/`; do not commit raw data, credentials or customer-identifying records.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
streamlit run app/streamlit_app.py
```

## Configuration

Copy `.env.example` to `.env` for local configuration. Keep actual credentials in GitHub Actions Secrets or your deployment platform's secret manager. Never put secret values in source code, notebooks, logs, README files or commit history.

The repository is designed to work without Hugging Face or Kaggle credentials for its core local workflow. Optional integrations can be enabled later through environment variables.

## Structure

```
app/                    Streamlit application
configs/                Project configuration
data/raw|interim|processed  Local data (git-ignored)
docs/                   Methodology and data dictionary
notebooks/              Exploration and experiments
src/retailgrowth/       Reusable Python modules
tests/                  Automated tests
.github/workflows/      CI
```

## Modelling standards

1. Define observation and outcome windows before creating predictive features.
2. Use chronological validation for forward-looking predictions.
3. Establish transparent baselines before complex models.
4. Audit returns, cancellations, missing values, duplicates and leakage.
5. Report statistical and business metrics with uncertainty and limitations.
6. Transaction history is observational. Causal claims require valid experimental or defensible quasi-experimental identification. Simulated treatment effects must be labelled as simulations.
7. Publish only reproducible results.

## Evaluation plan

| Module | Evaluation |
|---|---|
| Segmentation | Interpretability, stability and segment profiles |
| CLV | MAE/RMSE and calibration at explicit horizons |
| Repeat purchase | PR-AUC, ROC-AUC, recall, precision and calibration |
| Recommendations | Precision@K, Recall@K and NDCG@K |
| Revenue scenarios | Sensitivity analysis under explicit assumptions |

## Roadmap

- [ ] Dataset acquisition, source notes and data dictionary
- [ ] Data quality audit and transaction cleaning
- [ ] Customer, order and product analytical tables
- [ ] RFM, cohorts and retention analysis
- [ ] CLV baselines and temporal evaluation
- [ ] Repeat-purchase prediction and calibration
- [ ] Product basket analysis and recommendations
- [ ] Marketing measurement module with defensible identification
- [ ] Streamlit dashboard and decision scenarios
- [ ] Tests, CI, model documentation and reproducible reports

## Licence

Add a project code licence after selecting the reuse terms you want. Dataset terms are separate.
