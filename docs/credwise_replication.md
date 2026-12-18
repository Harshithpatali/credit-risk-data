# CredWise XGBoost replication

This is a separate research experiment. It does not replace the frozen six-feature
Logistic Regression baseline or the Perceptron + Logistic Regression experiment.

## Paper protocol reproduced

- LendingClub accepted loans; binary target Fully Paid vs Charged Off; other statuses excluded.
- Temporal split: 2007–2016 training, 2017 validation, 2018 test.
- XGBoost binary classifier with positive-class weighting (scale_pos_weight).
- Validation log-loss early stopping.
- Sigmoid (Platt) calibration fitted on 2017 validation predictions only.
- Fixed classification threshold 0.23.
- Report ROC-AUC, PR-AUC, accuracy, precision, recall, F1, Brier score and 10-bin ECE.
- Store the model, preprocessing, calibrator, schema, metrics and 2018 predictions separately.

The paper reports a best iteration of 187, but does not provide a complete hyperparameter
configuration in the accessible manuscript text. The implementation uses a documented
XGBoost configuration and reports the observed best iteration rather than forcing it to
187. The 2018 period is evaluated only after fitting the model and calibrator.

## Important feature-manifest limitation

The paper says Feature Set A contains 15 variables and Feature Set B adds
int_rate, installment, and sub_grade. The accessible paper transcript
only explicitly names six of the 18 variables in its feature table. The other nine
are therefore reconstructed in src/lendingclub/credwise.py from the paper's
feature-importance/subgroup discussion and common LendingClub fields:

- loan_amnt, term, emp_length, home_ownership, annual_inc
- verification_status, purpose, dti, delinq_2yrs, inq_last_6mths
- open_acc, pub_rec, revol_bal, revol_util, total_acc
- int_rate, installment, sub_grade

**This is not an exact feature-level replication.** Do not report it as such until
the original 18-column feature manifest or implementation is obtained. Missing
or differently defined source columns cause the pipeline to fail rather than silently
change the feature set.

## Interpretation and leakage boundary

This replication reproduces a historical origination/loan-risk modelling setup,
not a verified pre-underwriting applicant-only model. In particular, int_rate,
installment, and sub_grade may be assigned during underwriting or at origination.
Some other LendingClub fields may also reflect snapshots whose exact decision-time
availability is not preserved. Results must not be presented as proof that all 18
features were available to an initial application reviewer.

The model is decision-support research only. It does not make an approval or rejection
decision. The original paper itself describes an academic prototype with human review.

## Run

    pip install -e ".[dev]"
    python -m lendingclub.train_credwise --input data/accepted_2007_to_2018Q4.csv.gz --output artifacts/credwise

Or manually dispatch CredWise XGBoost Replication from GitHub Actions.
Artefacts are uploaded to
lendingclub/experiments/credwise-replication/ in the private Hugging Face bucket.

## Paper-reported reference metrics

The paper reports 2018 ROC-AUC 0.7109, PR-AUC 0.2993, F1 0.3714,
accuracy 0.6544, and calibrated Brier score 0.1273. These are reference values,
not expected or guaranteed results for this reconstructed implementation.
