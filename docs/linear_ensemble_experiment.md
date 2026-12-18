# Perceptron + Logistic Regression ensemble experiment

## Purpose

This is a separate experiment. It does not replace or modify the frozen six-feature Logistic Regression baseline.

The experiment trains two base learners on the same feature table:

- Logistic Regression: probability-oriented linear classifier.
- Perceptron: linear classifier whose decision function supplies a margin score.

A StackingClassifier combines their out-of-fold outputs using a Logistic Regression meta-estimator. The Perceptron margin is not treated as a probability. The meta-estimator probabilities must still be checked for calibration on validation data.

## Feature and data controls

The first run intentionally uses the existing six-feature allowlist to isolate the algorithm comparison. The allowlist is not being endorsed as the final application-review feature set.

Promising fields such as annual_inc, purpose, emp_title, home_ownership, term, installment, and credit-bureau attributes remain subject to the existing field-level point-in-time evidence gate. Do not add them simply because they are predictive in a retrospective extract.

Installment needs a specific distinction: an expected contractual repayment value available at decision time could be eligible; actual repayment amounts or behaviour observed after origination are not.

The accepted-loan dataset is used for supervised training. Rejected-loan rows are not used to train, tune, calibrate, select, or evaluate this ensemble.

## Training protocol

- Same target definition and temporal split as the baseline.
- Preprocessing is fitted inside each base learner and within each cross-validation fold.
- Three-fold shuffled stratified out-of-fold predictions train the stacking meta-estimator.
- The full stack is fitted only on the training partition.
- Validation metrics are reported for model comparison.
- The temporal test partition is deliberately not scored. It remains reserved until model choice, feature contract, calibration, and threshold protocol are frozen.
- Baseline artifacts remain in lendingclub/models/baseline/.
- Experiment artifacts are stored separately under lendingclub/experiments/linear-ensemble/.

## Evaluation

Compare validation ROC-AUC, average precision, Brier score, and threshold metrics against the frozen baseline on the same validation cohort. Review calibration and subgroup performance before final test evaluation.

A stacking model is not assumed to be better merely because it is more complex. Retain it only if it adds reproducible value and does not create unacceptable calibration, stability, or fairness issues.

## Known limitation

The six-feature set is currently the only configured feature contract. It is deliberately used here to isolate the algorithm comparison. A richer applicant-review model requires verified point-in-time lineage for candidate income, occupation, loan-purpose, credit-history, and other fields. This experiment does not resolve that data limitation.
