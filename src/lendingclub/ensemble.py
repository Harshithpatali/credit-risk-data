from pathlib import Path
import json

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lendingclub.model import MAX_ITER, RANDOM_STATE, TOLERANCE, evaluate


def _preprocessor(features):
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    transformers = []
    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_ensemble(features, cv_splits=3):
    """Build a stacking ensemble; fit it on the training partition only."""
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2")

    logistic = Pipeline([
        ("preprocessor", _preprocessor(features)),
        ("classifier", LogisticRegression(
            max_iter=MAX_ITER, tol=TOLERANCE, class_weight="balanced",
            solver="saga", random_state=RANDOM_STATE,
        )),
    ])
    perceptron = Pipeline([
        ("preprocessor", _preprocessor(features)),
        ("classifier", Perceptron(
            max_iter=MAX_ITER, tol=TOLERANCE, class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])
    meta_estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=MAX_ITER, tol=TOLERANCE, class_weight="balanced",
            solver="lbfgs", random_state=RANDOM_STATE,
        )),
    ])
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    return StackingClassifier(
        estimators=[("logistic", logistic), ("perceptron", perceptron)],
        final_estimator=meta_estimator,
        stack_method="auto",
        cv=cv,
        passthrough=False,
        n_jobs=1,
    )


def ensemble_metadata(model, feature_columns, cv_splits=3):
    base = {}
    for name, estimator in model.named_estimators_.items():
        classifier = estimator.named_steps["classifier"]
        iterations = np.asarray(classifier.n_iter_, dtype=int).tolist()
        converged = bool(np.all(np.asarray(classifier.n_iter_) < classifier.max_iter))
        base[name] = {
            "estimator": classifier.__class__.__name__,
            "max_iter": classifier.max_iter,
            "tolerance": classifier.tol,
            "random_state": classifier.random_state,
            "n_iter": iterations,
            "converged": converged,
            "convergence_status": "converged" if converged else "max_iter_reached",
        }
        if hasattr(classifier, "solver"):
            base[name]["solver"] = classifier.solver
        if hasattr(classifier, "class_weight"):
            base[name]["class_weight"] = classifier.class_weight

    meta = model.final_estimator_.named_steps["classifier"]
    meta_iterations = np.asarray(meta.n_iter_, dtype=int).tolist()
    meta_converged = bool(np.all(np.asarray(meta.n_iter_) < meta.max_iter))
    return {
        "scikit_learn_version": sklearn.__version__,
        "estimator": "StackingClassifier",
        "base_estimators": base,
        "meta_estimator": {
            "estimator": meta.__class__.__name__,
            "solver": meta.solver,
            "max_iter": meta.max_iter,
            "tolerance": meta.tol,
            "random_state": meta.random_state,
            "n_iter": meta_iterations,
            "converged": meta_converged,
        },
        "cv": {
            "strategy": "StratifiedKFold", "splits": cv_splits,
            "shuffle": True, "random_state": RANDOM_STATE,
        },
        "stack_method": "auto",
        "features": list(feature_columns),
        "probability_note": (
            "Meta-estimator probabilities require independent calibration assessment "
            "on validation data."
        ),
    }


def save_ensemble(model, feature_columns, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(model, directory / "credit_risk_ensemble.joblib", compress=3)
    (directory / "feature_schema.json").write_text(
        json.dumps({"features": list(feature_columns)}, indent=2)
    )


def evaluate_ensemble(model, features, target):
    return evaluate(model, features, target)
