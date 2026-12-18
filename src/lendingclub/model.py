import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
MAX_ITER = 5000
TOLERANCE = 1e-4


def build_pipeline(features):
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)),
    ])
    transformers = []
    if numeric:
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        transformers.append(("categorical", categorical_pipeline, categorical))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=MAX_ITER,
            tol=TOLERANCE,
            class_weight="balanced",
            solver="saga",
            random_state=RANDOM_STATE,
        )),
    ])


def model_metadata(model, feature_columns):
    classifier = model.named_steps["classifier"]
    iterations = np.asarray(classifier.n_iter_, dtype=int).tolist()
    converged = bool(np.all(np.asarray(classifier.n_iter_) < classifier.max_iter))
    return {
        "scikit_learn_version": sklearn.__version__,
        "estimator": "LogisticRegression",
        "solver": classifier.solver,
        "class_weight": classifier.class_weight,
        "random_state": classifier.random_state,
        "max_iter": classifier.max_iter,
        "tolerance": classifier.tol,
        "n_iter": iterations,
        "converged": converged,
        "convergence_status": "converged" if converged else "max_iter_reached",
        "features": list(feature_columns),
    }


def evaluate(model, features, target):
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype("int8")
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {
        "rows": int(len(target)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "accuracy_at_0_5": float(accuracy_score(target, predictions)),
        "precision_at_0_5": float(precision_score(target, predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(target, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(target, predictions, zero_division=0)),
        "default_rate": float(np.mean(target)),
    }


def save_model(model, feature_columns, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "credit_risk_model.joblib", compress=3)
    (directory / "feature_schema.json").write_text(
        json.dumps({"features": feature_columns}, indent=2)
    )
