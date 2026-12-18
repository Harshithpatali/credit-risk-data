import numpy as np
import pandas as pd

from lendingclub.ensemble import build_ensemble, ensemble_metadata, evaluate_ensemble


def test_stacking_ensemble_fits_and_returns_probabilities():
    features = pd.DataFrame({
        "loan_amnt": np.linspace(1000, 12000, 60),
        "dti": np.linspace(2, 28, 60),
        "employment": ["short", "long", "medium"] * 20,
    })
    target = np.array([0, 1] * 30)

    model = build_ensemble(features, cv_splits=3)
    model.fit(features, target)

    probabilities = model.predict_proba(features)[:, 1]
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert set(model.named_estimators_) == {"logistic", "perceptron"}

    metadata = ensemble_metadata(model, features.columns, cv_splits=3)
    assert metadata["estimator"] == "StackingClassifier"
    assert metadata["cv"]["splits"] == 3
    assert metadata["base_estimators"]["perceptron"]["estimator"] == "Perceptron"

    metrics = evaluate_ensemble(model, features, target)
    assert metrics["rows"] == 60
    assert 0 <= metrics["roc_auc"] <= 1
