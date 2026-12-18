import numpy as np
import pandas as pd

from lendingclub.model import RANDOM_STATE, build_pipeline, evaluate


def test_pipeline_fits_and_returns_probabilities():
    features = pd.DataFrame({
        "loan_amnt": [1000, 2000, 3000, 4000, 5000, 6000],
        "purpose": ["car", "home", "car", "home", "car", "home"],
    })
    target = np.array([0, 0, 0, 1, 1, 1])
    model = build_pipeline(features)
    model.fit(features, target)
    probabilities = model.predict_proba(features)[:, 1]
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    metrics = evaluate(model, features, target)
    assert 0 <= metrics["roc_auc"] <= 1
    assert metrics["rows"] == 6
    assert model.named_steps["classifier"].random_state == RANDOM_STATE
    assert model.named_steps["classifier"].n_jobs is None
