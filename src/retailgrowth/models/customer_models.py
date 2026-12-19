"""Customer repeat-purchase and future-revenue baselines with temporal holdout."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import (average_precision_score,mean_absolute_error,mean_squared_error,
    precision_score,recall_score,roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXCLUDED={"repeat_purchase_90d","future_revenue","future_invoices","cutoff_date","horizon_end","Customer ID"}

def train_customer_models(snapshot:pd.DataFrame,output_dir:Path)->dict:
    output_dir.mkdir(parents=True,exist_ok=True)
    data=snapshot.copy()
    if "cutoff_date" not in data:
        raise ValueError("Snapshot must include cutoff_date.")
    cutoffs=sorted(pd.to_datetime(data["cutoff_date"]).unique())
    if len(cutoffs)<2:
        raise ValueError("At least two chronological cutoffs are required.")
    latest=cutoffs[-1]
    train=data.loc[pd.to_datetime(data["cutoff_date"])<latest].copy()
    test=data.loc[pd.to_datetime(data["cutoff_date"])==latest].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty partition.")
    features=[c for c in data.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    if not features:
        raise ValueError("No numeric model features found.")
    X_train,X_test=train[features],test[features]
    y_train,y_test=train["repeat_purchase_90d"].astype(int),test["repeat_purchase_90d"].astype(int)
    classifier=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
      LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42))
    classifier.fit(X_train,y_train)
    probability=classifier.predict_proba(X_test)[:,1]
    prediction=(probability>=0.5).astype(int)
    classification={"model":"logistic_regression",
      "average_precision":float(average_precision_score(y_test,probability)),
      "precision_at_0_5":float(precision_score(y_test,prediction,zero_division=0)),
      "recall_at_0_5":float(recall_score(y_test,prediction,zero_division=0)),
      "roc_auc":float(roc_auc_score(y_test,probability)) if y_test.nunique()>1 else None}
    joblib.dump({"pipeline":classifier,"features":features},output_dir/"repeat_purchase.joblib")
    y_train_value=np.log1p(train["future_revenue"].clip(lower=0))
    y_test_value=test["future_revenue"].clip(lower=0)
    regressor=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=10.0))
    regressor.fit(X_train,y_train_value)
    predicted=np.expm1(regressor.predict(X_test)).clip(min=0)
    regression={"model":"ridge_log_revenue","mae":float(mean_absolute_error(y_test_value,predicted)),
      "rmse":float(mean_squared_error(y_test_value,predicted)**0.5),
      "baseline_mae_median":float(mean_absolute_error(y_test_value,np.repeat(train["future_revenue"].median(),len(test))))}
    joblib.dump({"pipeline":regressor,"features":features},output_dir/"future_revenue.joblib")
    result={"train_cutoffs":[str(x) for x in cutoffs[:-1]],"test_cutoff":str(latest),
      "train_rows":int(len(train)),"test_rows":int(len(test)),"feature_columns":features,
      "repeat_purchase":classification,"future_revenue":regression,
      "limitations":["Latest cutoff is a temporal holdout; disclose its date.",
        "Transaction history is observational, not a causal treatment effect.",
        "Revenue is in source currency; no currency conversion or inflation adjustment."]}
    (output_dir/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
