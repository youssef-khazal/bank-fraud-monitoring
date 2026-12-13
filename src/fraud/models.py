"""The two models: logistic regression (baseline) and LightGBM."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, TARGET, clean, features

LGBM_DEFAULT = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    verbose=-1, seed=0)


def fit_lr(train: pd.DataFrame):
    x = clean(train)
    cols = features(x)
    num = [c for c in cols if c not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORICAL if c in cols]),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))
    model.fit(x[cols], x[TARGET])
    return ("lr", model, cols)


def fit_lgbm(train: pd.DataFrame, rounds: int, params: dict | None = None):
    x = clean(train)
    cols = features(x)
    ds = lgb.Dataset(x[cols], x[TARGET], categorical_feature=[c for c in CATEGORICAL if c in cols])
    return ("lgbm", lgb.train({**LGBM_DEFAULT, **(params or {})}, ds, num_boost_round=rounds), cols)


def best_rounds(train: pd.DataFrame, valid: pd.DataFrame, params: dict | None = None,
                max_rounds: int = 3000) -> int:
    xt, xv = clean(train), clean(valid)
    cols = features(xt)
    cat = [c for c in CATEGORICAL if c in cols]
    dt = lgb.Dataset(xt[cols], xt[TARGET], categorical_feature=cat)
    dv = lgb.Dataset(xv[cols], xv[TARGET], categorical_feature=cat, reference=dt)
    p = {**LGBM_DEFAULT, **(params or {}), "metric": "auc"}
    b = lgb.train(p, dt, num_boost_round=max_rounds, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    return b.best_iteration


def score(model, df: pd.DataFrame) -> np.ndarray:
    kind, m, cols = model
    x = clean(df)[cols]
    return m.predict_proba(x)[:, 1] if kind == "lr" else m.predict(x)
