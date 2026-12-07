"""Models with one sklearn-style fit/predict interface, so run.py treats all alike.

Owner: Koray.

- mean      the training-target mean (sklearn DummyRegressor): the floor every model must beat
- linear    Ridge in a Pipeline: median imputation -> StandardScaler -> Ridge. All
            preprocessing is fitted on the training rows only.
- lightgbm  LGBMRegressor with fixed parameters (LGBM_PARAMS), no hyperparameter search.
            Handles NaN itself, so no imputation.

The old docstring said "linear regression on s5p_no2"; the linear model now uses the
scenario's feature set like the other models, so the comparison is fair.
"""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_KINDS = ("mean", "linear", "lightgbm")

LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    # same result for any n_jobs / machine; LightGBM asks for a fixed histogram mode with it
    "deterministic": True,
    "force_col_wise": True,
}


def make_model(kind: str, params: dict | None = None, *, seed: int = 0, n_jobs: int = 8):
    """A fresh, unfitted estimator. params (from the YAML) are added on top of the defaults."""
    params = dict(params or {})
    if kind == "mean":
        if params:
            raise ValueError(f"the mean model takes no params, got {params}")
        return DummyRegressor(strategy="mean")
    if kind == "linear":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", Ridge(**params)),
        ])
    if kind == "lightgbm":
        return LGBMRegressor(
            **{**LGBM_PARAMS, **params}, random_state=seed, n_jobs=n_jobs, verbose=-1
        )
    raise ValueError(f"unknown model kind {kind!r}; choose from {list(MODEL_KINDS)}")
