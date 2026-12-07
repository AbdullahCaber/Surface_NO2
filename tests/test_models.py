import numpy as np
import pandas as pd
import pytest

from no2.models import LGBM_PARAMS, MODEL_KINDS, make_model


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = 3.0 * x["a"] - 2.0 * x["b"] + 10 + rng.normal(0, 0.1, 300)
    x.loc[::10, "a"] = np.nan
    return x, y


def test_kinds():
    assert MODEL_KINDS == ("mean", "linear", "lightgbm")


def test_mean_predicts_train_mean(xy):
    x, y = xy
    model = make_model("mean").fit(x, y)
    np.testing.assert_allclose(model.predict(x.iloc[:5]), y.mean())


def test_linear_learns_a_linear_relation_with_missing_values(xy):
    x, y = xy
    model = make_model("linear").fit(x, y)
    pred = model.predict(x)
    assert not np.isnan(pred).any()
    ok = x["a"].notna()
    assert np.corrcoef(pred[ok], y[ok])[0, 1] > 0.99


def test_linear_preprocessing_is_fitted_on_train_rows_only(xy):
    x, y = xy
    train = x.iloc[:100]
    model = make_model("linear").fit(train, y.iloc[:100])
    imputer, scaler = model.named_steps["impute"], model.named_steps["scale"]
    np.testing.assert_allclose(imputer.statistics_, train.median())
    filled = train.fillna(train.median())
    np.testing.assert_allclose(scaler.mean_, filled.mean())


def test_linear_passes_params_to_ridge(xy):
    model = make_model("linear", {"alpha": 5.0})
    assert model.named_steps["ridge"].alpha == 5.0


def test_lightgbm_uses_fixed_params_and_n_jobs(xy):
    x, y = xy
    model = make_model("lightgbm", seed=7, n_jobs=2)
    params = model.get_params()
    for key, value in LGBM_PARAMS.items():
        assert params[key] == value
    assert params["n_jobs"] == 2 and params["random_state"] == 7
    assert LGBM_PARAMS == {
        "n_estimators": 500, "learning_rate": 0.05, "num_leaves": 63,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "deterministic": True, "force_col_wise": True,
    }


def test_lightgbm_is_reproducible_across_thread_counts(xy):
    x, y = xy
    a = make_model("lightgbm", {"n_estimators": 30}, n_jobs=1).fit(x, y).predict(x)
    b = make_model("lightgbm", {"n_estimators": 30}, n_jobs=4).fit(x, y).predict(x)
    np.testing.assert_array_equal(a, b)


def test_lightgbm_handles_nan_and_predicts(xy):
    x, y = xy
    model = make_model("lightgbm", {"n_estimators": 30}, n_jobs=1).fit(x, y)
    assert model.predict(x).shape == (len(x),)


def test_unknown_kind_and_bad_params_fail():
    with pytest.raises(ValueError, match="model"):
        make_model("forest")
    with pytest.raises(ValueError, match="mean"):
        make_model("mean", {"alpha": 1})
