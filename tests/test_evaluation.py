import math

import numpy as np
import pandas as pd
import pytest

from no2.evaluation import GROUP_COLS, by_group, metrics, summarize


def test_metrics_known_values():
    m = metrics(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 3.0, 6.0]))
    assert m["n"] == 4
    assert m["rmse"] == pytest.approx(math.sqrt((1 + 0 + 0 + 4) / 4))
    assert m["mae"] == pytest.approx(0.75)
    assert m["bias"] == pytest.approx(0.75)  # mean(pred - true): positive = overestimate
    assert m["r2"] == pytest.approx(1 - 5 / 5)


def test_metrics_perfect_and_empty():
    perfect = metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert perfect["rmse"] == 0 and perfect["r2"] == 1
    empty = metrics(np.array([]), np.array([]))
    assert empty["n"] == 0 and math.isnan(empty["rmse"]) and math.isnan(empty["r2"])


def test_r2_is_nan_when_target_is_constant():
    assert math.isnan(metrics(np.array([2.0, 2.0]), np.array([1.0, 3.0]))["r2"])


def test_summarize_mean_and_std_per_part():
    rows = [
        {"fold": "fold0", "part": "test", "rmse": 1.0, "mae": 1.0, "r2": 0.5, "bias": 0.0, "n": 10},
        {"fold": "fold1", "part": "test", "rmse": 3.0, "mae": 2.0, "r2": 0.7, "bias": 1.0, "n": 12},
        {"fold": "t", "part": "live", "rmse": 4.0, "mae": 2.0, "r2": 0.1, "bias": 1.0, "n": 5},
    ]
    s = summarize(rows)
    assert s["test"]["rmse"]["mean"] == pytest.approx(2.0)
    assert s["test"]["rmse"]["std"] == pytest.approx(np.std([1.0, 3.0], ddof=1))
    assert s["test"]["n_folds"] == 2 and s["test"]["n_nan_folds"] == 0
    assert math.isnan(s["live"]["rmse"]["std"])  # one fold: no spread


def test_summarize_counts_only_valid_folds():
    nan = math.nan
    rows = [
        {"fold": "DE", "part": "test", "rmse": 2.0, "mae": 1.0, "r2": 0.5, "bias": 0.0, "n": 10},
        {"fold": "NL", "part": "test", "rmse": 4.0, "mae": 2.0, "r2": 0.7, "bias": 1.0, "n": 12},
        {"fold": "LU", "part": "test", "rmse": 1.0, "mae": 1.0, "r2": nan, "bias": 1.0, "n": 1},
        {"fold": "t", "part": "live", "rmse": nan, "mae": nan, "r2": nan, "bias": nan, "n": 0},
    ]
    s = summarize(rows)
    assert s["test"]["n_folds"] == 2 and s["test"]["n_nan_folds"] == 1
    assert s["test"]["rmse"]["mean"] == pytest.approx(3.0)  # the NaN fold is left out everywhere
    assert s["test"]["r2"]["mean"] == pytest.approx(0.6)
    assert s["live"]["n_folds"] == 0 and s["live"]["n_nan_folds"] == 1
    assert math.isnan(s["live"]["rmse"]["mean"])


def test_by_group_per_fold_and_pooled():
    pred = pd.DataFrame({
        "fold": ["f0", "f0", "f1", "f1"],
        "part": ["test"] * 4,
        "country": ["DE", "NL", "DE", "NL"],
        "station_type": ["traffic"] * 4,
        "station_area": ["urban"] * 4,
        "season": ["DJF", "DJF", "JJA", "JJA"],
        "y_true": [1.0, 2.0, 3.0, 4.0],
        "y_pred": [1.0, 3.0, 3.0, 2.0],
    })
    out = by_group(pred)
    assert GROUP_COLS == ("country", "station_type", "station_area", "season")
    assert list(out.columns) == ["part", "fold", "group", "value", "n", "rmse", "mae", "r2",
                                 "bias"]
    pooled_nl = out[(out.fold == "all") & (out.group == "country") & (out.value == "NL")].iloc[0]
    assert pooled_nl["n"] == 2 and pooled_nl["mae"] == pytest.approx(1.5)
    assert set(out["group"]) == set(GROUP_COLS)
    assert {"f0", "f1", "all"} == set(out["fold"])


def test_by_group_keeps_missing_group_values():
    pred = pd.DataFrame({
        "fold": ["f0"] * 2, "part": ["test"] * 2, "country": ["DE", "DE"],
        "station_type": [None, "traffic"], "station_area": ["urban"] * 2,
        "season": ["DJF"] * 2, "y_true": [1.0, 2.0], "y_pred": [1.0, 2.0],
    })
    out = by_group(pred)
    types = out[(out.group == "station_type") & (out.fold == "f0")]
    assert len(types) == 2
