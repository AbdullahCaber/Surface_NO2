import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day, write_station_day_tree

from no2.config import ROOT
from no2.evaluation.station_errors import group_errors, station_errors, type_effect
from no2.evaluation.versions import (
    attach_version,
    bias_by_version,
    monthly_bias,
    step_at_switches,
    switch_dates,
    version_share,
)
from no2.features import FEATURE_SETS, STATIC, add_derived, version_number
from no2.io import Filters, apply_filters
from no2.run import run
from no2.scenario import ConfigError, load_scenario

SCEN = ROOT / "configs" / "scenarios"


@pytest.fixture(scope="module")
def table():
    return make_station_day()


@pytest.fixture(scope="module")
def data_dir(table, tmp_path_factory):
    return write_station_day_tree(table, tmp_path_factory.mktemp("d") / "station_day")


def fast(name, data_dir):
    s = load_scenario(next(SCEN.rglob(f"{name}.yaml")))
    return dataclasses.replace(s, data_path=data_dir, n_jobs=1,
                               model_params={"n_estimators": 20})


# ------------------------------------------------------------------ scenarios and features


def test_every_experiment_scenario_loads():
    paths = sorted(SCEN.glob("exp_*/*.yaml"))
    assert len(paths) == 35
    for p in paths:
        assert load_scenario(p).name == p.stem


def test_leave_one_static_out_sets():
    for name in STATIC:
        fs = FEATURE_SETS[f"no_{name.split('_')[0]}"]
        assert name not in fs and len(fs) == len(FEATURE_SETS["full"]) - 1
    assert FEATURE_SETS["full_version"][-1] == "s5p_version_num"


def test_version_number():
    v = version_number(pd.Series(["2.8.0", "2.10.1", None, "03.00.DV"], dtype="string"))
    assert v.iloc[0] == pytest.approx(2.08) and v.iloc[1] == pytest.approx(2.10)
    assert np.isnan(v.iloc[2])
    assert v.iloc[3] == pytest.approx(3.0)


def test_version_filter_keeps_prefix_only(table):
    out = apply_filters(table, "no2_overpass", Filters(only_verified=False,
                                                       s5p_versions=("2.6",)))
    assert set(out.df["s5p_version"]) == {"2.6.0"}
    assert "s5p_version" in out.dropped
    plain = apply_filters(table, "no2_overpass", Filters(only_verified=False))
    assert "s5p_version" not in plain.dropped


def test_bad_version_filter_is_rejected(tmp_path):
    text = (SCEN / "exp_c" / "c_version_same.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "c_version_same.yaml"
    bad.write_text(text.replace("  - '2.8'", "  - true"), encoding="utf-8")
    with pytest.raises(ConfigError, match="s5p_versions"):
        load_scenario(bad)


# ------------------------------------------------------------------ run outputs


def test_run_saves_train_stations(data_dir, tmp_path):
    run(fast("h1_random_station_lgbm", data_dir), tmp_path)
    folder = tmp_path / "h1_random_station_lgbm"
    train = json.loads((folder / "train_stations.json").read_text())
    pred = pd.read_parquet(folder / "predictions.parquet")
    for fold, g in pred[pred["part"] == "test"].groupby("fold"):
        assert not set(g["station_id"]) & set(train[fold])  # unseen stations


# ------------------------------------------------------------------ experiment A


def test_station_errors_and_type_effect(data_dir, tmp_path):
    run(fast("h1_random_station_lgbm", data_dir), tmp_path)
    folder = tmp_path / "h1_random_station_lgbm"
    pred = pd.read_parquet(folder / "predictions.parquet")
    train = json.loads((folder / "train_stations.json").read_text())

    by_type = group_errors(pred, "station_type")
    assert by_type["n"].sum() == len(pred)
    assert (by_type["nrmse"] == by_type["rmse"] / by_type["mean_obs"]).all()

    st = station_errors(pred, train, pred[["station_id", "lat", "lon"]])
    assert st["station_id"].is_unique
    assert (st["dist_train_km"] > 0).all()   # every test station is outside training

    eff = type_effect(st, min_rows=1)
    assert eff["term"].iloc[0] == "intercept"
    assert any(t.startswith("station_type=") for t in eff["term"])
    assert np.isfinite(eff["coef"]).all()


def test_random_split_has_zero_distance(data_dir, tmp_path):
    run(fast("h1_random_lgbm", data_dir), tmp_path)
    folder = tmp_path / "h1_random_lgbm"
    pred = pd.read_parquet(folder / "predictions.parquet")
    train = json.loads((folder / "train_stations.json").read_text())
    st = station_errors(pred, train, pred[["station_id", "lat", "lon"]])
    assert (st["dist_train_km"] == 0).all()


# ------------------------------------------------------------------ experiment C


def test_version_tables(table):
    share = version_share(table, "year")
    assert np.allclose(share.sum(axis=1), 1)
    sw = switch_dates(table)
    assert list(sw["version"]) == ["2.4", "2.6"]
    assert sw["first_dominant_month"].iloc[1] == pd.Timestamp("2024-07-01")


def test_step_is_found_at_a_version_switch(table):
    """Predictions 10% too high after the switch: the step must be about +0.10."""
    df = add_derived(table.dropna(subset=["no2_overpass", "s5p_no2"]))
    after = df["date"] >= "2024-07-01"
    pred = df[["station_id", "date"]].assign(
        y_true=df["no2_overpass"], y_pred=df["no2_overpass"] * np.where(after, 1.10, 1.0))
    pv = attach_version(pred, table)
    monthly = monthly_bias(pv)
    steps = step_at_switches(monthly, switch_dates(table))
    assert steps["step"].iloc[0] == pytest.approx(0.10, abs=1e-6)
    bv = bias_by_version(pv)
    assert set(bv["minor"]) == {"2.4", "2.6"}
