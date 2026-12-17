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
    assert len(paths) == 48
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


def test_version_filter_with_missing_versions(table):
    """pyarrow-backed strings with NA (as read from parquet) must not break the filter."""
    t = table.copy()
    t["s5p_version"] = t["s5p_version"].astype("string[pyarrow]")
    t.loc[t.index[:50], "s5p_version"] = pd.NA
    out = apply_filters(t, "no2_overpass", Filters(only_verified=False, s5p_versions=("2.6",)))
    assert set(out.df["s5p_version"]) == {"2.6.0"}


def test_version_filter_keeps_prefix_only(table):
    out = apply_filters(table, "no2_overpass", Filters(only_verified=False,
                                                       s5p_versions=("2.6",)))
    assert set(out.df["s5p_version"]) == {"2.6.0"}
    assert "s5p_version" in out.dropped
    plain = apply_filters(table, "no2_overpass", Filters(only_verified=False))
    assert "s5p_version" not in plain.dropped


def test_bad_version_filter_is_rejected(tmp_path):
    text = (SCEN / "exp_c" / "c_version_mixed.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "c_version_mixed.yaml"
    text = text.replace("  max_target: 500\n", "  max_target: 500\n  s5p_versions:\n  - true\n")
    bad.write_text(text, encoding="utf-8")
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


# ------------------------------------------------------------------ experiment E


def _country_pred(offset_by_country):
    rng = np.random.default_rng(1)
    rows = []
    for c, off in offset_by_country.items():
        for s in range(12):
            y = rng.uniform(10, 40, 30)
            rows.append(pd.DataFrame({"country": c, "station_id": f"{c}{s}", "y_true": y,
                                      "y_pred": y + off + rng.normal(0, 1, 30)}))
    return pd.concat(rows, ignore_index=True)


def test_offset_recalibration_removes_country_bias():
    from no2.evaluation.recalibration import overall, recalibrate, summarize_recalibration
    pred = _country_pred({"ES": 5.0, "DE": -3.0})
    draws = recalibrate(pred, k_values=(0, 3), n_draws=10)
    s = summarize_recalibration(draws).set_index(["country", "k", "method"])
    assert s.loc[("ES", 0, "offset"), "bias_before"] == pytest.approx(5.0, abs=0.3)
    assert abs(s.loc[("ES", 3, "offset"), "bias_after"]) < 0.5
    assert abs(s.loc[("DE", 3, "offset"), "bias_after"]) < 0.5
    assert s.loc[("ES", 3, "offset"), "share_improved"] == 1.0
    # k = 0 changes nothing
    assert (draws[draws["k"] == 0]["rmse_after"] == draws[draws["k"] == 0]["rmse_before"]).all()
    # reference stations are never scored: 12 stations - 3
    assert (draws[draws["k"] == 3]["n_stations"] == 9).all()
    tot = overall(draws).set_index(["k", "method"])
    assert tot.loc[(3, "linear"), "rmse_after"] < tot.loc[(3, "linear"), "rmse_before"]


def test_bias_by_year(table):
    from no2.evaluation.versions import bias_by_year
    df = table.dropna(subset=["no2_overpass"])
    pred = df[["station_id", "date"]].assign(y_true=df["no2_overpass"],
                                            y_pred=df["no2_overpass"] + 1.0)
    out = bias_by_year(pred)
    assert np.allclose(out["bias"], 1.0)


# ------------------------------------------------------------------ experiment F


def test_local_static_download_with_fake_fetchers():
    from no2.sources import static_gee
    stations = pd.DataFrame({"station_id": ["A", "B", "C"], "lat": [50.0, 51, 52],
                             "lon": [4.0, 5, 6]})

    def fake(b):
        return lambda s: pd.DataFrame({"station_id": s["station_id"],
                                       f"built_frac_{b}": 0.5, f"tree_frac_{b}": 0.1})

    out = static_gee.download_local(stations, {b: fake(b) for b in static_gee.LOCAL_BUFFERS})
    assert list(out.columns) == ["station_id", *[c for b in (100, 300) for c in
                                                 (f"built_frac_{b}", f"tree_frac_{b}")]]
    assert len(out) == 3 and out.notna().all().all()


def test_station_type_one_hot_and_feature_sets(table):
    df = add_derived(table)
    traffic = df["station_type"] == "traffic"
    assert (df.loc[traffic, "is_traffic"] == 1).all()
    assert (df.loc[~traffic & df["station_type"].notna(), "is_traffic"] == 0).all()
    assert set(FEATURE_SETS["full_type"]) - set(FEATURE_SETS["full"]) == {
        "is_traffic", "is_industrial", "is_urban", "is_suburban"}
    assert set(FEATURE_SETS["full_local"]) - set(FEATURE_SETS["full"]) == {
        "built_frac_100", "built_frac_300", "tree_frac_100", "tree_frac_300"}


def test_local_columns_pass_the_schema(station_day):
    from no2.schema import validate
    df = station_day.assign(built_frac_100=0.3, built_frac_300=0.2, tree_frac_100=0.0,
                            tree_frac_300=0.1)
    validate(df)
    with pytest.raises(Exception, match="built_frac_100"):
        validate(df.assign(built_frac_100=1.5))


# ------------------------------------------------------------------ bootstrap


def _boot_pred(noise, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(40):
        y = rng.uniform(5, 40, 25) + s
        rows.append(pd.DataFrame({"station_id": f"S{s}", "y_true": y,
                                  "y_pred": y + rng.normal(0, noise, 25)}))
    return pd.concat(rows, ignore_index=True)


def test_paired_bootstrap():
    from no2.evaluation.bootstrap import paired_bootstrap
    a = _boot_pred(5.0, 0)
    same = paired_bootstrap(a, a, n_boot=200).set_index("metric")
    assert same.loc["r2", "diff"] == 0 and same.loc["r2", "ci_low"] == 0
    assert not same.loc["r2", "significant"]
    better = paired_bootstrap(a, _boot_pred(2.0, 1), n_boot=200).set_index("metric")
    assert better.loc["rmse", "diff"] < 0 and better.loc["rmse", "ci_high"] < 0
    assert better.loc["r2", "significant"]
    # pooled metrics match a direct computation
    err = a["y_pred"] - a["y_true"]
    assert same.loc["rmse", "a"] == pytest.approx(float(np.sqrt((err**2).mean())))
