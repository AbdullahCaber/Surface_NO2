import logging

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day

from no2.features import (
    FEATURE_SETS,
    NOT_FEATURES,
    add_derived,
    season,
    select_features,
)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return make_station_day()


def test_wind_speed_and_satellite_units(table):
    out = add_derived(table)
    expected = np.sqrt(table["u10"] ** 2 + table["v10"] ** 2)
    np.testing.assert_allclose(out["wind_speed"], expected)
    np.testing.assert_allclose(out["s5p_no2_umol"], table["s5p_no2"] * 1e6)


def test_missing_satellite_stays_nan(table):
    out = add_derived(table)
    cloudy = table["s5p_no2"].isna()
    assert cloudy.any()
    assert out.loc[cloudy, "s5p_no2_umol"].isna().all()


def test_cyclic_calendar_from_utc_date():
    df = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2023-12-31", "2023-07-01"])})
    out = add_derived(df)
    for name in ["month", "dow"]:
        radius = out[f"{name}_sin"] ** 2 + out[f"{name}_cos"] ** 2
        np.testing.assert_allclose(radius, 1.0)
    # December and January are neighbours on the circle, July is opposite
    jan, dec, jul = out[["month_sin", "month_cos"]].to_numpy()
    assert np.linalg.norm(jan - dec) < np.linalg.norm(jan - jul)
    # 2023-01-01 is a Sunday, 2023-12-31 also a Sunday
    dow = ["dow_sin", "dow_cos"]
    np.testing.assert_allclose(out.loc[0, dow], out.loc[1, dow])


def test_add_derived_does_not_change_input(table):
    before = table.copy()
    add_derived(table)
    pd.testing.assert_frame_equal(table, before)


def test_derived_columns_need_their_inputs(table):
    out = add_derived(table.drop(columns=["u10"]))
    assert "wind_speed" not in out.columns


def test_feature_sets_are_nested_and_exclude_identity_columns():
    s5p, met, full = (set(FEATURE_SETS[k]) for k in ["s5p", "s5p_met", "full"])
    assert FEATURE_SETS["s5p"] == ["s5p_no2_umol"]
    assert s5p < met < full
    assert {"blh", "wind_speed", "u10", "v10", "t2m", "d2m", "sp", "tp", "ssrd", "tcc"} <= met
    assert {"built_frac", "tree_frac", "ndvi", "elevation", "month_sin", "dow_cos"} <= full
    for cols in FEATURE_SETS.values():
        assert not set(cols) & set(NOT_FEATURES)
    assert {"lat", "lon", "station_id", "country", "station_type", "station_area"} <= set(
        NOT_FEATURES
    )


def test_select_skips_absent_and_all_nan_features_with_a_warning(table, caplog):
    df = add_derived(table).assign(tree_frac=np.nan)
    with caplog.at_level(logging.WARNING, logger="no2.features"):
        sel = select_features(df, "full")
    assert "ndvi" not in sel.used and "elevation" not in sel.used and "tree_frac" not in sel.used
    assert sel.skipped["ndvi"] == "not in table"
    assert sel.skipped["tree_frac"] == "all values NaN"
    assert "built_frac" in sel.used  # partly NaN is fine
    assert sel.used == [c for c in FEATURE_SETS["full"] if c in sel.used]  # order kept
    assert "ndvi" in caplog.text


def test_unknown_feature_set_fails(table):
    with pytest.raises(ValueError, match="feature_set"):
        select_features(table, "everything")


def test_season_labels():
    dates = pd.Series(pd.to_datetime(["2023-12-05", "2023-02-28", "2023-03-01", "2023-07-15",
                                      "2023-10-31"]))
    assert season(dates).tolist() == ["DJF", "DJF", "MAM", "JJA", "SON"]


def test_s5p_cal_set_is_satellite_plus_calendar():
    assert FEATURE_SETS["s5p_cal"] == ["s5p_no2_umol", "month_sin", "month_cos", "dow_sin",
                                       "dow_cos"]


def test_no_static_is_full_without_the_static_layers():
    from no2.features import STATIC

    assert FEATURE_SETS["no_static"] == [c for c in FEATURE_SETS["full"] if c not in STATIC]
    assert set(STATIC) == {"built_frac", "tree_frac", "ndvi", "elevation"}
