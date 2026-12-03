import pytest

from no2.schema import SchemaError, validate


def test_valid_table_passes(station_day):
    assert validate(station_day) is station_day


def test_missing_required_column_fails(station_day):
    with pytest.raises(SchemaError, match="missing required columns"):
        validate(station_day.drop(columns=["blh"]))


def test_partial_allows_missing_columns(station_day):
    validate(station_day[["station_id", "date", "no2_daily"]], partial=True)


def test_unknown_column_fails(station_day):
    with pytest.raises(SchemaError, match="unknown columns"):
        validate(station_day.assign(weekday=1))


def test_bad_category_fails(station_day):
    bad = station_day.copy()
    bad.loc[0, "station_type"] = "Traffic"
    with pytest.raises(SchemaError, match="station_type"):
        validate(bad)


def test_negative_concentration_fails(station_day):
    bad = station_day.copy()
    bad.loc[0, "no2_daily"] = -1.0
    with pytest.raises(SchemaError, match="no2_daily"):
        validate(bad)


def test_duplicate_station_day_fails(station_day):
    with pytest.raises(SchemaError, match="duplicate"):
        validate(station_day.iloc[[0, 0, 1, 2, 3]])
