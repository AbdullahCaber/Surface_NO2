import numpy as np
import pandas as pd
import pytest

from no2.build import STATIC_COLUMNS, build_station_day, read_station_day, report, write_station_day
from no2.schema import validate

EEA_COLS = ["station_id", "country", "lat", "lon", "station_type", "station_area", "date",
            "no2_overpass", "no2_daily", "n_hours", "verified"]
ERA5_COLS = ["blh", "u10", "v10", "t2m", "d2m", "sp", "tp", "ssrd", "tcc"]


@pytest.fixture
def parts(station_day):
    eea = station_day[EEA_COLS]
    # S5P: one cloudy day missing entirely (no row) for NL002
    s5p = station_day[["station_id", "date", "s5p_no2", "s5p_version"]].iloc[[0, 1, 2]]
    era5 = station_day[["station_id", "date"] + ERA5_COLS]
    static = station_day[["station_id"] + STATIC_COLUMNS].drop_duplicates("station_id")
    return eea, s5p, era5, static


def test_join_keeps_every_eea_row(parts, station_day):
    eea, s5p, era5, static = parts
    df = build_station_day(eea, s5p, era5, static)
    assert len(df) == len(eea)
    nl_day2 = df[(df["station_id"] == "NL002") & (df["date"] == "2023-01-02")].iloc[0]
    assert np.isnan(nl_day2["s5p_no2"])      # missing source row -> NaN, not dropped
    assert nl_day2["blh"] == 700.0
    validate(df)


def test_without_static_is_partial(parts):
    eea, s5p, era5, _ = parts
    df = build_station_day(eea, s5p, era5, None)
    assert "ndvi" not in df.columns


def test_duplicate_source_rows_are_refused(parts):
    eea, s5p, era5, static = parts
    with pytest.raises(ValueError, match="duplicate"):
        build_station_day(eea, pd.concat([s5p, s5p.iloc[[0]]]), era5, static)


def test_partitioned_round_trip(parts, tmp_path):
    df = build_station_day(*parts)
    write_station_day(df, tmp_path / "station_day")
    assert (tmp_path / "station_day" / "year=2023" / "country=DE").is_dir()
    back = read_station_day(tmp_path / "station_day")
    pd.testing.assert_frame_equal(back, df, check_dtype=False)
    validate(back)


def test_report_mentions_every_country(parts):
    text = report(build_station_day(*parts))
    assert "DE" in text and "NL" in text and "usable" in text
