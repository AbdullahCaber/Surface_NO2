import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day, write_station_day_tree

from no2.io import Filters, apply_filters, load_station_day, read_table


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return make_station_day()


ALL_YEARS = Filters(date_start="2022-01-01", date_end="2026-12-31", only_verified=False)


def test_default_filters():
    f = Filters()
    assert (f.date_start, f.date_end, f.only_verified) == ("2022-01-01", "2025-12-31", True)
    assert f.max_target == 500.0


def test_reads_every_partition_with_random_file_names(table, tmp_path):
    root = write_station_day_tree(table, tmp_path / "station_day")
    files = sorted(root.rglob("*.parquet"))
    files[0].rename(files[0].with_name("zz-some-other-name.parquet"))

    df = read_table(root)

    assert len(df) == len(table)
    assert set(df["country"]) == {"DE", "NL", "IT"}
    assert "year" not in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_missing_directory_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="station_day"):
        read_table(tmp_path / "station_day")


def test_keeps_only_rows_with_target_and_satellite(table):
    out = apply_filters(table, "no2_overpass", ALL_YEARS)
    expected = table["no2_overpass"].notna() & table["s5p_no2"].notna()
    assert len(out.df) == int(expected.sum())
    assert out.df["s5p_no2"].notna().all() and out.df["no2_overpass"].notna().all()


def test_default_date_range_drops_2026(table):
    out = apply_filters(table, "no2_overpass", Filters(only_verified=False))
    assert out.df["date"].max() <= pd.Timestamp("2025-12-31")
    assert out.dropped["date_range"] == (
        table[table["date"].dt.year == 2026].groupby("country").size().to_dict()
    )


def test_only_verified_drops_unverified(table):
    out = apply_filters(table, "no2_overpass", Filters())
    assert out.df["verified"].all()
    assert sum(out.dropped["only_verified"].values()) > 0


def test_dropped_counts_add_up_per_country(table):
    out = apply_filters(table, "no2_daily", Filters())
    for country, n_read in table.groupby("country").size().items():
        n_dropped = sum(step.get(country, 0) for step in out.dropped.values())
        n_kept = int((out.df["country"] == country).sum())
        assert n_dropped + n_kept == n_read
    assert list(out.dropped) == ["date_range", "only_verified", "max_target", "target_notna",
                                 "s5p_notna"]
    assert out.n_rows_read == len(table)


def test_verified_share_by_year_is_measured_before_the_verified_filter(table):
    out = apply_filters(table, "no2_overpass", ALL_YEARS)
    expected = table.groupby(table["date"].dt.year)["verified"].mean()
    assert set(out.verified_share_by_year) == {2022, 2023, 2024, 2025, 2026}
    for year, share in expected.items():
        assert out.verified_share_by_year[year] == pytest.approx(share)
    assert out.verified_share_by_year[2026] < 0.6


def test_filters_log_dropped_rows_per_country(table, caplog):
    with caplog.at_level(logging.INFO, logger="no2.io"):
        apply_filters(table, "no2_overpass", Filters())
    text = caplog.text
    assert "only_verified" in text and "DE" in text and "verified share" in text


def test_input_is_not_changed(table):
    before = table.copy()
    apply_filters(table, "no2_overpass", Filters())
    pd.testing.assert_frame_equal(table, before)


def test_missing_target_column_fails(table):
    with pytest.raises(KeyError, match="no2_overpass"):
        apply_filters(table.drop(columns="no2_overpass"), "no2_overpass", Filters())


def test_bad_date_range_fails(table):
    backwards = Filters(date_start="2025-01-01", date_end="2024-01-01")
    with pytest.raises(ValueError, match="date_start"):
        apply_filters(table, "no2_overpass", backwards)


def test_nan_is_never_turned_into_zero(table):
    out = apply_filters(table, "no2_overpass", ALL_YEARS)
    raw_nan = table.loc[table["blh"].isna()]
    kept = out.df.merge(raw_nan[["station_id", "date"]], on=["station_id", "date"])
    assert kept["blh"].isna().all()
    assert not np.any(out.df["blh"] == 0)


def test_load_station_day_reads_and_filters(table, tmp_path):
    root = write_station_day_tree(table, Path(tmp_path) / "station_day")
    out = load_station_day(root, "no2_overpass", Filters())
    assert 0 < len(out.df) < len(table)
    assert out.n_rows_read == len(table)


def test_max_target_drops_implausible_values_in_either_target(table):
    bad = table.copy()
    bad.loc[0, "no2_overpass"] = 9724.1   # overpass too high
    bad.loc[1, "no2_daily"] = 1198.5      # daily too high, overpass fine
    bad.loc[2, "no2_overpass"] = 500.0    # at the limit: kept
    out = apply_filters(bad, "no2_overpass", ALL_YEARS)
    keys = set(zip(out.df["station_id"], out.df["date"], strict=True))
    row = lambda i: (bad.loc[i, "station_id"], bad.loc[i, "date"])  # noqa: E731
    assert row(0) not in keys and row(1) not in keys
    usable = lambda i: bad.loc[i, ["no2_overpass", "s5p_no2"]].notna().all()  # noqa: E731
    assert (row(2) in keys) == usable(2)
    assert sum(out.dropped["max_target"].values()) == 2


def test_max_target_counts_by_country_and_year(table):
    bad = table.copy()
    bad.loc[0, "no2_overpass"] = 9724.1
    out = apply_filters(bad, "no2_overpass", ALL_YEARS)
    country, year = bad.loc[0, "country"], int(bad.loc[0, "date"].year)
    assert out.dropped_over_max_target == {country: {year: 1}}


def test_max_target_applies_to_both_target_columns(table):
    out = apply_filters(table, "no2_daily", Filters(only_verified=False, max_target=1.0))
    assert sum(out.dropped["max_target"].values()) > 0
    assert (out.df["no2_daily"] <= 1.0).all()
    assert (out.df["no2_overpass"].dropna() <= 1.0).all()
    assert out.df["no2_overpass"].isna().any()  # NaN in the other column is not dropped
