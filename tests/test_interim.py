import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day

from no2.interim import EEA_COLUMNS, coverage, join_eea_s5p, main
from no2.io import read_table
from no2.schema import validate


@pytest.fixture(scope="module")
def parts():
    full = make_station_day()
    eea = full[EEA_COLUMNS]
    s5p = full[["station_id", "date", "s5p_no2", "s5p_version"]]
    # the satellite has no row at all for some station-days, and its dates are in [us]
    s5p = s5p.iloc[::2].assign(date=lambda d: d["date"].astype("datetime64[us]"))
    return eea.assign(date=eea["date"].astype("datetime64[ns]")), s5p


def test_left_join_keeps_every_eea_row_and_missing_satellite_is_nan(parts):
    eea, s5p = parts
    df = join_eea_s5p(eea, s5p)
    assert len(df) == len(eea)
    matched = df.merge(s5p[["station_id", "date"]].assign(has=True), on=["station_id", "date"],
                       how="left")["has"].fillna(False).to_numpy(dtype=bool)
    assert df.loc[~matched, "s5p_no2"].isna().all()
    assert not (df["s5p_no2"] == 0).any()
    validate(df, partial=True)


def test_column_order_follows_the_schema(parts):
    df = join_eea_s5p(*parts)
    assert list(df.columns) == EEA_COLUMNS[:7] + EEA_COLUMNS[7:] + ["s5p_no2", "s5p_version"]


def test_duplicate_satellite_rows_are_refused(parts):
    eea, s5p = parts
    with pytest.raises(ValueError, match="duplicate"):
        join_eea_s5p(eea, pd.concat([s5p, s5p.iloc[[0]]]))


def test_missing_columns_are_reported(parts):
    eea, s5p = parts
    with pytest.raises(KeyError, match="s5p_no2"):
        join_eea_s5p(eea, s5p.drop(columns="s5p_no2"))


def test_coverage_report(parts):
    df = join_eea_s5p(*parts)
    cov = coverage(df)
    year = df["date"].dt.year
    assert cov["rows"].loc["DE", 2023] == int(((df.country == "DE") & (year == 2023)).sum())
    cloudy = df[(df.country == "NL") & (year == 2024)]["s5p_no2"].isna().mean()
    assert cov["cloudy_share"].loc["NL", 2024] == pytest.approx(cloudy)
    assert cov["verified_share"][2026] == pytest.approx(df[year == 2026]["verified"].mean())


def test_main_writes_partitioned_tree_and_report(parts, tmp_path):
    eea, s5p = parts
    eea.to_parquet(tmp_path / "eea.parquet")
    s5p.to_parquet(tmp_path / "s5p.parquet")
    out = tmp_path / "scratch" / "station_day_s5p"
    code = main(["--eea", str(tmp_path / "eea.parquet"), "--s5p", str(tmp_path / "s5p.parquet"),
                 "--out", str(out)])
    assert code == 0
    assert (out / "year=2024" / "country=IT").is_dir()
    back = read_table(out)
    assert len(back) == len(eea)
    assert np.isclose(back["s5p_no2"].notna().mean(), 0.5 * (1 - 0.32), atol=0.05)
    assert "verified" in (out.parent / "station_day_s5p_report.txt").read_text(encoding="utf-8")


def test_main_refuses_to_write_into_processed(parts, tmp_path):
    eea, s5p = parts
    eea.to_parquet(tmp_path / "eea.parquet")
    s5p.to_parquet(tmp_path / "s5p.parquet")
    code = main(["--eea", str(tmp_path / "eea.parquet"), "--s5p", str(tmp_path / "s5p.parquet"),
                 "--out", str(tmp_path / "data" / "processed" / "station_day")])
    assert code == 2


def test_dates_with_a_time_of_day_still_match(parts):
    eea, s5p = parts
    with_time = s5p.assign(date=s5p["date"] + pd.Timedelta(hours=11, minutes=30))
    df = join_eea_s5p(eea, with_time)
    assert df["s5p_no2"].notna().sum() == s5p["s5p_no2"].notna().sum()


def test_no_match_at_all_is_an_error(parts):
    eea, s5p = parts
    shifted = s5p.assign(date=s5p["date"] + pd.Timedelta(days=4000))
    with pytest.raises(ValueError, match="no S5P row matches"):
        join_eea_s5p(eea, shifted)


def test_unmatched_count_ignores_missing_versions(parts, caplog):
    eea, s5p = parts
    extra = pd.DataFrame({"station_id": ["XX999"], "date": [pd.Timestamp("2023-01-01")],
                          "s5p_no2": [1e-5], "s5p_version": [None]})
    no_version = s5p.assign(s5p_version=None)
    with caplog.at_level("INFO", logger="no2.interim"):
        join_eea_s5p(eea, pd.concat([no_version, extra], ignore_index=True))
    assert "1 S5P rows have no EEA row" in caplog.text
