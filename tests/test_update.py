import datetime as dt
import importlib.util
import shutil

import numpy as np
import pandas as pd
import pytest
from test_eea import (
    CFG,
    hourly,
    raw_dir,  # noqa: F401  (fixture)
)
from test_s5p import STATIONS, FakeEE, cfg

from no2.build import read_station_day, write_station_day
from no2.config import ROOT
from no2.sources import eea, s5p_gee
from no2.update import refresh_start, replace_from, stations_without_static, years_between


def rows(station, days, value):
    return pd.DataFrame({"station_id": station, "date": pd.to_datetime(days), "x": value})


# ---------------------------------------------------------------- helpers


def test_refresh_start_looks_back_and_respects_period():
    start = dt.date(2022, 1, 1)
    assert refresh_start(dt.date(2026, 11, 30), start, 30) == dt.date(2026, 11, 1)
    assert refresh_start(dt.date(2022, 1, 10), start, 30) == start
    assert refresh_start(None, start, 30) == start


def test_replace_from_keeps_old_days_and_takes_new_ones():
    old = pd.concat([rows("A", ["2026-11-01", "2026-11-02", "2026-11-03"], 1.0),
                     rows("B", ["2026-11-01", "2026-11-03"], 1.0)])
    new = pd.concat([rows("A", ["2026-11-02", "2026-11-03", "2026-11-04"], 2.0),
                     rows("C", ["2026-11-04"], 2.0)])
    out = replace_from(old, new, dt.date(2026, 11, 2)).set_index(["station_id", "date"])["x"]
    assert out[("A", pd.Timestamp("2026-11-01"))] == 1.0       # before the window: old
    assert out[("A", pd.Timestamp("2026-11-03"))] == 2.0       # in the window: new
    assert ("B", pd.Timestamp("2026-11-03")) not in out.index  # dropped from the new window
    assert ("B", pd.Timestamp("2026-11-01")) in out.index      # B's older row stays
    assert ("C", pd.Timestamp("2026-11-04")) in out.index      # new station
    assert not out.index.duplicated().any()


def test_replace_from_ignores_new_rows_before_the_window():
    old = rows("A", ["2026-11-01"], 1.0)
    new = rows("A", ["2026-11-01", "2026-11-02"], 2.0)
    out = replace_from(old, new, dt.date(2026, 11, 2))
    assert list(out["x"]) == [1.0, 2.0]


def test_only_new_stations_need_static():
    stations = pd.DataFrame({"station_id": ["A", "B"]})
    assert list(stations_without_static(stations, pd.DataFrame({"station_id": ["A"]}))
                ["station_id"]) == ["B"]
    assert len(stations_without_static(stations, None)) == 2


def test_years_between():
    assert years_between(dt.date(2025, 12, 1), dt.date(2026, 1, 5)) == [2025, 2026]


# ---------------------------------------------------------------- sources


def test_month_overlapping_the_window_is_fetched_again(tmp_path):
    # first run ended 15 Jan: January was the last month and stopped there
    s5p_gee.download_months(cfg(dt.date(2022, 12, 1), dt.date(2023, 1, 15)), STATIONS,
                            tmp_path, fetch=FakeEE())
    c = cfg(dt.date(2022, 12, 1), dt.date(2023, 2, 10))
    fake = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake, refresh_from=dt.date(2023, 1, 10))
    months = {a.month for a, _ in fake.calls}
    assert months == {1, 2}                       # December untouched, January completed
    df = s5p_gee.load(tmp_path)
    assert df["date"].max() == pd.Timestamp("2023-02-10")
    assert (df["date"].dt.month == 1).sum() == 31 * 2


def test_eea_process_window(raw_dir):  # noqa: F811
    out = eea.process(CFG, raw_dir, start=dt.date(2023, 1, 2), end=dt.date(2023, 1, 3))
    assert out["date"].min() == pd.Timestamp("2023-01-02")
    de = out[out["station_id"] == "DE001"].set_index("date")["no2_daily"]
    assert list(de) == [40.0, 50.0]    # verified still wins inside the window


def test_hourly_file_is_cut_to_the_window(tmp_path):
    path = tmp_path / "a.parquet"
    pd.concat([hourly("DE/SPO.A", d, np.full(24, 1.0))
               for d in ["2023-01-01", "2023-01-02", "2023-01-03"]]).to_parquet(path)
    df = eea.read_hourly_file(path, pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-02"))
    t = pd.to_datetime(df["Start"])
    assert t.min() >= pd.Timestamp("2023-01-02") and t.max() < pd.Timestamp("2023-01-03")


# ---------------------------------------------------------------- build


def test_only_the_given_years_are_rewritten(station_day, tmp_path):
    two_years = pd.concat([station_day,
                           station_day.assign(date=station_day["date"] + pd.DateOffset(years=1))])
    write_station_day(two_years, tmp_path)
    changed = two_years.assign(no2_daily=-1.0)
    write_station_day(changed, tmp_path, years=[2024])
    back = read_station_day(tmp_path)
    assert len(back) == len(two_years)
    assert (back.loc[back["date"].dt.year == 2023, "no2_daily"] > 0).all()   # untouched
    assert (back.loc[back["date"].dt.year == 2024, "no2_daily"] == -1).all()  # rewritten


# ---------------------------------------------------------------- script, end to end


@pytest.fixture
def update_script():
    spec = importlib.util.spec_from_file_location("update_script", ROOT / "scripts" / "update.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_update_end_to_end(update_script, raw_dir, tmp_path_factory, monkeypatch,  # noqa: F811
                           station_day):
    """Old table ends 2 Jan; the update must add 3 Jan from the raw files and rebuild."""
    root = tmp_path_factory.mktemp("proj")
    interim = root / "data" / "interim"
    interim.mkdir(parents=True)
    shutil.copytree(raw_dir, root / "data" / "raw" / "eea")
    c = dict(CFG, period={"start_date": dt.date(2023, 1, 1), "end_date": dt.date(2023, 1, 3)},
             paths={"raw": "data/raw", "interim": "data/interim", "processed": "data/processed"},
             s5p={"collection": "x", "band": "y"})

    first = eea.process(dict(c, period={**c["period"], "end_date": dt.date(2023, 1, 2)}),
                        root / "data" / "raw" / "eea")
    first.to_parquet(interim / "eea_station_day.parquet")
    static = station_day[["station_id", "built_frac", "tree_frac", "ndvi", "elevation"]]
    static.drop_duplicates("station_id").iloc[[0]].to_parquet(interim / "static.parquet")

    met_cols = ["blh", "u10", "v10", "t2m", "d2m", "sp", "tp", "ssrd", "tcc"]

    def fake_met(cfg_, stations, raw, refresh_from=None):
        days = pd.date_range(cfg_["period"]["start_date"], cfg_["period"]["end_date"])
        df = pd.MultiIndex.from_product([stations["station_id"], days],
                                        names=["station_id", "date"]).to_frame(index=False)
        for col in met_cols:
            df[col] = station_day[col].iloc[0]  # realistic values (schema ranges)
        raw.mkdir(parents=True, exist_ok=True)
        df.to_parquet(raw / "era5_2023_01.parquet")

    def fake_static(stations):
        return stations[["station_id"]].assign(built_frac=0.5, tree_frac=0.1, ndvi=0.3,
                                               elevation=10.0)

    downloads = []
    monkeypatch.setattr(update_script, "ROOT", root)
    monkeypatch.setattr(update_script, "load_sources", lambda: c)
    monkeypatch.setattr(update_script.eea, "download",
                        lambda *a, **k: downloads.append(k))
    real_s5p = s5p_gee.download_months
    monkeypatch.setattr(update_script.s5p_gee, "download_months",
                        lambda cfg_, st, raw, refresh_from=None: real_s5p(
                            cfg_, st, raw, fetch=FakeEE(), refresh_from=refresh_from))
    monkeypatch.setattr(update_script.era5_gee, "download_months", fake_met)
    monkeypatch.setattr(update_script.static_gee, "download", fake_static)
    monkeypatch.setattr("sys.argv", ["update.py", "--refresh-days", "1"])

    update_script.main()

    assert downloads == [{"datasets": ["unverified"], "overwrite": True}]
    out = read_station_day(root / "data" / "processed" / "station_day")
    de = out[out["station_id"] == "DE001"].set_index("date")
    assert list(de["no2_daily"]) == [30.0, 40.0, 50.0]
    assert de["s5p_no2"].notna().all() and de["blh"].notna().all()
    assert out["ndvi"].notna().all()                       # NL009 got static features
    assert (root / "data" / "processed" / "report.txt").exists()


def test_full_rewrite_leaves_no_old_year_folders(station_day, tmp_path):
    old = station_day.assign(date=station_day["date"] - pd.DateOffset(years=2))
    write_station_day(old, tmp_path)
    write_station_day(station_day, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["year=2023"]
