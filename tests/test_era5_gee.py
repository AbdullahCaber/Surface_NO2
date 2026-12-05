import datetime as dt

import numpy as np
import pandas as pd

from no2.schema import validate
from no2.sources import era5_gee

STATIONS = pd.DataFrame({"station_id": ["A", "B"], "lat": [52.5, 52.1], "lon": [13.4, 5.1]})


def fake_fetch(stations, first, last):
    rows = []
    for i in range((last - first).days + 1):
        day = first + dt.timedelta(days=i)
        for sid in stations["station_id"]:
            rows.append({"station_id": sid, "date": day.isoformat(), "blh": 500.0,
                         "u10": 1.0, "v10": -1.0, "t2m": 280.0, "d2m": 275.0, "sp": 101000.0,
                         "tp": 0.0, "ssrd": 3e5, "tcc": 0.5})
    return pd.DataFrame(rows)


def test_to_schema_has_all_columns_and_validates():
    out = era5_gee.to_schema(fake_fetch(STATIONS, dt.date(2023, 1, 1), dt.date(2023, 1, 2)))
    assert list(out.columns) == era5_gee.OUTPUT_COLUMNS
    validate(out, partial=True)


def test_missing_band_becomes_nan():
    raw = pd.DataFrame({"station_id": ["A"], "date": ["2023-01-01"], "blh": [400.0]})
    out = era5_gee.to_schema(raw)
    assert np.isnan(out.loc[0, "tcc"]) and out.loc[0, "blh"] == 400.0


def test_download_and_load(tmp_path):
    cfg = {"period": {"start_date": dt.date(2023, 1, 30), "end_date": dt.date(2023, 2, 2)}}
    era5_gee.download_months(cfg, STATIONS, tmp_path, fetch=fake_fetch)
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == [
        "era5_2023_01.parquet", "era5_2023_02.parquet"]
    df = era5_gee.load(tmp_path)
    assert len(df) == 4 * 2 and df["date"].min() == pd.Timestamp("2023-01-30")


def test_tiny_negative_accumulations_become_zero_but_large_ones_stay():
    df = pd.DataFrame({"tp": [-1e-9, -0.5, 0.002], "ssrd": [-0.3, 1e5, 2e5], "blh": [1.0] * 3})
    out = era5_gee.clip_accumulated(df)
    assert out["tp"].tolist() == [0.0, -0.5, 0.002]   # -0.5 m is a real problem: kept
    assert out["ssrd"].tolist() == [0.0, 1e5, 2e5]
