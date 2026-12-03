import datetime as dt

import numpy as np
import pandas as pd
import pytest

from no2.sources import eea

CFG = {
    "countries": ["DE", "NL"],
    "period": {"start_date": dt.date(2023, 1, 1), "end_date": dt.date(2023, 1, 3)},
    "target": {"overpass_hours_utc": [11, 12, 13], "min_hours_overpass": 2, "min_hours_daily": 18},
    "eea": {"pollutant": "NO2", "time_offset_hours": 1, "valid_codes": [1, 2, 3],
            "verified_code": 1},
}


def hourly(point, day, values, validity=1, verification=1):
    """24 hourly rows for one UTC day; Start is written in UTC+1 like the EEA files."""
    start_utc = pd.date_range(day, periods=len(values), freq="h")
    return pd.DataFrame({
        "Samplingpoint": point,
        "Pollutant": 8,
        "Start": start_utc + pd.Timedelta(hours=1),
        "End": start_utc + pd.Timedelta(hours=2),
        "Value": values,
        "Unit": "ug.m-3",
        "AggType": "hour",
        "Validity": validity,
        "Verification": verification,
    })


def test_daily_and_overpass_means():
    values = np.arange(24, dtype=float)  # value == UTC hour
    daily = eea.hourly_to_daily(hourly("DE/SPO.A", "2023-01-01", values), CFG)
    row = daily.iloc[0]
    assert row["sampling_point"] == "SPO.A"
    assert row["date"] == pd.Timestamp("2023-01-01")
    assert row["no2_daily"] == pytest.approx(values.mean())
    assert row["no2_overpass"] == pytest.approx(12.0)  # mean of UTC hours 11, 12, 13
    assert row["n_hours"] == 24 and row["verified"]


def test_too_few_hours_gives_nan_daily():
    daily = eea.hourly_to_daily(hourly("DE/SPO.A", "2023-01-01", np.ones(10)), CFG)
    assert np.isnan(daily.iloc[0]["no2_daily"])
    assert daily.iloc[0]["n_hours"] == 10


def test_invalid_and_negative_hours_are_ignored():
    h = hourly("DE/SPO.A", "2023-01-01", np.full(24, 10.0))
    h.loc[12, "Validity"] = -1          # UTC hour 12 invalid
    h.loc[13, "Value"] = -5.0           # UTC hour 13 negative
    row = eea.hourly_to_daily(h, CFG).iloc[0]
    assert row["n_hours"] == 22
    assert np.isnan(row["no2_overpass"])  # only UTC hour 11 left, below min_hours_overpass


def test_single_overpass_hour_is_nan():
    h = hourly("DE/SPO.A", "2023-01-01", np.full(24, 10.0))
    h.loc[[12, 13], "Validity"] = -1
    assert np.isnan(eea.hourly_to_daily(h, CFG).iloc[0]["no2_overpass"])


def test_unverified_hour_marks_day_unverified():
    h = hourly("DE/SPO.A", "2023-01-01", np.full(24, 10.0))
    h.loc[5, "Verification"] = 3
    assert not eea.hourly_to_daily(h, CFG).iloc[0]["verified"]


def test_missing_column_error_lists_columns():
    with pytest.raises(KeyError, match="Columns present"):
        eea.hourly_to_daily(pd.DataFrame({"Foo": [1]}), CFG)


@pytest.fixture
def raw_dir(tmp_path):
    # verified: station DE001 (2 days); unverified: same point day 2 (should lose) + day 3
    v = tmp_path / "verified" / "DE"
    u = tmp_path / "unverified" / "DE"
    n = tmp_path / "unverified" / "NL"
    for d in (v, u, n):
        d.mkdir(parents=True)
    pd.concat([hourly("DE/SPO.DE_1", "2023-01-01", np.full(24, 30.0)),
               hourly("DE/SPO.DE_1", "2023-01-02", np.full(24, 40.0))]).to_parquet(v / "a.parquet")
    pd.concat([hourly("DE/SPO.DE_1", "2023-01-02", np.full(24, 99.0), verification=3),
               hourly("DE/SPO.DE_1", "2023-01-03", np.full(24, 50.0), verification=3)]
              ).to_parquet(u / "b.parquet")
    hourly("NL/SPO.NL_9", "2023-01-01", np.full(24, 20.0)).to_parquet(n / "c.parquet")
    pd.DataFrame({
        "Country": ["Germany", "Netherlands", "Germany"],
        "Air Quality Station EoI Code": ["DE001", "NL009", "DE001"],
        "Sampling Point Id": ["SPO.DE_1", "SPO.NL_9", "SPO.DE_1_O3"],
        "Air Pollutant": ["NO2", "NO2", "O3"],
        "Latitude": [52.5, 52.1, 52.5],
        "Longitude": [13.4, 5.1, 13.4],
        "Air Quality Station Type": ["Traffic", "Background", "Traffic"],
        "Air Quality Station Area": ["urban", "rural-regional", "urban"],
    }).to_csv(tmp_path / "metadata.csv", index=False)
    return tmp_path


def test_process_end_to_end(raw_dir):
    out = eea.process(CFG, raw_dir)
    de = out[out["station_id"] == "DE001"].set_index("date")
    assert list(de["no2_daily"]) == [30.0, 40.0, 50.0]   # verified 40 wins over unverified 99
    assert list(de["verified"]) == [True, True, False]
    nl = out[out["station_id"] == "NL009"].iloc[0]
    assert (nl["country"], nl["station_type"], nl["station_area"]) == ("NL", "background", "rural")
