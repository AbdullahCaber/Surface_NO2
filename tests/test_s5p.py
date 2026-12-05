import datetime as dt

import numpy as np
import pandas as pd

from no2.sources import s5p_gee

STATIONS = pd.DataFrame({"station_id": ["A", "B"], "lat": [52.5, 52.1], "lon": [13.4, 5.1]})


class FakeEE:
    """Stands in for Earth Engine. Station B is cloudy on even days (EE drops the null value)."""

    def __init__(self, fail_if_longer_than=None):
        self.calls = []
        self.fail_if_longer_than = fail_if_longer_than

    def __call__(self, stations, first, last):
        self.calls.append((first, last))
        n = (last - first).days + 1
        if self.fail_if_longer_than and n > self.fail_if_longer_than:
            raise RuntimeError("Computation timed out.")
        rows = []
        for i in range(n):
            day = first + dt.timedelta(days=i)
            for sid in stations["station_id"]:
                row = {"station_id": sid, "date": day.isoformat(), "s5p_version": "020400"}
                if not (sid == "B" and day.day % 2 == 0):
                    row["s5p_no2"] = 1e-4 * day.day
                rows.append(row)
        return pd.DataFrame(rows)


def cfg(start, end):
    return {"period": {"start_date": start, "end_date": end},
            "s5p": {"collection": "x", "band": "y"}}


def test_to_schema_marks_cloudy_as_nan():
    raw = FakeEE()(STATIONS, dt.date(2023, 1, 1), dt.date(2023, 1, 2))
    out = s5p_gee.to_schema(raw)
    assert list(out.columns) == ["station_id", "date", "s5p_no2", "s5p_version"]
    b = out[out["station_id"] == "B"].set_index("date")["s5p_no2"]
    assert not np.isnan(b[pd.Timestamp("2023-01-01")])
    assert np.isnan(b[pd.Timestamp("2023-01-02")])


def test_to_schema_handles_column_missing_everywhere():
    raw = pd.DataFrame({"station_id": ["A"], "date": ["2023-01-02"]})  # all cloudy
    out = s5p_gee.to_schema(raw)
    assert out["s5p_no2"].isna().all() and out["s5p_no2"].dtype == float


def test_week_chunks_cover_period_without_gaps():
    chunks = s5p_gee.week_chunks(dt.date(2023, 1, 1), dt.date(2023, 1, 31))
    assert chunks[0] == (dt.date(2023, 1, 1), dt.date(2023, 1, 7))
    assert chunks[-1] == (dt.date(2023, 1, 29), dt.date(2023, 1, 31))
    assert sum((b - a).days + 1 for a, b in chunks) == 31


def test_month_is_fetched_week_by_week():
    fake = FakeEE()
    out = s5p_gee.fetch_month(fake, STATIONS, dt.date(2023, 1, 1), dt.date(2023, 1, 31))
    assert len(out) == 31 * 2
    assert len(fake.calls) == 5  # 4 full weeks + 3 days


def test_refused_week_falls_back_to_days():
    fake = FakeEE(fail_if_longer_than=3)
    out = s5p_gee.fetch_month(fake, STATIONS, dt.date(2023, 1, 1), dt.date(2023, 1, 10))
    assert len(out) == 10 * 2
    # week 1 refused -> 7 single days; days 8-10 (3 days) accepted in one request
    assert fake.calls == [(dt.date(2023, 1, 1), dt.date(2023, 1, 7))] + [
        (dt.date(2023, 1, d), dt.date(2023, 1, d)) for d in range(1, 8)
    ] + [(dt.date(2023, 1, 8), dt.date(2023, 1, 10))]


def test_download_resumes_and_refreshes_last_month(tmp_path):
    c = cfg(dt.date(2022, 12, 15), dt.date(2023, 2, 10))
    fake = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake)
    assert fake.calls[0][0] == dt.date(2022, 12, 15)    # starts at period start
    assert fake.calls[-1][1] == dt.date(2023, 2, 10)    # cut at period end
    fake2 = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake2)
    assert fake2.calls[0][0] == dt.date(2023, 2, 1)     # only the last month again
    assert all(a >= dt.date(2023, 2, 1) for a, _ in fake2.calls)

    df = s5p_gee.load(tmp_path)
    assert len(df) == (17 + 31 + 10) * 2
    assert not df.duplicated(["station_id", "date"]).any()


def test_month_is_refetched_when_stations_are_added(tmp_path):
    c = cfg(dt.date(2023, 1, 1), dt.date(2023, 2, 5))
    s5p_gee.download_months(c, STATIONS.iloc[[0]], tmp_path, fetch=FakeEE())  # only A

    fake = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake)                # A and B
    assert any(a.month == 1 for a, _ in fake.calls)  # January fetched again for B
    df = s5p_gee.load(tmp_path)
    assert set(df["station_id"]) == {"A", "B"}

    fake2 = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake2)
    assert all(a.month == 2 for a, _ in fake2.calls)  # now January is complete: skipped


def test_version_styles_are_unified():
    assert s5p_gee.normalize_version("02.09.01") == "2.9.1"
    assert s5p_gee.normalize_version("2.8.0") == "2.8.0"
    assert s5p_gee.normalize_version(None) is None
    raw = pd.DataFrame({"station_id": ["A", "A"], "date": ["2023-01-01", "2023-01-02"],
                        "s5p_no2": [1e-4, 2e-4], "s5p_version": ["02.09.01", "2.9.1"]})
    assert s5p_gee.to_schema(raw)["s5p_version"].nunique() == 1


def test_development_version_values_become_nan(tmp_path):
    pd.DataFrame({
        "station_id": ["A", "A"], "date": pd.to_datetime(["2025-05-01", "2025-05-02"]),
        "s5p_no2": [1e-4, 2e-4], "s5p_version": ["2.8.0", "03.00.DV"],
    }).to_parquet(tmp_path / "s5p_2025_05.parquet")
    df = s5p_gee.load(tmp_path)
    assert df["s5p_no2"].notna().tolist() == [True, False]
    assert len(df) == 2  # rows are kept, only the satellite value is dropped
