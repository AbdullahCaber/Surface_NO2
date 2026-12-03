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


def test_month_falls_back_to_weeks_when_too_big():
    fake = FakeEE(fail_if_longer_than=10)
    out = s5p_gee.fetch_month(fake, STATIONS, dt.date(2023, 1, 1), dt.date(2023, 1, 31))
    assert len(out) == 31 * 2
    assert len(fake.calls) == 1 + 5  # one failed month request, then five weeks


def test_download_resumes_and_refreshes_last_month(tmp_path):
    c = cfg(dt.date(2022, 12, 15), dt.date(2023, 2, 10))
    fake = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake)
    assert fake.calls == [
        (dt.date(2022, 12, 15), dt.date(2022, 12, 31)),  # starts at period start
        (dt.date(2023, 1, 1), dt.date(2023, 1, 31)),
        (dt.date(2023, 2, 1), dt.date(2023, 2, 10)),     # cut at period end
    ]
    fake2 = FakeEE()
    s5p_gee.download_months(c, STATIONS, tmp_path, fetch=fake2)
    assert fake2.calls == [(dt.date(2023, 2, 1), dt.date(2023, 2, 10))]

    df = s5p_gee.load(tmp_path)
    assert len(df) == (17 + 31 + 10) * 2
    assert not df.duplicated(["station_id", "date"]).any()
