import datetime as dt

from no2.config import load_sources, months_between


def test_months_between_crosses_year():
    assert months_between(dt.date(2022, 11, 15), dt.date(2023, 2, 1)) == [
        (2022, 11), (2022, 12), (2023, 1), (2023, 2)
    ]


def test_sources_config_loads():
    cfg = load_sources()
    assert cfg["period"]["start_date"] == dt.date(2022, 1, 1)
    assert cfg["period"]["end_date"] > cfg["period"]["start_date"]
