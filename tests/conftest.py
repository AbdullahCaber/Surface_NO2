import pandas as pd
import pytest


@pytest.fixture
def station_day() -> pd.DataFrame:
    """Two stations x two days, a valid station_day table."""
    return pd.DataFrame(
        {
            "station_id": ["DE001", "DE001", "NL002", "NL002"],
            "country": ["DE", "DE", "NL", "NL"],
            "lat": [52.5, 52.5, 52.1, 52.1],
            "lon": [13.4, 13.4, 5.1, 5.1],
            "station_type": ["traffic", "traffic", "background", "background"],
            "station_area": ["urban", "urban", "suburban", "suburban"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-02"] * 2),
            "no2_overpass": [41.0, float("nan"), 18.5, 20.1],
            "no2_daily": [38.2, 35.0, 17.9, 19.4],
            "n_hours": [24.0, 20.0, 24.0, 23.0],
            "verified": [True, True, True, True],
            "s5p_no2": [9.1e-5, float("nan"), 6.2e-5, 5.8e-5],
            "s5p_version": ["2.4.0"] * 4,
            "blh": [450.0, 520.0, 610.0, 700.0],
            "u10": [2.1, -1.0, 3.3, 0.4],
            "v10": [0.5, 1.2, -2.0, 1.1],
            "t2m": [275.1, 276.0, 279.3, 278.8],
            "d2m": [272.0, 273.5, 276.1, 275.0],
            "sp": [101_200.0, 100_900.0, 101_500.0, 101_300.0],
            "tp": [0.0, 0.0002, 0.0, 0.0],
            "ssrd": [350_000.0, 120_000.0, 410_000.0, 380_000.0],
            "tcc": [0.2, 0.9, 0.1, 0.3],
            "built_frac": [0.7, 0.7, 0.3, 0.3],
            "tree_frac": [0.1, 0.1, 0.4, 0.4],
            "ndvi": [0.25, 0.25, 0.55, 0.55],
            "elevation": [34.0, 34.0, 5.0, 5.0],
        }
    )
