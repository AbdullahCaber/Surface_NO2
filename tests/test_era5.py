import datetime as dt

import numpy as np
import pandas as pd
import pytest

from no2.config import months_between
from no2.sources import era5

xr = pytest.importorskip("xarray")


def test_months_between_crosses_year():
    assert months_between(dt.date(2022, 11, 15), dt.date(2023, 2, 1)) == [
        (2022, 11), (2022, 12), (2023, 1), (2023, 2)
    ]


def test_request_matches_cds_form():
    cfg = {
        "bbox": [56, -10, 35, 25],
        "era5": {"variables": ["boundary_layer_height"], "time": "12:00"},
    }
    req = era5.build_request(cfg, 2023, 2, 28)
    assert req["day"][0] == "01" and req["day"][-1] == "28"
    assert req["time"] == ["12:00"] and req["area"] == [56, -10, 35, 25]


def test_sample_at_stations_picks_nearest_cell(tmp_path):
    times = pd.to_datetime(["2023-01-01 12:00", "2023-01-02 12:00"])
    lats = np.array([53.0, 52.75, 52.5])  # ERA5 latitudes are descending
    lons = np.array([13.0, 13.25, 13.5])
    blh = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    ds = xr.Dataset(
        {"blh": (("valid_time", "latitude", "longitude"), blh)},
        coords={"valid_time": times, "latitude": lats, "longitude": lons},
    )
    path = tmp_path / "era5_2023_01.nc"
    ds.to_netcdf(path)

    stations = pd.DataFrame({"station_id": ["A"], "lat": [52.52], "lon": [13.41]})
    out = era5.sample_at_stations([path], stations)

    assert list(out.columns) == ["station_id", "date", "blh"]
    assert out["date"].tolist() == list(pd.to_datetime(["2023-01-01", "2023-01-02"]))
    # nearest cell is lat 52.5 (index 2), lon 13.5 (index 2)
    assert out["blh"].tolist() == [blh[0, 2, 2], blh[1, 2, 2]]


class FakeClient:
    """Stands in for cdsapi.Client: records requests and writes a tiny NetCDF."""

    def __init__(self):
        self.requests = []

    def retrieve(self, dataset, request):
        self.requests.append(request)
        client = self

        class Result:
            def download(self, target):
                xr.Dataset({"blh": ("x", [1.0])}).to_netcdf(target)
                return target

        _ = client
        return Result()


def test_download_skips_finished_months_but_refreshes_last(tmp_path):
    cfg = {
        "period": {"start_date": dt.date(2023, 1, 1), "end_date": dt.date(2023, 3, 10)},
        "bbox": [56, -10, 35, 25],
        "era5": {"dataset": "x", "variables": ["blh"], "time": "12:00"},
    }
    client = FakeClient()
    era5.download_months(cfg, tmp_path, client=client)
    assert len(client.requests) == 3
    assert client.requests[-1]["day"][-1] == "10"  # last month cut at end date

    client2 = FakeClient()
    era5.download_months(cfg, tmp_path, client=client2)
    assert len(client2.requests) == 1  # only the last (unfinished) month again


def test_zip_with_two_netcdfs_is_merged(tmp_path):
    import zipfile

    a, b = tmp_path / "instant.nc", tmp_path / "accum.nc"
    xr.Dataset({"blh": ("x", [1.0])}).to_netcdf(a)
    xr.Dataset({"tp": ("x", [0.5])}).to_netcdf(b)
    z = tmp_path / "dl.part"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(a, a.name)
        zf.write(b, b.name)

    target = tmp_path / "era5_2023_01.nc"
    era5._unpack_to_single_netcdf(z, target)
    merged = xr.open_dataset(target)
    assert {"blh", "tp"} <= set(merged.data_vars)
    merged.close()
