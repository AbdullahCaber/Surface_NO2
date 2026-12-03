"""ERA5 meteorology at 12:00 UTC from the Copernicus Climate Data Store.

Two steps:
1. download_months(): one CDS request per month over the bbox, saved as
   data/raw/era5/era5_YYYY_MM.nc. Finished months are skipped, so the script can
   be stopped and restarted at any time. The month that is still running (or the
   last one, cut at `end`) is always downloaded again, so updates pick up new days.
2. sample_at_stations(): nearest ERA5 grid cell for each station -> a table with
   station_id, date and the ERA5 columns of the station_day schema.

Needs ~/.cdsapirc and an accepted ERA5 licence on the CDS website.
"""

from __future__ import annotations

import calendar
import datetime as dt
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from no2.config import months_between

log = logging.getLogger(__name__)

# CDS short names in the NetCDF file -> schema column names (identical here, kept explicit)
ERA5_COLUMNS = {
    "u10": "u10",
    "v10": "v10",
    "d2m": "d2m",
    "t2m": "t2m",
    "sp": "sp",
    "tp": "tp",
    "ssrd": "ssrd",
    "tcc": "tcc",
    "blh": "blh",
}


def month_path(raw_dir: Path, year: int, month: int) -> Path:
    return raw_dir / f"era5_{year}_{month:02d}.nc"


def build_request(cfg: dict, year: int, month: int, last_day: int) -> dict:
    era5 = cfg["era5"]
    return {
        "product_type": ["reanalysis"],
        "variable": era5["variables"],
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, last_day + 1)],
        "time": [era5["time"]],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": cfg["bbox"],
    }


def _unpack_to_single_netcdf(downloaded: Path, target: Path) -> None:
    """CDS may return a zip with two NetCDFs (instant vs accumulated variables). Merge them."""
    if not zipfile.is_zipfile(downloaded):
        shutil.move(downloaded, target)
        return
    import xarray as xr

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(downloaded) as zf:
            zf.extractall(tmp)
        parts = sorted(Path(tmp).glob("*.nc"))
        datasets = [xr.open_dataset(p).load() for p in parts]
        merged = xr.merge(datasets, compat="override", join="outer")
        merged.to_netcdf(target)
        for ds in datasets:
            ds.close()
    downloaded.unlink()


def download_months(cfg: dict, raw_dir: Path, client=None) -> list[Path]:
    """Download every month in the configured period. Returns the paths that exist afterwards."""
    start: dt.date = cfg["period"]["start_date"]
    end: dt.date = cfg["period"]["end_date"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    if client is None:
        import cdsapi

        client = cdsapi.Client()

    paths = []
    for year, month in months_between(start, end):
        path = month_path(raw_dir, year, month)
        month_days = calendar.monthrange(year, month)[1]
        is_last = (year, month) == (end.year, end.month)
        last_day = end.day if is_last else month_days

        if path.exists() and not is_last:
            log.info("skip %s (already downloaded)", path.name)
            paths.append(path)
            continue

        log.info("request %d-%02d (days 1-%d)", year, month, last_day)
        request = build_request(cfg, year, month, last_day)
        tmp = path.with_suffix(".part")
        client.retrieve(cfg["era5"]["dataset"], request).download(str(tmp))
        _unpack_to_single_netcdf(tmp, path)
        paths.append(path)
    return paths


def sample_at_stations(paths: list[Path], stations: pd.DataFrame) -> pd.DataFrame:
    """Nearest-grid-cell ERA5 values for each station and day.

    stations: one row per station with columns station_id, lat, lon.
    Returns columns station_id, date + ERA5_COLUMNS values.
    """
    import xarray as xr

    points = stations[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    lat = xr.DataArray(points["lat"].to_numpy(), dims="station")
    lon = xr.DataArray(points["lon"].to_numpy(), dims="station")

    parts = []
    for path in paths:  # one month at a time: small memory, no dask needed
        with xr.open_dataset(path) as ds:
            time_dim = "valid_time" if "valid_time" in ds.dims else "time"
            picked = ds[[v for v in ERA5_COLUMNS if v in ds]].sel(
                latitude=lat, longitude=lon, method="nearest"
            )
            df = picked.to_dataframe().reset_index()
        df["station_id"] = points["station_id"].to_numpy()[df["station"].to_numpy()]
        df["date"] = pd.to_datetime(df[time_dim]).dt.normalize()
        keep = ["station_id", "date"] + [c for c in ERA5_COLUMNS if c in df.columns]
        parts.append(df[keep].rename(columns=ERA5_COLUMNS))

    out = pd.concat(parts, ignore_index=True).drop_duplicates(["station_id", "date"])
    return out.sort_values(["station_id", "date"]).reset_index(drop=True)
