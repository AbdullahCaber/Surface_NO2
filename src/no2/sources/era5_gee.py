"""ERA5 meteorology at 12:00 UTC at the stations, via Earth Engine (no CDS queue).

Same variables and units as the CDS download (era5.py), from the Earth Engine copy of
ERA5 hourly single levels (ECMWF/ERA5/HOURLY). For each day, the 12:00 UTC image is
sampled at every station (the station's ~28 km ERA5 cell). One parquet per month in
data/raw/era5_gee/, resumable, last month refreshed: the same loop as s5p_gee.

Earth Engine's copy lags real time by a week or two; days that are not there yet simply
produce no rows and are picked up by the next update.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from no2.sources import gee
from no2.sources.gee import Fetcher

log = logging.getLogger(__name__)

COLLECTION = "ECMWF/ERA5/HOURLY"
SCALE_M = 27830

# Earth Engine band name -> station_day column (units identical to the CDS files)
BANDS = {
    "boundary_layer_height": "blh",
    "u_component_of_wind_10m": "u10",
    "v_component_of_wind_10m": "v10",
    "temperature_2m": "t2m",
    "dewpoint_temperature_2m": "d2m",
    "surface_pressure": "sp",
    "total_precipitation": "tp",
    "surface_solar_radiation_downwards": "ssrd",
    "total_cloud_cover": "tcc",
}
COLUMNS = list(BANDS.values())
OUTPUT_COLUMNS = ["station_id", "date"] + COLUMNS


def make_fetcher(hour_utc: int = 12) -> Fetcher:
    import ee

    def fetch(stations: pd.DataFrame, first: dt.date, last: dt.date) -> pd.DataFrame:
        points = ee.FeatureCollection(
            [
                ee.Feature(
                    ee.Geometry.Point([float(r.lon), float(r.lat)]), {"station_id": r.station_id}
                )
                for r in stations.itertuples()
            ]
        )
        start = dt.datetime.combine(first, dt.time(hour_utc))
        end = dt.datetime.combine(last, dt.time(hour_utc)) + dt.timedelta(hours=1)
        coll = (
            ee.ImageCollection(COLLECTION)
            .filterDate(start.isoformat(), end.isoformat())
            .filter(ee.Filter.calendarRange(hour_utc, hour_utc, "hour"))
            .select(list(BANDS), COLUMNS)
        )

        def per_image(image):
            date = ee.Date(image.get("system:time_start")).format("YYYY-MM-dd")
            stats = image.reduceRegions(
                collection=points, reducer=ee.Reducer.first(), scale=SCALE_M
            )
            return stats.map(lambda f: f.set("date", date).setGeometry(None))

        table = coll.map(per_image).flatten()
        return ee.data.computeFeatures({"expression": table, "fileFormat": "PANDAS_DATAFRAME"})

    return fetch


def to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    df = df[OUTPUT_COLUMNS]
    df["station_id"] = df["station_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df.sort_values(["station_id", "date"]).reset_index(drop=True)


# ERA5 accumulated fields (precipitation, radiation) contain tiny negative values that are
# an artefact of how the data are packed; physically they are zero. Values below
# the tolerance are left alone so the schema check still catches real problems.
ACCUMULATED = {"tp": 1e-4, "ssrd": 1.0}  # column -> tolerance in the column's unit (m, J/m2)


def clip_accumulated(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, tol in ACCUMULATED.items():
        if col not in df.columns:
            continue
        tiny = (df[col] < 0) & (df[col] >= -tol)
        if tiny.any():
            log.info("%s: %d tiny negative values set to 0", col, int(tiny.sum()))
        df.loc[tiny, col] = 0.0
    return df


def download_months(
    cfg: dict,
    stations: pd.DataFrame,
    raw_dir: Path,
    fetch: Fetcher | None = None,
    refresh_from: dt.date | None = None,
) -> list[Path]:
    if fetch is None:
        gee.init()
        fetch = make_fetcher()
    return gee.download_months(cfg, stations, raw_dir, fetch, to_schema, "era5", "blh",
                              refresh_from=refresh_from)


def load(raw_dir: Path) -> pd.DataFrame:
    return clip_accumulated(gee.load_months(raw_dir, "era5"))
