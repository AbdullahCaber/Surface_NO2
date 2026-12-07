"""Sentinel-5P tropospheric NO2 at the stations, one value per station and UTC day (Earth Engine).

Two steps:
1. download_months(): one Earth Engine request per month (split into weeks if a month
   is too big), saved as data/raw/s5p/s5p_YYYY_MM.parquet. Finished months are skipped,
   the last month is always fetched again, so the same call serves the weekly update.
2. load(): all monthly files -> station_id, date, s5p_no2, s5p_version.

Only fetch_period() talks to Earth Engine; everything else is plain pandas and is tested
offline with a fake fetcher.

How a day is built: all OFFL L3 images of that UTC day are averaged (overlapping orbits),
then the mean over the station's pixel is taken (scale = the 1113.2 m L3 grid).
Cloudy / masked pixels give NaN, never 0. Days without any image produce no rows.

Needs: `earthengine authenticate` once, and EE_PROJECT in .env (or the environment).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from no2.sources import gee
from no2.sources.gee import Fetcher

log = logging.getLogger(__name__)

SCALE_M = 1113.2
OUTPUT_COLUMNS = ["station_id", "date", "s5p_no2", "s5p_version"]

# --------------------------------------------------------------------------- Earth Engine


def init(project: str | None = None) -> None:
    gee.init(project)


def make_fetcher(collection: str, band: str) -> Fetcher:
    """Build the function that runs the Earth Engine computation for one period."""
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
        coll = ee.ImageCollection(collection).select(band)
        n_days = (last - first).days + 1
        days = ee.List.sequence(0, n_days - 1).map(
            lambda i: ee.Date(first.isoformat()).advance(i, "day")
        )

        def per_day(day):
            day = ee.Date(day)
            day_coll = coll.filterDate(day, day.advance(1, "day"))
            image = day_coll.mean()
            stats = image.reduceRegions(collection=points, reducer=ee.Reducer.mean(), scale=SCALE_M)
            version = day_coll.aggregate_first("PROCESSOR_VERSION")
            return ee.Algorithms.If(
                day_coll.size().gt(0),
                stats.map(
                    lambda f: ee.Feature(None, {
                        "station_id": f.get("station_id"),
                        "date": day.format("YYYY-MM-dd"),
                        "s5p_no2": f.get("mean"),
                        "s5p_version": version,
                    })
                ),
                ee.FeatureCollection([]),
            )

        table = ee.FeatureCollection(days.map(per_day)).flatten()
        return ee.data.computeFeatures({"expression": table, "fileFormat": "PANDAS_DATAFRAME"})

    return fetch


# --------------------------------------------------------------------------- pure pandas


def normalize_version(value) -> str | None:
    """Earth Engine writes the processor version in two styles: '2.8.0' and '02.09.01'.

    Both become '2.8.0' / '2.9.1' so one version is one category.
    """
    if value is None or pd.isna(value):
        return None
    parts = str(value).strip().split(".")
    try:
        return ".".join(str(int(p)) for p in parts)
    except ValueError:
        return str(value).strip()


def to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Earth Engine output -> station_id, date, s5p_no2 (NaN where masked), s5p_version."""
    df = raw.copy()
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA  # a property that was null for every row is dropped by EE
    df = df[OUTPUT_COLUMNS]
    df["station_id"] = df["station_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    df["s5p_no2"] = pd.to_numeric(df["s5p_no2"], errors="coerce").astype(float)
    df["s5p_version"] = df["s5p_version"].map(normalize_version).astype("string")
    return df.sort_values(["station_id", "date"]).reset_index(drop=True)


week_chunks = gee.week_chunks


def fetch_month(
    fetch: Fetcher, stations: pd.DataFrame, first: dt.date, last: dt.date
) -> pd.DataFrame:
    """Whole month in one request; if Earth Engine refuses (too big, timeout), week by week."""
    return gee.fetch_period(fetch, to_schema, stations, first, last)


def download_months(
    cfg: dict,
    stations: pd.DataFrame,
    raw_dir: Path,
    fetch: Fetcher | None = None,
    refresh_from: dt.date | None = None,
) -> list[Path]:
    """Fetch every month of the configured period that is not on disk yet (last month: always)."""
    if fetch is None:
        init()
        fetch = make_fetcher(cfg["s5p"]["collection"], cfg["s5p"]["band"])
    return gee.download_months(cfg, stations, raw_dir, fetch, to_schema, "s5p", "s5p_no2",
                              refresh_from=refresh_from)


def is_release(version) -> bool:
    """'2.8.0' is an operational release; '03.00.DV' (development build) is not."""
    if version is None or pd.isna(version):
        return True  # unknown version: keep the value
    return all(part.isdigit() for part in str(version).split("."))


def load(raw_dir: Path) -> pd.DataFrame:
    df = gee.load_months(raw_dir, "s5p")
    # files downloaded before the version fix still hold the raw style
    df["s5p_version"] = df["s5p_version"].map(normalize_version).astype("string")
    dev = ~df["s5p_version"].map(is_release).astype(bool)
    if dev.any():
        log.warning(
            "%d rows from non-release processor versions %s: s5p_no2 set to NaN",
            int(dev.sum()), sorted(df.loc[dev, "s5p_version"].unique()),
        )
        df.loc[dev, "s5p_no2"] = float("nan")
    return df
