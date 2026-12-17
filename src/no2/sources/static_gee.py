"""Static context around each station from Earth Engine: built_frac, tree_frac, ndvi, elevation.

One row per station; build/ joins it onto every day of that station.

- built_frac, tree_frac: share of built-up (class 50) and tree cover (class 10) pixels of
  ESA WorldCover 2021 within `buffer_m` of the station
- ndvi: mean, within the buffer, of the median Sentinel-2 NDVI of `ndvi_year`
  (scenes with less than 20% cloud). One year is enough: it describes the place, not the day.
- elevation: mean Copernicus DEM height within the buffer (m)

Stations are sent in batches; a batch Earth Engine refuses is split in two and retried.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import pandas as pd

from no2.sources import gee

log = logging.getLogger(__name__)

COLUMNS = ["built_frac", "tree_frac", "ndvi", "elevation"]
OUTPUT_COLUMNS = ["station_id"] + COLUMNS

StaticFetcher = Callable[[pd.DataFrame], pd.DataFrame]


def make_fetcher(buffer_m: int = 1000, ndvi_year: int = 2023, scale_m: int = 30) -> StaticFetcher:
    import ee

    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(f"{ndvi_year}-01-01", f"{ndvi_year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(lambda img: img.normalizedDifference(["B8", "B4"]).rename("ndvi"))
        .median()
    )
    dem = (
        ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic().rename("elevation")
    )
    image = ee.Image.cat(
        [
            worldcover.eq(50).rename("built_frac"),
            worldcover.eq(10).rename("tree_frac"),
            s2,
            dem,
        ]
    )

    def fetch(stations: pd.DataFrame) -> pd.DataFrame:
        areas = ee.FeatureCollection(
            [
                ee.Feature(
                    ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(buffer_m),
                    {"station_id": r.station_id},
                )
                for r in stations.itertuples()
            ]
        )
        stats = image.reduceRegions(collection=areas, reducer=ee.Reducer.mean(), scale=scale_m)
        table = stats.map(lambda f: f.setGeometry(None))
        return ee.data.computeFeatures({"expression": table, "fileFormat": "PANDAS_DATAFRAME"})

    return fetch


LOCAL_BUFFERS = (100, 300)
LOCAL_COLUMNS = [f"{name}_{b}" for b in LOCAL_BUFFERS for name in ("built_frac", "tree_frac")]


def make_local_fetcher(buffer_m: int, scale_m: int = 10) -> StaticFetcher:
    """WorldCover built-up and tree shares within a small buffer, at the native 10 m."""
    import ee

    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    image = ee.Image.cat([worldcover.eq(50).rename(f"built_frac_{buffer_m}"),
                         worldcover.eq(10).rename(f"tree_frac_{buffer_m}")])

    def fetch(stations: pd.DataFrame) -> pd.DataFrame:
        areas = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(buffer_m),
                       {"station_id": r.station_id})
            for r in stations.itertuples()])
        stats = image.reduceRegions(collection=areas, reducer=ee.Reducer.mean(), scale=scale_m)
        table = stats.map(lambda f: f.setGeometry(None))
        return ee.data.computeFeatures({"expression": table, "fileFormat": "PANDAS_DATAFRAME"})

    return fetch


def local_to_schema(raw: pd.DataFrame, buffer_m: int) -> pd.DataFrame:
    cols = [f"built_frac_{buffer_m}", f"tree_frac_{buffer_m}"]
    df = raw.copy()
    for col in cols:
        if col not in df.columns:
            df[col] = float("nan")
    df = df[["station_id", *cols]]
    df["station_id"] = df["station_id"].astype(str)
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def download_local(stations: pd.DataFrame, fetchers: dict[int, StaticFetcher] | None = None
                   ) -> pd.DataFrame:
    """One row per station with LOCAL_COLUMNS (built/tree share within 100 m and 300 m)."""
    if fetchers is None:
        gee.init()
        fetchers = {b: make_local_fetcher(b) for b in LOCAL_BUFFERS}
    out = None
    for b, fetch in fetchers.items():
        part = fetch_in_batches(fetch, stations, convert=lambda raw, b=b: local_to_schema(raw, b))
        out = part if out is None else out.merge(part, on="station_id", how="outer")
    return out.sort_values("station_id").reset_index(drop=True)


def to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    df = df[OUTPUT_COLUMNS]
    df["station_id"] = df["station_id"].astype(str)
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def fetch_in_batches(
    fetch: StaticFetcher,
    stations: pd.DataFrame,
    batch_size: int = 200,
    convert: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Batches of stations; a refused batch is halved until it goes through (or is one station)."""
    stations = stations[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    pending = [stations.iloc[i : i + batch_size] for i in range(0, len(stations), batch_size)]
    parts = []
    while pending:
        batch = pending.pop(0)
        try:
            parts.append((convert or to_schema)(fetch(batch)))
            log.info("static: %d / %d stations", sum(len(p) for p in parts), len(stations))
        except Exception as exc:  # too many aggregations, memory, timeouts
            if len(batch) == 1:
                raise
            half = len(batch) // 2
            log.warning("batch of %d refused (%s); splitting in two", len(batch), exc)
            pending[:0] = [batch.iloc[:half], batch.iloc[half:]]
    out = pd.concat(parts, ignore_index=True).drop_duplicates("station_id")
    return out.sort_values("station_id").reset_index(drop=True)


def download(stations: pd.DataFrame, fetch: StaticFetcher | None = None) -> pd.DataFrame:
    if fetch is None:
        gee.init()
        fetch = make_fetcher()
    return fetch_in_batches(fetch, stations)
