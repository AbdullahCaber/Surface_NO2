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
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from no2.config import ROOT, months_between

log = logging.getLogger(__name__)

SCALE_M = 1113.2
OUTPUT_COLUMNS = ["station_id", "date", "s5p_no2", "s5p_version"]

# Fetcher = (stations, first_day, last_day_inclusive) -> raw DataFrame from Earth Engine
Fetcher = Callable[[pd.DataFrame, dt.date, dt.date], pd.DataFrame]


# --------------------------------------------------------------------------- Earth Engine


def _project_from_env() -> str:
    project = os.environ.get("EE_PROJECT")
    env_file = ROOT / ".env"
    if not project and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("EE_PROJECT="):
                project = line.split("=", 1)[1].strip()
    if not project:
        raise RuntimeError("Set EE_PROJECT in .env (see .env.example)")
    return project


def init(project: str | None = None) -> None:
    import ee

    ee.Initialize(project=project or _project_from_env())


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
    df["s5p_version"] = df["s5p_version"].astype("string")
    return df.sort_values(["station_id", "date"]).reset_index(drop=True)


def week_chunks(first: dt.date, last: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Split [first, last] into 7-day pieces (the last one may be shorter)."""
    chunks, cur = [], first
    while cur <= last:
        end = min(cur + dt.timedelta(days=6), last)
        chunks.append((cur, end))
        cur = end + dt.timedelta(days=1)
    return chunks


def month_path(raw_dir: Path, year: int, month: int) -> Path:
    return raw_dir / f"s5p_{year}_{month:02d}.parquet"


def fetch_month(
    fetch: Fetcher, stations: pd.DataFrame, first: dt.date, last: dt.date
) -> pd.DataFrame:
    """Whole month in one request; if Earth Engine refuses (too big, timeout), week by week."""
    try:
        return to_schema(fetch(stations, first, last))
    except Exception as exc:  # ee.EEException, timeouts, memory limits
        log.warning("%s..%s in one request failed (%s); retrying week by week", first, last, exc)
    parts = [to_schema(fetch(stations, a, b)) for a, b in week_chunks(first, last)]
    return pd.concat(parts, ignore_index=True)


def download_months(
    cfg: dict, stations: pd.DataFrame, raw_dir: Path, fetch: Fetcher | None = None
) -> list[Path]:
    """Fetch every month of the configured period that is not on disk yet (last month: always)."""
    start: dt.date = cfg["period"]["start_date"]
    end: dt.date = cfg["period"]["end_date"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    stations = stations[["station_id", "lat", "lon"]].drop_duplicates("station_id")

    if fetch is None:
        init()
        fetch = make_fetcher(cfg["s5p"]["collection"], cfg["s5p"]["band"])

    paths = []
    for year, month in months_between(start, end):
        path = month_path(raw_dir, year, month)
        first = max(dt.date(year, month, 1), start)
        is_last = (year, month) == (end.year, end.month)
        next_month = dt.date(year + month // 12, month % 12 + 1, 1)
        last = end if is_last else next_month - dt.timedelta(days=1)

        if path.exists() and not is_last:
            log.info("skip %s (already downloaded)", path.name)
            paths.append(path)
            continue

        log.info("S5P %s..%s for %d stations", first, last, len(stations))
        df = fetch_month(fetch, stations, first, last)
        tmp = path.with_suffix(".part")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        missing = 100 * df["s5p_no2"].isna().mean()
        log.info("  %d rows, %.0f%% without a satellite value", len(df), missing)
        paths.append(path)
    return paths


def load(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("s5p_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no S5P files in {raw_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["station_id", "date"])
    return df.sort_values(["station_id", "date"]).reset_index(drop=True)
