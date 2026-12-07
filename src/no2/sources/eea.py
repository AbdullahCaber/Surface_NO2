"""EEA ground stations: hourly NO2 -> no2_overpass, no2_daily, n_hours, verified + station metadata.

Two steps:
1. download(): hourly NO2 parquet files from the EEA download service via `airbase`,
   both verified (E1a) and unverified up-to-date (E2a) data, plus the station metadata CSV.
   Files go to data/raw/eea/{verified,unverified}/<country>/ and data/raw/eea/metadata.csv.
2. process(): one file (= one sampling point) at a time, hourly -> daily, so memory stays
   small; then sampling points -> stations, joined with metadata. Output follows the
   station_day schema (EEA columns only) and passes no2.schema.validate(partial=True).

Column names of the raw files are listed in RAW_COLUMNS and META_COLUMNS. If the EEA
changes them, the first run fails with a message that lists the columns actually found.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from no2.schema import validate

log = logging.getLogger(__name__)

# Hourly parquet files of the EEA download service
RAW_COLUMNS = ["Samplingpoint", "Start", "Value", "Unit", "Validity", "Verification"]

# Station metadata CSV (discomap "Airquality_Dissem.b2g.measurements")
META_COLUMNS = {
    "sampling_point": "Sampling Point Id",
    "station_id": "Air Quality Station EoI Code",
    "country": "Country",
    "pollutant": "Air Pollutant",
    "lat": "Latitude",
    "lon": "Longitude",
    "station_type": "Air Quality Station Type",
    "station_area": "Air Quality Station Area",
}

AREA_MAP = {
    "urban": "urban",
    "suburban": "suburban",
    "rural": "rural",
    "rural-nearcity": "rural",
    "rural-regional": "rural",
    "rural-remote": "rural",
}
TYPE_MAP = {"traffic": "traffic", "industrial": "industrial", "background": "background"}

# The metadata CSV uses country names; the schema uses ISO-2 codes.
COUNTRY_CODES = {
    "Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY",
    "Czechia": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR",
    "Germany": "DE", "Greece": "GR", "Hungary": "HU", "Ireland": "IE", "Italy": "IT",
    "Latvia": "LV", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT",
    "Netherlands": "NL", "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Slovakia": "SK",
    "Slovenia": "SI", "Spain": "ES", "Sweden": "SE", "Norway": "NO", "Switzerland": "CH",
    "Turkey": "TR", "Türkiye": "TR",
}


# --------------------------------------------------------------------------- download


def download(
    cfg: dict,
    raw_dir: Path,
    datasets: Iterable[str] = ("verified", "unverified"),
    overwrite: bool = False,
) -> None:
    """Download hourly NO2 for cfg['countries'] and the metadata CSV.

    airbase skips files that are already on disk. The unverified (E2a) files grow every day,
    so an update has to pass overwrite=True to get the new days.
    """
    from airbase.parquet_api import AggregationType, Dataset
    from airbase.parquet_api import download as airbase_download

    countries = set(cfg["countries"])
    pollutant = {cfg["eea"]["pollutant"]}
    known = {"verified": Dataset.Verified, "unverified": Dataset.Unverified}
    for name in datasets:
        dataset = known[name]
        target = raw_dir / name
        target.mkdir(parents=True, exist_ok=True)
        log.info("EEA %s -> %s", name, target)
        asyncio.run(
            airbase_download(
                dataset,
                target,
                countries=countries,
                pollutants=pollutant,
                frequency=AggregationType.Hourly,
                metadata=False,
                country_subdir=True,
                overwrite=overwrite,
                quiet=False,
            )
        )

    download_metadata(raw_dir)


def download_metadata(raw_dir: Path, attempts: int = 5, wait_s: float = 60) -> Path:
    """Station metadata CSV. The EEA server sometimes answers 503: retry with a pause."""
    import time

    from airbase import AirbaseClient

    meta_path = raw_dir / "metadata.csv"
    if meta_path.exists() and meta_path.stat().st_size > 0:
        log.info("metadata already at %s", meta_path)
        return meta_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            AirbaseClient.download_metadata(meta_path)
            return meta_path
        except Exception as exc:  # aiohttp ClientResponseError 503, timeouts
            if meta_path.exists():
                meta_path.unlink()  # never keep a half-written file
            if attempt == attempts:
                raise
            log.warning("metadata attempt %d/%d failed (%s); retrying in %.0f s",
                        attempt, attempts, exc, wait_s)
            time.sleep(wait_s)
    return meta_path


# --------------------------------------------------------------------------- processing


def _require(df: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"{what}: expected columns {missing} not found. Columns present: {list(df.columns)}. "
            "Update RAW_COLUMNS / META_COLUMNS in no2/sources/eea.py."
        )


def sampling_point_key(value: str) -> str:
    """'DE/SPO.DE_DEBE010_NO2_dataGroup1' -> 'SPO.DE_DEBE010_NO2_dataGroup1' (metadata form)."""
    return value.split("/", 1)[1] if "/" in value else value


def hourly_to_daily(hourly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One sampling point's hourly rows -> one row per UTC day.

    Returns columns sampling_point, date, no2_overpass, no2_daily, n_hours, verified.
    """
    _require(hourly, RAW_COLUMNS, "EEA hourly file")
    eea, target = cfg["eea"], cfg["target"]

    units = set(hourly["Unit"].dropna().unique())
    if units - {"ug.m-3", "µg/m3", "ug/m3"}:
        log.warning("unexpected NO2 unit(s) %s; values are used as they are", units)

    start_utc = pd.to_datetime(hourly["Start"]) - pd.Timedelta(hours=eea["time_offset_hours"])
    value = pd.to_numeric(hourly["Value"], errors="coerce")
    valid = hourly["Validity"].isin(eea["valid_codes"]) & value.notna() & (value >= 0)

    df = pd.DataFrame(
        {
            "sampling_point": hourly["Samplingpoint"].map(sampling_point_key),
            "date": start_utc.dt.normalize(),
            "hour": start_utc.dt.hour,
            "value": value.where(valid),
            "is_verified": hourly["Verification"] == eea["verified_code"],
            "valid": valid,
        }
    )
    df["overpass_value"] = df["value"].where(df["hour"].isin(target["overpass_hours_utc"]))
    # unverified hours only matter if they are valid hours
    df["unverified_valid"] = df["valid"] & ~df["is_verified"]

    g = df.groupby(["sampling_point", "date"], sort=True)
    daily = g.agg(
        no2_daily=("value", "mean"),
        n_hours=("value", "count"),
        no2_overpass=("overpass_value", "mean"),
        n_overpass=("overpass_value", "count"),
        n_unverified=("unverified_valid", "sum"),
    ).reset_index()

    daily.loc[daily["n_hours"] < target["min_hours_daily"], "no2_daily"] = np.nan
    daily.loc[daily["n_overpass"] < target["min_hours_overpass"], "no2_overpass"] = np.nan
    # a day is verified only if it has valid hours and none of them is unverified
    daily["verified"] = (daily["n_hours"] > 0) & (daily["n_unverified"] == 0)
    daily["n_hours"] = daily["n_hours"].astype(float)
    return daily[["sampling_point", "date", "no2_overpass", "no2_daily", "n_hours", "verified"]]


def read_hourly_file(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Read one parquet file, only the needed columns and the configured period.

    The period is also passed to the parquet reader, so files whose data lie outside it
    (e.g. old years during an update) are mostly skipped without being read.
    """
    stop = end + pd.Timedelta(days=1)
    try:
        df = pd.read_parquet(path, columns=RAW_COLUMNS,
                             filters=[("Start", ">=", start), ("Start", "<", stop)])
    except Exception:  # missing column or a Start type the filter can't compare
        df = pd.read_parquet(path)
        _require(df, RAW_COLUMNS, f"EEA hourly file {path.name}")
        df = df[RAW_COLUMNS]
    t = pd.to_datetime(df["Start"])
    return df[(t >= start) & (t < stop)]


def load_metadata(path: Path, pollutant: str = "NO2") -> pd.DataFrame:
    """Metadata CSV -> one row per sampling point with station-level schema columns."""
    meta = pd.read_csv(path, low_memory=False)
    _require(meta, META_COLUMNS.values(), "EEA metadata CSV")
    meta = meta.rename(columns={v: k for k, v in META_COLUMNS.items()})[list(META_COLUMNS)]
    meta = meta[meta["pollutant"] == pollutant].drop(columns="pollutant")
    # some exports write 'DE/SPO...' and some 'SPO...': use the same key as the hourly files
    meta["sampling_point"] = meta["sampling_point"].astype(str).map(sampling_point_key)

    meta["country"] = meta["country"].map(lambda c: COUNTRY_CODES.get(c, c))
    meta["station_type"] = meta["station_type"].str.lower().map(TYPE_MAP)
    meta["station_area"] = meta["station_area"].str.lower().map(AREA_MAP)
    meta["lat"] = pd.to_numeric(meta["lat"], errors="coerce")
    meta["lon"] = pd.to_numeric(meta["lon"], errors="coerce")
    return meta.drop_duplicates("sampling_point").reset_index(drop=True)


def points_to_stations(daily: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Join sampling points to stations; average stations that have several NO2 sampling points."""
    joined = daily.merge(meta, on="sampling_point", how="inner")
    unmatched = daily["sampling_point"].nunique() - joined["sampling_point"].nunique()
    if unmatched:
        log.warning("%d sampling points have no metadata and are dropped", unmatched)

    station_cols = ["station_id", "country", "lat", "lon", "station_type", "station_area"]
    # sampling points without data that day must not decide the station's verified flag
    has_data = joined["n_hours"] > 0
    joined = joined.assign(ok=joined["verified"] | ~has_data, has_data=has_data)
    out = (
        joined.groupby(["station_id", "date"], sort=True)
        .agg(
            no2_overpass=("no2_overpass", "mean"),
            no2_daily=("no2_daily", "mean"),
            n_hours=("n_hours", "max"),
            ok=("ok", "all"),
            has_data=("has_data", "any"),
        )
        .reset_index()
    )
    out["verified"] = out["ok"] & out["has_data"]
    out = out.drop(columns=["ok", "has_data"])
    stations = joined[station_cols].drop_duplicates("station_id")
    return out.merge(stations, on="station_id", how="left")[
        station_cols + ["date", "no2_overpass", "no2_daily", "n_hours", "verified"]
    ]


def process(
    cfg: dict,
    raw_dir: Path,
    start: dt.date | None = None,
    end: dt.date | None = None,
    log_every: int = 250,
) -> pd.DataFrame:
    """All downloaded files -> EEA part of station_day. Verified data wins where both exist.

    start/end default to the configured period; an update passes a shorter window.
    """
    start = pd.Timestamp(start or cfg["period"]["start_date"])
    end = pd.Timestamp(end or cfg["period"]["end_date"])
    countries = set(cfg["countries"])
    meta = load_metadata(raw_dir / "metadata.csv", cfg["eea"]["pollutant"])

    parts = []
    for priority, name in enumerate(["verified", "unverified"]):
        files = sorted((raw_dir / name).rglob("*.parquet"))
        log.info("EEA %s: %d files", name, len(files))
        for i, path in enumerate(files, 1):
            if i % log_every == 0 or i == len(files):
                log.info("  %s %d/%d files", name, i, len(files))
            hourly = read_hourly_file(path, start, end)
            if hourly.empty:
                continue
            daily = hourly_to_daily(hourly, cfg)
            daily["priority"] = priority
            parts.append(daily)

    if not parts:
        raise FileNotFoundError(f"no EEA parquet files with data in the period under {raw_dir}")

    daily = pd.concat(parts, ignore_index=True)
    daily = (
        daily.sort_values("priority")
        .drop_duplicates(["sampling_point", "date"], keep="first")
        .drop(columns="priority")
    )
    # UTC+1 -> UTC shifts the first hour of the period onto the previous day: drop such days
    daily = daily[(daily["date"] >= start) & (daily["date"] <= end)]
    out = points_to_stations(daily, meta)
    out = out[out["country"].isin(countries)].reset_index(drop=True)
    return validate(out, partial=True)
