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


def download(cfg: dict, raw_dir: Path) -> None:
    """Download hourly NO2 (verified + unverified) for cfg['countries'] and the metadata CSV."""
    from airbase.parquet_api import AggregationType, Dataset
    from airbase.parquet_api import download as airbase_download

    countries = set(cfg["countries"])
    pollutant = {cfg["eea"]["pollutant"]}
    for name, dataset in [("verified", Dataset.Verified), ("unverified", Dataset.Unverified)]:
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
                quiet=False,
            )
        )

    meta_path = raw_dir / "metadata.csv"
    if not meta_path.exists():
        from airbase import AirbaseClient

        AirbaseClient.download_metadata(meta_path)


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
    daily["verified"] = daily["n_unverified"] == 0
    daily["n_hours"] = daily["n_hours"].astype(float)
    return daily[["sampling_point", "date", "no2_overpass", "no2_daily", "n_hours", "verified"]]


def read_hourly_file(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Read one parquet file, only the needed columns and the configured period."""
    df = pd.read_parquet(path)
    _require(df, RAW_COLUMNS, f"EEA hourly file {path.name}")
    df = df[RAW_COLUMNS]
    t = pd.to_datetime(df["Start"])
    return df[(t >= start) & (t < end + pd.Timedelta(days=1))]


def load_metadata(path: Path, pollutant: str = "NO2") -> pd.DataFrame:
    """Metadata CSV -> one row per sampling point with station-level schema columns."""
    meta = pd.read_csv(path, low_memory=False)
    _require(meta, META_COLUMNS.values(), "EEA metadata CSV")
    meta = meta.rename(columns={v: k for k, v in META_COLUMNS.items()})[list(META_COLUMNS)]
    meta = meta[meta["pollutant"] == pollutant].drop(columns="pollutant")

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
    out = (
        joined.groupby(["station_id", "date"], sort=True)
        .agg(
            no2_overpass=("no2_overpass", "mean"),
            no2_daily=("no2_daily", "mean"),
            n_hours=("n_hours", "max"),
            verified=("verified", "all"),
        )
        .reset_index()
    )
    stations = joined[station_cols].drop_duplicates("station_id")
    return out.merge(stations, on="station_id", how="left")[
        station_cols + ["date", "no2_overpass", "no2_daily", "n_hours", "verified"]
    ]


def process(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    """All downloaded files -> EEA part of station_day. Verified data wins where both exist."""
    start = pd.Timestamp(cfg["period"]["start_date"])
    end = pd.Timestamp(cfg["period"]["end_date"])
    countries = set(cfg["countries"])
    meta = load_metadata(raw_dir / "metadata.csv", cfg["eea"]["pollutant"])

    parts = []
    for priority, name in enumerate(["verified", "unverified"]):
        files = sorted((raw_dir / name).rglob("*.parquet"))
        log.info("EEA %s: %d files", name, len(files))
        for path in files:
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
    out = points_to_stations(daily, meta)
    out = out[out["country"].isin(countries)].reset_index(drop=True)
    return validate(out, partial=True)
