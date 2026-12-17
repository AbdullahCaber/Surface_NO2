"""Shared Earth Engine helpers: initialisation and the resumable month-by-month download loop.

Both satellite (s5p_gee) and meteorology (era5_gee) tables are fetched the same way:
one request per week (a whole month hits "Too many concurrent aggregations"), split into
single days if Earth Engine refuses a week, one parquet file per month on disk, finished
months skipped, the last month always fetched again.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from no2.config import ROOT, months_between

log = logging.getLogger(__name__)

# Fetcher = (stations, first_day, last_day_inclusive) -> raw DataFrame from Earth Engine
Fetcher = Callable[[pd.DataFrame, dt.date, dt.date], pd.DataFrame]


def project_from_env(required: bool = True) -> str | None:
    project = os.environ.get("EE_PROJECT")
    env_file = ROOT / ".env"
    if not project and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("EE_PROJECT="):
                project = line.split("=", 1)[1].strip()
    if not project and required:
        raise RuntimeError("Set EE_PROJECT in .env (see .env.example)")
    return project


def init(project: str | None = None) -> None:
    """Personal login on a laptop; a service account in GitHub Actions.

    If EE_SERVICE_ACCOUNT_KEY holds a service-account JSON key (the Actions secret), it is
    used; the project then defaults to the key's project_id.
    """
    import ee

    key = os.environ.get("EE_SERVICE_ACCOUNT_KEY", "").strip()
    if key:
        info = json.loads(key)
        credentials = ee.ServiceAccountCredentials(info["client_email"], key_data=key)
        project = project or project_from_env(required=False) or info.get("project_id")
        ee.Initialize(credentials, project=project)
        log.info("Earth Engine: service account %s, project %s", info["client_email"], project)
        return
    ee.Initialize(project=project or project_from_env())


def day_chunks(first: dt.date, last: dt.date, days: int) -> list[tuple[dt.date, dt.date]]:
    """Split [first, last] into pieces of `days` days (the last one may be shorter)."""
    chunks, cur = [], first
    while cur <= last:
        end = min(cur + dt.timedelta(days=days - 1), last)
        chunks.append((cur, end))
        cur = end + dt.timedelta(days=1)
    return chunks


def week_chunks(first: dt.date, last: dt.date) -> list[tuple[dt.date, dt.date]]:
    return day_chunks(first, last, 7)


def fetch_period(
    fetch: Fetcher,
    to_schema: Callable[[pd.DataFrame], pd.DataFrame],
    stations: pd.DataFrame,
    first: dt.date,
    last: dt.date,
    chunk_days: int = 7,
) -> pd.DataFrame:
    """Request the period in chunks of `chunk_days`; a refused chunk goes day by day."""
    parts = []
    for a, b in day_chunks(first, last, chunk_days):
        try:
            parts.append(to_schema(fetch(stations, a, b)))
        except Exception as exc:  # ee.EEException: too many aggregations, timeouts, memory
            if a == b:
                raise
            log.warning("%s..%s failed (%s); retrying day by day", a, b, exc)
            parts += [to_schema(fetch(stations, d, d)) for d, _ in day_chunks(a, b, 1)]
    return pd.concat(parts, ignore_index=True)


def download_months(
    cfg: dict,
    stations: pd.DataFrame,
    raw_dir: Path,
    fetch: Fetcher,
    to_schema: Callable[[pd.DataFrame], pd.DataFrame],
    prefix: str,
    check_column: str,
    refresh_from: dt.date | None = None,
) -> list[Path]:
    """One parquet per month: raw_dir/<prefix>_YYYY_MM.parquet.

    Resumable: a month on disk is skipped if it already has every requested station;
    if stations were added (e.g. a newer EEA metadata file), that month is fetched again.
    The last month is always fetched again so updates pick up new days.
    refresh_from: also fetch again every month that ends on or after this day (an update
    uses it so a month that was the last one in the previous run gets its remaining days).
    """
    start: dt.date = cfg["period"]["start_date"]
    end: dt.date = cfg["period"]["end_date"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    stations = stations[["station_id", "lat", "lon"]].drop_duplicates("station_id")

    paths = []
    for year, month in months_between(start, end):
        path = raw_dir / f"{prefix}_{year}_{month:02d}.parquet"
        first = max(dt.date(year, month, 1), start)
        is_last = (year, month) == (end.year, end.month)
        next_month = dt.date(year + month // 12, month % 12 + 1, 1)
        last = end if is_last else next_month - dt.timedelta(days=1)

        refresh = refresh_from is not None and last >= refresh_from
        if path.exists() and not is_last and not refresh:
            have = set(pd.read_parquet(path, columns=["station_id"])["station_id"].astype(str))
            missing = set(stations["station_id"].astype(str)) - have
            if not missing:
                log.info("skip %s (already downloaded)", path.name)
                paths.append(path)
                continue
            log.info("%s lacks %d stations: fetching the month again", path.name, len(missing))

        log.info("%s %s..%s for %d stations", prefix, first, last, len(stations))
        df = fetch_period(fetch, to_schema, stations, first, last)
        tmp = path.with_suffix(".part")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        missing = 100 * df[check_column].isna().mean() if len(df) else 100.0
        log.info("  %d rows, %.0f%% without %s", len(df), missing, check_column)
        paths.append(path)
    return paths


def load_months(raw_dir: Path, prefix: str) -> pd.DataFrame:
    files = sorted(raw_dir.glob(f"{prefix}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {prefix} files in {raw_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["station_id", "date"])
    return df.sort_values(["station_id", "date"]).reset_index(drop=True)
