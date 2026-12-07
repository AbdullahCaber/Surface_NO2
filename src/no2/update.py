"""Pure helpers for the incremental update (scripts/update.py does the downloading).

An update recomputes a recent window instead of the whole period:

    since = (last day already in the table) - refresh_days + 1

Days before `since` are kept as they are; days from `since` on are replaced by the newly
processed rows. The window looks back on purpose: unverified EEA values are revised for a
while, and Earth Engine adds late ERA5 / S5P days.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from no2.schema import KEY


def refresh_start(
    last: dt.date | None, period_start: dt.date, refresh_days: int
) -> dt.date:
    """First day to recompute; the period start if there is no table yet."""
    if last is None:
        return period_start
    return max(period_start, last - dt.timedelta(days=refresh_days - 1))


def last_date(df: pd.DataFrame | None) -> dt.date | None:
    if df is None or df.empty:
        return None
    return pd.Timestamp(df["date"].max()).date()


def replace_from(old: pd.DataFrame | None, new: pd.DataFrame, since: dt.date) -> pd.DataFrame:
    """Rows of `old` before `since` + rows of `new` from `since` on, sorted by key.

    Stations that disappear from the new window keep their older rows.
    """
    since_ts = pd.Timestamp(since)
    new = new[new["date"] >= since_ts]
    if old is None or old.empty:
        out = new
    else:
        out = pd.concat([old[old["date"] < since_ts], new], ignore_index=True)
    dup = int(out.duplicated(KEY).sum())
    if dup:
        raise ValueError(f"{dup} duplicate (station_id, date) rows after the update")
    return out.sort_values(KEY).reset_index(drop=True)


def stations_without_static(
    stations: pd.DataFrame, static: pd.DataFrame | None
) -> pd.DataFrame:
    """Stations that need static features (new since the last static download)."""
    if static is None or static.empty:
        return stations
    return stations[~stations["station_id"].isin(static["station_id"])]


def years_between(first: dt.date, last: dt.date) -> list[int]:
    return list(range(first.year, last.year + 1))
