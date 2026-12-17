"""Read the processed station_day table and apply the scenario filters (model side only).

The partitioned layout data/processed/station_day/year=YYYY/country=XX/<any name>.parquet
is read with no2.build.read_station_day, so writer and reader stay in one place.
Filters, in this order (rows dropped by each are logged and counted per country):

1. date_range     date_start <= date <= date_end (UTC days)
2. only_verified  keep verified=True (E1a) rows, if switched on
3. max_target     drop rows where no2_overpass or no2_daily is above max_target (ug/m3):
                  implausible values such as 9724 (NaN is never dropped here)
4. target_notna   the target (no2_overpass or no2_daily) has a value
5. s5p_notna      the satellite has a value (cloudy days drop out)
6. s5p_version    only rows whose processor version starts with one of s5p_versions
                  (e.g. ["2.8"] keeps 2.8.0 and 2.8.1), if given

The verified share per year is measured after step 1 and before step 2.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from no2.build import read_station_day
from no2.schema import validate

log = logging.getLogger(__name__)

SATELLITE = "s5p_no2"
TARGET_COLUMNS = ("no2_overpass", "no2_daily")


@dataclass(frozen=True)
class Filters:
    date_start: str = "2022-01-01"
    date_end: str = "2025-12-31"
    only_verified: bool = True
    max_target: float = 500.0
    s5p_versions: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Loaded:
    """The filtered table plus what the filters did, for metrics.json."""

    df: pd.DataFrame
    n_rows_read: int
    dropped: dict[str, dict[str, int]] = field(default_factory=dict)
    verified_share_by_year: dict[int, float] = field(default_factory=dict)
    dropped_over_max_target: dict[str, dict[int, int]] = field(default_factory=dict)


def read_table(path: Path | str) -> pd.DataFrame:
    """Every parquet file below path (hive partitions year=/country=), checked with the schema."""
    path = Path(path)
    if not path.is_dir() or not any(path.rglob("*.parquet")):
        raise FileNotFoundError(
            f"no station_day parquet files under {path}. Build it (scripts/build.py) or "
            "download the processed table, then check data_path in the scenario YAML."
        )
    df = read_station_day(path)
    return validate(df, partial=True)


def _count_by_country(df: pd.DataFrame, mask: pd.Series) -> dict[str, int]:
    counts = df.loc[mask, "country"].value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def _count_by_country_year(df: pd.DataFrame, mask: pd.Series) -> dict[str, dict[int, int]]:
    sub = df.loc[mask]
    counts = sub.groupby([sub["country"], sub["date"].dt.year]).size()
    out: dict[str, dict[int, int]] = {}
    for (country, year), n in counts.items():
        out.setdefault(str(country), {})[int(year)] = int(n)
    return out


def _step_masks(df: pd.DataFrame, target: str, filters: Filters) -> dict[str, pd.Series]:
    start, end = pd.Timestamp(filters.date_start), pd.Timestamp(filters.date_end)
    if start > end:
        raise ValueError(f"date_start {filters.date_start} is after date_end {filters.date_end}")
    if target not in df.columns:
        raise KeyError(f"target column {target!r} is not in the table")
    keep_all = pd.Series(True, index=df.index)

    masks = {"date_range": df["date"].between(start, end)}
    masks["only_verified"] = df["verified"].astype(bool) if filters.only_verified else keep_all
    too_high = pd.Series(False, index=df.index)
    for col in TARGET_COLUMNS:
        if col in df.columns:
            too_high |= df[col] > filters.max_target  # NaN > x is False: NaN is not dropped here
    masks["max_target"] = ~too_high
    masks["target_notna"] = df[target].notna()
    if SATELLITE in df.columns:
        masks["s5p_notna"] = df[SATELLITE].notna()
    else:
        log.warning("column %s is missing: rows are not filtered on the satellite", SATELLITE)
        masks["s5p_notna"] = keep_all
    if filters.s5p_versions:  # the step exists only when the filter is used
        if "s5p_version" not in df.columns:
            raise KeyError("filters.s5p_versions is set but the table has no s5p_version column")
        version = df["s5p_version"].astype(object).where(df["s5p_version"].notna(), "")
        version = version.astype(str)
        match = pd.Series(False, index=df.index)
        for prefix in filters.s5p_versions:
            p = str(prefix).rstrip(".")
            match |= (version == p) | version.str.startswith(p + ".")
        masks["s5p_version"] = match.astype(bool)
    return masks


def apply_filters(df: pd.DataFrame, target: str, filters: Filters) -> Loaded:
    """Return the rows that pass every filter; the input frame is not changed."""
    masks = _step_masks(df, target, filters)
    kept = pd.Series(True, index=df.index)
    dropped: dict[str, dict[str, int]] = {}
    share: dict[int, float] = {}
    over: dict[str, dict[int, int]] = {}

    for name, mask in masks.items():
        drop = kept & ~mask
        dropped[name] = _count_by_country(df, drop)
        log.info("filter %-13s drops %6d rows %s", name, int(drop.sum()), dropped[name])
        if name == "max_target":
            over = _count_by_country_year(df, drop)
            if over:
                log.warning("max_target %g drops by country and year: %s", filters.max_target, over)
        kept = kept & mask
        if name == "date_range":
            in_range = df.loc[kept]
            by_year = in_range.groupby(in_range["date"].dt.year)["verified"].mean()
            share = {int(y): float(v) for y, v in by_year.items()}
            log.info("verified share by year: %s", {y: round(v, 3) for y, v in share.items()})

    out = df.loc[kept].reset_index(drop=True)
    log.info("rows: %d read, %d kept", len(df), len(out))
    return Loaded(df=out, n_rows_read=len(df), dropped=dropped, verified_share_by_year=share,
                  dropped_over_max_target=over)


def load_station_day(path: Path | str, target: str, filters: Filters) -> Loaded:
    return apply_filters(read_table(path), target, filters)
