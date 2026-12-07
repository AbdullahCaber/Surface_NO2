"""Join all sources into the station_day table, write it partitioned, read it back.

Rows come from the EEA table: every station-day with a ground measurement row is kept,
because the ground value is the target. Satellite, meteorology and static columns are
joined onto it; where a source has no value (cloud, missing month) the column is NaN.

    df = build_station_day(eea, s5p, era5, static)
    write_station_day(df, "data/processed/station_day")
    df = read_station_day("data/processed/station_day")
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from no2.schema import COLUMNS, KEY, validate

log = logging.getLogger(__name__)

STATIC_COLUMNS = ["built_frac", "tree_frac", "ndvi", "elevation"]


def build_station_day(
    eea: pd.DataFrame,
    s5p: pd.DataFrame,
    era5: pd.DataFrame,
    static: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join satellite, meteorology and static columns onto the EEA rows."""
    for name, part in [("s5p", s5p), ("era5", era5)]:
        dup = int(part.duplicated(KEY).sum())
        if dup:
            raise ValueError(f"{name} has {dup} duplicate (station_id, date) rows")

    df = eea.merge(s5p, on=KEY, how="left", validate="one_to_one")
    df = df.merge(era5, on=KEY, how="left", validate="one_to_one")
    if static is not None:
        df = df.merge(static, on="station_id", how="left", validate="many_to_one")

    df = df[[c for c in COLUMNS if c in df.columns]]
    df = df.sort_values(KEY).reset_index(drop=True)
    return validate(df, partial=static is None)


def write_station_day(
    df: pd.DataFrame, out_dir: Path | str, years: Iterable[int] | None = None
) -> None:
    """data/processed/station_day/year=YYYY/country=XX/*.parquet (old files are replaced).

    years: rewrite only these year partitions and leave the others as they are (update).
    """
    out_dir = Path(out_dir)
    out = df.assign(year=df["date"].dt.year)
    if years is None:
        # remove whole folders too: an emptied year=/country= folder would stay behind
        shutil.rmtree(out_dir, ignore_errors=True)
    else:
        years = sorted(set(years))
        for y in years:
            shutil.rmtree(out_dir / f"year={y}", ignore_errors=True)
        out = out[out["year"].isin(years)]
    if len(out):
        out.to_parquet(out_dir, partition_cols=["year", "country"], index=False)


def read_station_day(path: Path | str) -> pd.DataFrame:
    """Read the partitioned table back with the same columns and types as written."""
    df = pd.read_parquet(path)
    df["country"] = df["country"].astype(str)
    df = df.drop(columns="year", errors="ignore")
    df = df[[c for c in COLUMNS if c in df.columns]]
    return df.sort_values(KEY).reset_index(drop=True)


def report(df: pd.DataFrame) -> str:
    """Short text summary: size, coverage of the target and of each source."""
    lines = [
        f"rows: {len(df):,}   stations: {df['station_id'].nunique():,}   "
        f"days: {df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d}",
        "",
    ]
    per_country = df.groupby("country").agg(
        stations=("station_id", "nunique"),
        target_overpass=("no2_overpass", lambda s: round(s.notna().mean(), 2)),
        s5p=("s5p_no2", lambda s: round(s.notna().mean(), 2)),
        era5=("blh", lambda s: round(s.notna().mean(), 2)),
    )
    usable = df["no2_overpass"].notna() & df["s5p_no2"].notna() & df["blh"].notna()
    per_country["usable"] = usable.groupby(df["country"]).mean().round(2)
    lines.append("Share of rows with a value (usable = target + satellite + meteorology):")
    lines.append(per_country.to_string())

    by_month = df.assign(month=df["date"].dt.month).pivot_table(
        index="country", columns="month", values="s5p_no2",
        aggfunc=lambda s: round(s.isna().mean(), 2),
    )
    lines += ["", "Share of rows without a satellite value, by month:", by_month.to_string()]
    return "\n".join(lines)
