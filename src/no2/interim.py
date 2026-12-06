"""A preliminary station_day table from the EEA and S5P interim files only (no ERA5, no static).

Owner: Koray. For preliminary model runs while ERA5 and the static layers are not built.
EEA rows are the base (the ground value is the target); S5P is left-joined on
(station_id, date), so a day without a satellite row gets NaN, never 0. The result passes
no2.schema.validate(partial=True) and is written with no2.build.write_station_day to
data/scratch/station_day_s5p/year=YYYY/country=XX/ (never to data/processed/).

    python scripts/make_interim_table.py --eea data/interim/eea_station_day.parquet \
        --s5p data/interim/s5p_station_day.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from no2.build import write_station_day
from no2.config import ROOT
from no2.schema import COLUMNS, KEY, validate

log = logging.getLogger(__name__)

EEA_COLUMNS = ["station_id", "country", "lat", "lon", "station_type", "station_area", "date",
               "no2_overpass", "no2_daily", "n_hours", "verified"]
S5P_COLUMNS = ["station_id", "date", "s5p_no2", "s5p_version"]
DEFAULT_OUT = ROOT / "data" / "scratch" / "station_day_s5p"


def _require(df: pd.DataFrame, columns: list[str], what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{what} is missing columns {missing}; present: {list(df.columns)}")


def _day(dates: pd.Series, what: str) -> pd.Series:
    """Datetimes -> midnight of their day, as datetime64[ns] (both tables are UTC days)."""
    try:
        return pd.to_datetime(dates).dt.normalize().astype("datetime64[ns]")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} table: cannot read the date column ({exc})") from exc


def join_eea_s5p(eea: pd.DataFrame, s5p: pd.DataFrame) -> pd.DataFrame:
    """EEA rows with the satellite columns added; inputs are not changed."""
    _require(eea, EEA_COLUMNS, "EEA table")
    _require(s5p, S5P_COLUMNS, "S5P table")
    dup = int(s5p.duplicated(KEY).sum())
    if dup:
        raise ValueError(f"S5P table has {dup} duplicate (station_id, date) rows")

    left = eea[EEA_COLUMNS].assign(date=_day(eea["date"], "EEA"))
    right = s5p[S5P_COLUMNS].assign(date=_day(s5p["date"], "S5P"))
    dup = int(right.duplicated(KEY).sum())
    if dup:  # two timestamps of one day became the same day
        raise ValueError(f"S5P table has {dup} duplicate (station_id, day) rows after rounding")
    df = left.merge(right, on=KEY, how="left", validate="one_to_one", indicator=True)

    matched = int((df["_merge"] == "both").sum())
    if len(right) and matched == 0:
        raise ValueError(
            "no S5P row matches an EEA row on (station_id, date): check station ids and dates"
        )
    unmatched = len(right) - matched
    if unmatched:
        log.info("%d S5P rows have no EEA row (no ground value) and are not used", unmatched)
    df = df[[c for c in COLUMNS if c in df.columns]].sort_values(KEY).reset_index(drop=True)
    return validate(df, partial=True)


def coverage(df: pd.DataFrame) -> dict:
    """Rows and cloudy (s5p_no2 NaN) share per country x year; verified share per year."""
    year = df["date"].dt.year.rename("year")
    return {
        "rows": pd.crosstab(df["country"], year),
        "cloudy_share": df["s5p_no2"].isna().groupby([df["country"], year]).mean().unstack(),
        "verified_share": df.groupby(year)["verified"].mean(),
    }


def report_text(df: pd.DataFrame) -> str:
    cov = coverage(df)
    return "\n".join([
        f"rows: {len(df):,}   stations: {df['station_id'].nunique():,}   "
        f"days: {df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d}",
        "", "Rows per country and year:", cov["rows"].to_string(),
        "", "Share of rows without a satellite value (s5p_no2 NaN: cloud or no overpass):",
        cov["cloudy_share"].round(3).to_string(),
        "", "Share of verified=True rows per year:", cov["verified_share"].round(3).to_string(),
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    interim = ROOT / "data" / "interim"
    parser = argparse.ArgumentParser(description="EEA + S5P -> preliminary station_day")
    parser.add_argument("--eea", type=Path, default=interim / "eea_station_day.parquet")
    parser.add_argument("--s5p", type=Path, default=interim / "s5p_station_day.parquet")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if "processed" in args.out.resolve().parts:
        print(f"error: refusing to write into a processed folder: {args.out}", file=sys.stderr)
        return 2
    for path in [args.eea, args.s5p]:
        if not path.is_file():
            print(f"error: input file not found: {path}", file=sys.stderr)
            return 2

    df = join_eea_s5p(pd.read_parquet(args.eea), pd.read_parquet(args.s5p))
    write_station_day(df, args.out)
    text = report_text(df)
    report = args.out.parent / f"{args.out.name}_report.txt"
    report.write_text(text, encoding="utf-8", newline="\n")
    log.info("wrote %s (%d rows) and %s", args.out, len(df), report)
    print(text)
    return 0
