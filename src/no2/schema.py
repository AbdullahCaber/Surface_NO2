"""The station_day table: the contract between the data pipeline and the models.

One row = one station on one day. The data side (sources/, build/) writes this
table; the model side (features/, splits/, models/, evaluation/) only reads it.
Change this file only through a PR that both of you approve.

Rules:
- Missing values are NaN, never 0.
- (station_id, date) is unique.
- Derived features (weekday, wind speed, ...) do NOT belong here; they live in features/.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Column:
    kind: str  # "str", "float", "bool", "date"
    unit: str
    source: str
    required: bool = True
    allowed: tuple | None = None
    min: float | None = None
    max: float | None = None


COLUMNS: dict[str, Column] = {
    # identity and metadata (EEA)
    "station_id": Column("str", "-", "EEA"),
    "country": Column("str", "ISO-2", "EEA"),
    "lat": Column("float", "deg", "EEA metadata", min=-90, max=90),
    "lon": Column("float", "deg", "EEA metadata", min=-180, max=180),
    "station_type": Column(
        "str", "-", "EEA metadata", allowed=("traffic", "industrial", "background")
    ),
    "station_area": Column("str", "-", "EEA metadata", allowed=("urban", "suburban", "rural")),
    "date": Column("date", "local day", "-"),
    # targets (EEA hourly)
    "no2_overpass": Column("float", "ug/m3, mean of 11-14 UTC (satellite overpass)", "EEA", min=0),
    "no2_daily": Column("float", "ug/m3, mean of the UTC day", "EEA", min=0),
    "n_hours": Column("float", "valid hours that day", "EEA", min=0, max=24),
    "verified": Column("bool", "-", "EEA (E1a=True, E2a=False)"),
    # satellite
    "s5p_no2": Column("float", "mol/m2, tropospheric column", "Sentinel-5P via Earth Engine"),
    "s5p_version": Column("str", "-", "Sentinel-5P product metadata", required=False),
    # meteorology, ERA5 at 12:00 UTC
    "blh": Column("float", "m, boundary layer height", "ERA5", min=0),
    "u10": Column("float", "m/s", "ERA5"),
    "v10": Column("float", "m/s", "ERA5"),
    "t2m": Column("float", "K", "ERA5", min=150, max=350),
    "d2m": Column("float", "K", "ERA5", min=150, max=350),
    "sp": Column("float", "Pa", "ERA5", min=40_000, max=110_000),
    "tp": Column("float", "m, precipitation in the hour before 12 UTC", "ERA5", min=0),
    "ssrd": Column("float", "J/m2, solar radiation in the hour before 12 UTC", "ERA5", min=0),
    "tcc": Column("float", "0-1, total cloud cover", "ERA5", min=0, max=1),
    # static context around the station
    "built_frac": Column("float", "0-1 within 1 km", "ESA WorldCover", min=0, max=1),
    "tree_frac": Column("float", "0-1 within 1 km", "ESA WorldCover", min=0, max=1),
    "ndvi": Column("float", "annual median", "Sentinel-2", min=-1, max=1),
    "elevation": Column("float", "m", "DEM"),
    # local context (experiment F): the same WorldCover shares in small buffers, where a
    # traffic station differs most from a background one
    "built_frac_100": Column("float", "0-1 within 100 m", "ESA WorldCover", min=0, max=1,
                             required=False),
    "built_frac_300": Column("float", "0-1 within 300 m", "ESA WorldCover", min=0, max=1,
                             required=False),
    "tree_frac_100": Column("float", "0-1 within 100 m", "ESA WorldCover", min=0, max=1,
                            required=False),
    "tree_frac_300": Column("float", "0-1 within 300 m", "ESA WorldCover", min=0, max=1,
                            required=False),
}

KEY = ["station_id", "date"]


class SchemaError(ValueError):
    """Raised when a table breaks the station_day contract. Lists every problem at once."""


def validate(df: pd.DataFrame, *, partial: bool = False) -> pd.DataFrame:
    """Check a station_day table and return it unchanged if it is valid.

    partial=True allows required columns to be missing. Use it for intermediate
    tables (e.g. EEA only, before S5P and ERA5 are joined); the final table must
    pass with partial=False.
    """
    problems: list[str] = []

    unknown = sorted(set(df.columns) - set(COLUMNS))
    if unknown:
        problems.append(f"unknown columns (add them to schema.py first): {unknown}")

    if not partial:
        missing = [c for c, spec in COLUMNS.items() if spec.required and c not in df.columns]
        if missing:
            problems.append(f"missing required columns: {missing}")

    for name, spec in COLUMNS.items():
        if name not in df.columns:
            continue
        col = df[name]
        if spec.kind == "float" and not pd.api.types.is_numeric_dtype(col):
            problems.append(f"{name}: expected numeric, got {col.dtype}")
            continue
        if spec.kind == "bool" and not pd.api.types.is_bool_dtype(col):
            problems.append(f"{name}: expected bool, got {col.dtype}")
            continue
        if spec.kind == "date" and not pd.api.types.is_datetime64_any_dtype(col):
            problems.append(f"{name}: expected datetime64, got {col.dtype}")
            continue
        if spec.allowed is not None:
            bad = sorted(set(col.dropna().unique()) - set(spec.allowed))
            if bad:
                problems.append(f"{name}: values not in {spec.allowed}: {bad[:5]}")
        if spec.min is not None and (col < spec.min).any():
            problems.append(f"{name}: {int((col < spec.min).sum())} values below {spec.min}")
        if spec.max is not None and (col > spec.max).any():
            problems.append(f"{name}: {int((col > spec.max).sum())} values above {spec.max}")

    if all(k in df.columns for k in KEY):
        dup = int(df.duplicated(KEY).sum())
        if dup:
            problems.append(f"{dup} duplicate (station_id, date) rows")

    if problems:
        raise SchemaError("station_day schema violated:\n- " + "\n- ".join(problems))
    return df
