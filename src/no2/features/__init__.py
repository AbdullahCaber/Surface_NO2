"""Derived features computed from station_day (never stored in it).

Owner: Koray.

- add_derived(df): new frame with wind_speed, s5p_no2_umol and cyclic calendar columns
  (month_sin/cos, dow_sin/cos), computed from the UTC date. Input is not changed.
- FEATURE_SETS: named feature lists chosen in the scenario YAML (s5p, s5p_cal, s5p_met, full,
  no_static).
- select_features(df, name): the columns of a set that can be used; a column that is
  missing from the table or entirely NaN is skipped with a warning (and reported).
- season(dates): DJF / MAM / JJA / SON, for grouped errors.

Identity and location columns (NOT_FEATURES) are never features: they are used to split
and to group errors. Relative humidity (old TODO) is not in the agreed feature sets yet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MET = ["blh", "wind_speed", "u10", "v10", "t2m", "d2m", "sp", "tp", "ssrd", "tcc"]
STATIC = ["built_frac", "tree_frac", "ndvi", "elevation"]
CALENDAR = ["month_sin", "month_cos", "dow_sin", "dow_cos"]

FEATURE_SETS: dict[str, list[str]] = {
    "s5p": ["s5p_no2_umol"],
    "s5p_cal": ["s5p_no2_umol", *CALENDAR],  # preliminary runs, before ERA5 and static exist
    "s5p_met": ["s5p_no2_umol", *MET],
    "full": ["s5p_no2_umol", *MET, *STATIC, *CALENDAR],
    # ablation: full without the static layers (do they let the model recognise a station?)
    "no_static": ["s5p_no2_umol", *MET, *CALENDAR],
}

NOT_FEATURES = ("station_id", "country", "lat", "lon", "station_type", "station_area", "date")

MOL_TO_UMOL = 1e6
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


@dataclass(frozen=True)
class FeatureSelection:
    used: list[str]
    skipped: dict[str, str] = field(default_factory=dict)  # name -> reason


def _cyclic(values: pd.Series, period: float, prefix: str) -> dict[str, pd.Series]:
    angle = 2 * np.pi * values / period
    return {f"{prefix}_sin": np.sin(angle), f"{prefix}_cos": np.cos(angle)}


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the derived columns whose inputs exist. NaN inputs give NaN."""
    new: dict[str, pd.Series] = {}
    if {"u10", "v10"} <= set(df.columns):
        new["wind_speed"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)
    if "s5p_no2" in df.columns:
        new["s5p_no2_umol"] = df["s5p_no2"] * MOL_TO_UMOL
    if "date" in df.columns:
        new |= _cyclic(df["date"].dt.month - 1, 12, "month")
        new |= _cyclic(df["date"].dt.day_of_week, 7, "dow")
    return df.assign(**new)


def select_features(df: pd.DataFrame, feature_set: str) -> FeatureSelection:
    """Usable columns of a named set, in set order; the rest is skipped with a reason."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    used, skipped = [], {}
    for name in FEATURE_SETS[feature_set]:
        if name not in df.columns:
            skipped[name] = "not in table"
        elif df[name].isna().all():
            skipped[name] = "all values NaN"
        else:
            used.append(name)
    for name, reason in skipped.items():
        log.warning("feature %s skipped: %s", name, reason)
    return FeatureSelection(used=used, skipped=skipped)


def season(dates: pd.Series) -> pd.Series:
    """Meteorological season of each (UTC) date."""
    return dates.dt.month.map(SEASONS)
