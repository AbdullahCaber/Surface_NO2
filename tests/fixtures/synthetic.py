"""A small synthetic station_day table that follows src/no2/schema.py.

Not real data: values are drawn so that surface NO2 depends on the satellite column,
boundary layer height, wind and station type, which gives the models something to learn.

- 3 countries (DE, NL, IT), 30 stations, sparse days from 2022-01-01 to 2026-11-28
- NaN in the target, in s5p_no2 (clouds) and in a few meteorology / static values
- some verified=False rows, many more in 2026 (recent data is not verified yet)
- static columns ndvi and elevation are absent on purpose (not built yet)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from no2.build import write_station_day
from no2.schema import validate

# country -> (centre lat, centre lon, half-width in degrees)
COUNTRY_CENTRES = {"DE": (51.0, 10.0, 1.8), "NL": (52.2, 5.5, 0.7), "IT": (43.5, 12.0, 1.8)}
TYPE_FACTOR = {"traffic": 2.0, "industrial": 1.5, "background": 1.0}
AREA_FACTOR = {"urban": 1.3, "suburban": 1.0, "rural": 0.6}
ABSENT_STATIC = ("ndvi", "elevation")
FIRST_DAY, LAST_DAY = "2022-01-01", "2026-11-28"


def _stations(rng: np.random.Generator, n_stations: int) -> pd.DataFrame:
    countries = list(COUNTRY_CENTRES)
    rows = []
    for i in range(n_stations):
        country = countries[i % len(countries)]
        lat0, lon0, half = COUNTRY_CENTRES[country]
        built = rng.uniform(0.05, 0.9)
        rows.append(
            {
                "station_id": f"{country}{i:03d}",
                "country": country,
                "lat": lat0 + rng.uniform(-half, half),
                "lon": lon0 + rng.uniform(-half, half),
                "station_type": list(TYPE_FACTOR)[rng.integers(3)],
                "station_area": list(AREA_FACTOR)[rng.integers(3)],
                "built_frac": built,
                "tree_frac": rng.uniform(0, 1 - built),
            }
        )
    stations = pd.DataFrame(rows)
    stations.loc[[3, 17], "built_frac"] = np.nan  # static value missing for two stations
    return stations


def _days(rng: np.random.Generator, stations: pd.DataFrame, days_per_station: int) -> pd.DataFrame:
    all_days = pd.date_range(FIRST_DAY, LAST_DAY, freq="D")
    parts = []
    for station in stations.itertuples(index=False):
        picked = np.sort(rng.choice(len(all_days), size=days_per_station, replace=False))
        parts.append(pd.DataFrame({"station_id": station.station_id, "date": all_days[picked]}))
    return pd.concat(parts, ignore_index=True)


def make_station_day(
    n_stations: int = 30, days_per_station: int = 200, seed: int = 0
) -> pd.DataFrame:
    """Synthetic station_day table; passes no2.schema.validate(df, partial=True)."""
    rng = np.random.default_rng(seed)
    stations = _stations(rng, n_stations)
    df = _days(rng, stations, days_per_station).merge(stations, on="station_id", how="left")
    n = len(df)

    winter = np.cos(2 * np.pi * (df["date"].dt.day_of_year.to_numpy() - 15) / 365.25)  # 1 in Jan
    u10, v10 = rng.normal(0, 3, n), rng.normal(0, 3, n)
    wind = np.sqrt(u10**2 + v10**2)
    blh = np.exp(rng.normal(6.4, 0.4, n)) * (1 - 0.35 * winter)
    t2m = 283 - 9 * winter + rng.normal(0, 3, n)
    emission = (
        df["station_type"].map(TYPE_FACTOR).to_numpy()
        * df["station_area"].map(AREA_FACTOR).to_numpy()
    )
    surface = 14 * emission * np.sqrt(600 / blh) / (1 + 0.15 * wind) * (1 + 0.3 * winter)
    column_umol = 45 * surface / 20 * np.sqrt(blh / 600) + rng.normal(0, 8, n)

    year = df["date"].dt.year.to_numpy()
    out = df.assign(
        no2_overpass=np.clip(0.85 * surface + rng.normal(0, 3, n), 0.5, None),
        no2_daily=np.clip(surface + rng.normal(0, 3, n), 0.5, None),
        n_hours=rng.integers(18, 25, n).astype(float),
        verified=rng.uniform(size=n) > np.where(year == 2026, 0.6, 0.1),
        s5p_no2=column_umol * 1e-6,
        s5p_version=np.where(df["date"] < "2024-07-01", "2.4.0", "2.6.0"),
        blh=blh,
        u10=u10,
        v10=v10,
        t2m=t2m,
        d2m=t2m - rng.uniform(1, 8, n),
        sp=101_000 + rng.normal(0, 800, n),
        tp=np.clip(rng.normal(0, 0.0005, n), 0, None),
        ssrd=rng.uniform(0, 2.5e6, n),
        tcc=rng.uniform(0, 1, n),
    )
    cloudy = rng.uniform(size=n) < 0.15 + 0.35 * out["tcc"].to_numpy()
    out.loc[cloudy, "s5p_no2"] = np.nan
    out.loc[rng.uniform(size=n) < 0.05, "no2_overpass"] = np.nan
    out.loc[rng.uniform(size=n) < 0.05, "no2_daily"] = np.nan
    out.loc[rng.uniform(size=n) < 0.02, "blh"] = np.nan

    out = out.sort_values(["station_id", "date"]).reset_index(drop=True)
    return validate(out, partial=True)


def write_station_day_tree(df: pd.DataFrame, out_dir: Path) -> Path:
    """Write df like the real pipeline does: out_dir/year=YYYY/country=XX/<random>.parquet."""
    write_station_day(df, out_dir)
    return out_dir
