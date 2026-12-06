"""Train/test split protocols for H1. Each returns a list of Fold objects.

Owner: Koray.

A Fold holds row POSITIONS (for .iloc) into the table it was made from:
train_idx and test_idx always, val_idx and live_idx only for the temporal split.

- random(df, n_folds, seed)            row-level KFold. A station can be in train and test;
                                       on purpose, this is the optimistic reference.
- random_station(df, n_folds, seed)    grouped by station_id (a station is on one side only),
                                       folds balanced by rows.
- spatial_block(df, block_km, buffer_km, n_folds, seed)
                                       square km blocks, in seeded random order, each to
                                       the fold with the fewest rows so far; train
                                       stations closer than buffer_km to a test station are
                                       dropped from train.
- temporal(df, train_years, test_years, val_years, live_years)
                                       one fold, parts by calendar year (UTC date).
- leave_country(df)                    one fold per country.

Change from the earlier plan: `random` is no longer grouped by station (that is now
`random_station`), so "no station on both sides" holds for every split except
`random` and `temporal`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

log = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class Fold:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: np.ndarray | None = None
    live_idx: np.ndarray | None = None

    def parts(self) -> dict[str, np.ndarray]:
        """The evaluation parts of this fold: test, plus val and live when they exist."""
        out = {"test": self.test_idx, "val": self.val_idx, "live": self.live_idx}
        return {k: v for k, v in out.items() if v is not None}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; works element-wise and with numpy broadcasting."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _rows_of(df: pd.DataFrame, column: str, values) -> np.ndarray:
    return np.flatnonzero(df[column].isin(list(values)).to_numpy())


# --------------------------------------------------------------------------- random


def random(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[Fold]:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [Fold(f"fold{i}", tr, te) for i, (tr, te) in enumerate(kf.split(np.arange(len(df))))]


def _greedy_folds(sizes: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold of each group: groups in seeded random order, each to the lightest fold so far."""
    order = np.random.default_rng(seed).permutation(len(sizes))
    load = np.zeros(n_folds)
    fold = np.empty(len(sizes), dtype=int)
    for g in order:
        k = int(np.argmin(load))
        fold[g] = k
        load[k] += sizes[g]
    return fold


def random_station(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[Fold]:
    """Station-grouped folds balanced by rows; same seed, same folds.

    Replaces sklearn GroupKFold(shuffle=True), which took ~140 s on 1.7M rows.
    """
    stations, row_station, sizes = np.unique(
        df["station_id"].to_numpy(dtype=str), return_inverse=True, return_counts=True
    )
    if len(stations) < n_folds:
        raise ValueError(f"only {len(stations)} stations for {n_folds} folds")
    row_fold = _greedy_folds(sizes, n_folds, seed)[row_station]
    return [Fold(f"fold{k}", np.flatnonzero(row_fold != k), np.flatnonzero(row_fold == k))
            for k in range(n_folds)]


# --------------------------------------------------------------------------- spatial


def _station_blocks(stations: pd.DataFrame, block_km: float) -> np.ndarray:
    """Block label per station from an equirectangular km grid centred on the mean latitude."""
    lat0 = np.radians(stations["lat"].mean())
    x = EARTH_RADIUS_KM * np.radians(stations["lon"].to_numpy()) * np.cos(lat0)
    y = EARTH_RADIUS_KM * np.radians(stations["lat"].to_numpy())
    bx, by = np.floor(x / block_km).astype(int), np.floor(y / block_km).astype(int)
    return np.array([f"{i}_{j}" for i, j in zip(bx, by, strict=True)])


def _stations_with_coords(df: pd.DataFrame) -> pd.DataFrame:
    stations = df[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    missing = stations["lat"].isna() | stations["lon"].isna()
    if missing.any():
        log.warning("spatial_block: %d stations without lat/lon are left out of every fold",
                    int(missing.sum()))
    return stations[~missing].reset_index(drop=True)


def _deal_blocks(
    df: pd.DataFrame, stations: pd.DataFrame, blocks: np.ndarray, n_folds: int, seed: int
) -> dict[str, int]:
    """Blocks in a seeded random order; each goes to the fold with the fewest rows so far.

    Plain round-robin can stack several dense city blocks in one fold and leave another
    nearly empty; filling the lightest fold keeps folds of similar size while the order
    (and so the assignment) still depends on the seed.
    """
    rows_per_station = df["station_id"].value_counts()
    rows_per_block = (
        pd.Series(stations["station_id"].map(rows_per_station).to_numpy(), index=blocks)
        .groupby(level=0).sum()
    )
    folds = _greedy_folds(rows_per_block.to_numpy(), n_folds, seed)
    return dict(zip(rows_per_block.index, folds.tolist(), strict=True))


def spatial_block(
    df: pd.DataFrame, block_km: float, buffer_km: float, n_folds: int = 5, seed: int = 0
) -> list[Fold]:
    stations = _stations_with_coords(df)
    blocks = _station_blocks(stations, block_km)
    unique = np.unique(blocks)
    if len(unique) < n_folds:
        raise ValueError(f"only {len(unique)} blocks of {block_km} km for {n_folds} folds")
    fold_of_block = _deal_blocks(df, stations, blocks, n_folds, seed)
    station_fold = np.array([fold_of_block[b] for b in blocks])

    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    ids = stations["station_id"].to_numpy()
    folds = []
    for k in range(n_folds):
        is_test = station_fold == k
        dist = haversine_km(lat[~is_test, None], lon[~is_test, None],
                            lat[None, is_test], lon[None, is_test]).min(axis=1)
        train_ids = ids[~is_test][dist >= buffer_km]
        log.info("spatial fold %d: %d test stations, %d train, %d dropped by the %g km buffer",
                 k, int(is_test.sum()), len(train_ids), int((dist < buffer_km).sum()), buffer_km)
        folds.append(Fold(f"fold{k}", _rows_of(df, "station_id", train_ids),
                          _rows_of(df, "station_id", ids[is_test])))
    return folds


# --------------------------------------------------------------------------- temporal, country


def temporal(
    df: pd.DataFrame,
    train_years: Sequence[int],
    test_years: Sequence[int],
    val_years: Sequence[int] = (),
    live_years: Sequence[int] = (),
) -> list[Fold]:
    named = {"train": train_years, "val": val_years, "test": test_years, "live": live_years}
    seen: dict[int, str] = {}
    for part, years in named.items():
        for y in years:
            if y in seen:
                raise ValueError(f"year {y} is in both {seen[y]} and {part}: parts overlap")
            seen[y] = part

    year = df["date"].dt.year
    rows = {p: np.flatnonzero(year.isin(list(ys)).to_numpy()) for p, ys in named.items()}
    for part in ["train", "test"]:
        if len(rows[part]) == 0:
            raise ValueError(f"temporal: no rows in the {part} years {list(named[part])}")
    for part in ["val", "live"]:  # live (newest, often unverified) may be empty: warn only
        if named[part] and len(rows[part]) == 0:
            log.warning("temporal: no rows in the %s years %s", part, list(named[part]))
    return [Fold(
        "temporal", rows["train"], rows["test"],
        val_idx=rows["val"] if val_years else None,
        live_idx=rows["live"] if live_years else None,
    )]


def leave_country(df: pd.DataFrame) -> list[Fold]:
    countries = sorted(df["country"].dropna().unique())
    if len(countries) < 2:
        raise ValueError(f"leave_country needs at least two countries, got {countries}")
    country = df["country"].to_numpy()
    return [Fold(str(c), np.flatnonzero(country != c), np.flatnonzero(country == c))
            for c in countries]


# --------------------------------------------------------------------------- dispatch

SPLITS: dict[str, Callable[..., list[Fold]]] = {
    "random": random,
    "random_station": random_station,
    "spatial_block": spatial_block,
    "temporal": temporal,
    "leave_country": leave_country,
}
SEEDED = {"random", "random_station", "spatial_block"}


def make_folds(df: pd.DataFrame, kind: str, params: dict, seed: int) -> list[Fold]:
    if kind not in SPLITS:
        raise ValueError(f"unknown split kind {kind!r}; choose from {list(SPLITS)}")
    extra = {"seed": seed} if kind in SEEDED else {}
    return SPLITS[kind](df, **params, **extra)
