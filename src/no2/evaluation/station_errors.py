"""Experiment A: are errors larger at traffic/urban stations, or is it the place?

Works on the predictions of a run (results/<scenario>/predictions.parquet). Owner: Abdullah.

- group_errors:   RMSE, normalised RMSE (RMSE / mean observation), bias and relative bias
                  per station type or area; normalising removes the effect of the
                  concentration level (traffic stations simply have higher NO2)
- station_errors: the same per station, with the distance to the nearest training station
- type_effect:    least-squares fit of station nRMSE on type, area, country and
                  log distance to the nearest training station, so the type effect is
                  measured with the location held fixed (heteroscedasticity-robust HC1 errors)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from no2.splits import haversine_km

REFERENCE = {"station_type": "background", "station_area": "rural"}


def _errors(g: pd.DataFrame) -> dict[str, float]:
    err = g["y_pred"] - g["y_true"]
    mean_obs = float(g["y_true"].mean())
    rmse = float(np.sqrt((err**2).mean()))
    ss_tot = float(((g["y_true"] - mean_obs) ** 2).sum())
    return {
        "n": len(g),
        "mean_obs": mean_obs,
        "rmse": rmse,
        "nrmse": rmse / mean_obs if mean_obs > 0 else np.nan,
        "bias": float(err.mean()),
        "rel_bias": float(err.mean()) / mean_obs if mean_obs > 0 else np.nan,
        "r2": 1 - float((err**2).sum()) / ss_tot if ss_tot > 0 else np.nan,
    }


def group_errors(pred: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Error metrics per group, pooled over folds; n_stations counts distinct stations."""
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in pred.groupby(by, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key, strict=True)),
                     "n_stations": g["station_id"].nunique(), **_errors(g)})
    return pd.DataFrame(rows)


def nearest_train_km(
    pred: pd.DataFrame, train_stations: dict[str, list[str]], coords: pd.DataFrame
) -> pd.Series:
    """Distance from each (fold, test station) to the nearest station of that fold's training
    set. 0 when the station itself was in training (random and temporal splits)."""
    xy = coords.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]]
    out = {}
    for fold, g in pred.groupby("fold"):
        train = [s for s in train_stations.get(str(fold), []) if s in xy.index]
        if not train:
            continue
        t = xy.loc[train]
        test_ids = g["station_id"].unique()
        q = xy.loc[test_ids]
        d = haversine_km(q["lat"].to_numpy()[:, None], q["lon"].to_numpy()[:, None],
                         t["lat"].to_numpy()[None, :], t["lon"].to_numpy()[None, :]).min(axis=1)
        out.update({(fold, s): float(v) for s, v in zip(test_ids, d, strict=True)})
    return pd.Series(out, name="dist_train_km")


def station_errors(
    pred: pd.DataFrame, train_stations: dict[str, list[str]] | None, coords: pd.DataFrame
) -> pd.DataFrame:
    """One row per station (pooled over its folds): errors, attributes and the mean distance
    to the nearest training station over the folds that tested it."""
    keys = ["station_id", "station_type", "station_area", "country"]
    df = group_errors(pred, keys)
    if train_stations:
        dist = nearest_train_km(pred, train_stations, coords)
        per_station = dist.groupby(level=1).mean()
        df["dist_train_km"] = df["station_id"].map(per_station)
    else:
        df["dist_train_km"] = np.nan
    return df


def _design(df: pd.DataFrame, use_distance: bool) -> tuple[np.ndarray, list[str]]:
    cols, names = [np.ones(len(df))], ["intercept"]
    for col, ref in [("station_type", REFERENCE["station_type"]),
                     ("station_area", REFERENCE["station_area"]),
                     ("country", None)]:
        levels = sorted(df[col].dropna().unique())
        ref = ref if ref in levels else levels[0]
        for level in levels:
            if level != ref:
                cols.append((df[col] == level).to_numpy(float))
                names.append(f"{col}={level}")
    if use_distance:
        cols.append(np.log1p(df["dist_train_km"].to_numpy(float)))
        names.append("log1p(dist_train_km)")
    return np.column_stack(cols), names


def type_effect(stations: pd.DataFrame, min_rows: int = 30) -> pd.DataFrame:
    """OLS of station nRMSE on type + area + country (+ log distance when it varies).

    Coefficients are differences in nRMSE against a background, rural station in the first
    country (alphabetical), at the same distance to training.
    """
    df = stations[(stations["n"] >= min_rows) & stations["nrmse"].notna()].copy()
    df = df.dropna(subset=["station_type", "station_area", "country"])
    use_distance = df["dist_train_km"].notna().all() and df["dist_train_km"].std() > 1
    x, names = _design(df, use_distance)
    keep = x.std(axis=0) > 0
    keep[0] = True  # intercept
    x, names = x[:, keep], [n for n, k in zip(names, keep, strict=True) if k]
    y = df["nrmse"].to_numpy(float)
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    resid = y - x @ beta
    n, k = x.shape
    meat = (x * resid[:, None]).T @ (x * resid[:, None])
    cov = xtx_inv @ meat @ xtx_inv * n / max(n - k, 1)  # HC1
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()
    return pd.DataFrame({"term": names, "coef": beta, "se": se,
                         "n_stations": n, "r2": r2})
