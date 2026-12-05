"""Metrics and error breakdowns.

Owner: Koray (metrics), Abdullah (H2 breakdowns).

- metrics(y_true, y_pred)  RMSE, MAE, R2, bias (= mean(pred - true); > 0 overestimates), n
- summarize(fold_rows)     mean and std (ddof=1) of each metric over the valid folds, per
                           part (test / val / live); n_folds counts valid folds only and
                           n_nan_folds the others; std is NaN when there is one valid fold
- by_group(pred)           the same metrics per country, station_type, station_area and
                           season, for every fold and pooled over folds (fold = "all")

TODO (next week): paired bootstrap over test stations, from the saved predictions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

METRIC_NAMES = ("rmse", "mae", "r2", "bias")
GROUP_COLS = ("country", "station_type", "station_area", "season")


def metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n == 0:
        return {"rmse": math.nan, "mae": math.nan, "r2": math.nan, "bias": math.nan, "n": 0}
    err = y_pred - y_true
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - float(np.sum(err**2)) / total if n > 1 and total > 0 else math.nan
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": r2,
        "bias": float(np.mean(err)),
        "n": n,
    }


def summarize(fold_rows: Iterable[dict]) -> dict[str, dict]:
    """{part: {"n_folds", "n_nan_folds", metric: {"mean", "std"}}} over the fold rows.

    A fold is valid when every metric is a number. Folds with any NaN metric (empty part,
    one row, constant target) are left out of every mean and std and counted in n_nan_folds.
    """
    df = pd.DataFrame(list(fold_rows))
    out: dict[str, dict] = {}
    for part, rows in df.groupby("part", sort=False):
        valid = rows[rows[list(METRIC_NAMES)].notna().all(axis=1)]
        summary: dict = {"n_folds": len(valid), "n_nan_folds": len(rows) - len(valid)}
        for name in METRIC_NAMES:
            values = valid[name]
            summary[name] = {
                "mean": float(values.mean()) if len(values) else math.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else math.nan,
            }
        out[str(part)] = summary
    return out


def _grouped(pred: pd.DataFrame, fold_label: str | None) -> list[dict]:
    rows = []
    for group in GROUP_COLS:
        keys = ["part", "fold", group] if fold_label is None else ["part", group]
        for key, sub in pred.groupby(keys, dropna=False, sort=True):
            part, fold, value = key if fold_label is None else (key[0], fold_label, key[1])
            rows.append({"part": part, "fold": fold, "group": group, "value": value,
                         **metrics(sub["y_true"], sub["y_pred"])})
    return rows


def by_group(pred: pd.DataFrame) -> pd.DataFrame:
    """Long table: part, fold, group, value, n, rmse, mae, r2, bias."""
    rows = _grouped(pred, None) + _grouped(pred, "all")
    columns = ["part", "fold", "group", "value", "n", *METRIC_NAMES]
    return pd.DataFrame(rows)[columns]
