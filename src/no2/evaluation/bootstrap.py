"""Paired station bootstrap: is model/split A really better than B?

Rows of one station are not independent, so we resample stations (with all their rows),
not rows. Both runs are scored on the same resampled stations (paired), which removes the
station-to-station variation they share.

Each run is summarised per station by sufficient statistics (n, sum of y, sum of y^2, sum of
squared error, sum of error), so 1000 resamples are one matrix product.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATS = ["n", "sy", "syy", "see", "se"]


def station_stats(pred: pd.DataFrame) -> pd.DataFrame:
    err = pred["y_pred"] - pred["y_true"]
    g = pred.assign(y=pred["y_true"], yy=pred["y_true"] ** 2, ee=err**2, e=err)
    out = g.groupby("station_id").agg(n=("y", "size"), sy=("y", "sum"), syy=("yy", "sum"),
                                      see=("ee", "sum"), se=("e", "sum"))
    return out


def _metrics(s: np.ndarray) -> dict[str, np.ndarray]:
    """s: (..., 5) summed stats -> rmse, r2, bias."""
    n, sy, syy, see, se = (s[..., i] for i in range(5))
    sst = syy - sy**2 / n
    return {"rmse": np.sqrt(see / n), "r2": 1 - see / sst, "bias": se / n}


def paired_bootstrap(
    pred_a: pd.DataFrame, pred_b: pd.DataFrame, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Difference B - A of RMSE, R2 and bias, with a 95 % interval over resampled stations.

    Only stations present in both runs are used. Returns one row per metric.
    """
    a, b = station_stats(pred_a), station_stats(pred_b)
    common = a.index.intersection(b.index)
    a, b = a.loc[common, STATS].to_numpy(float), b.loc[common, STATS].to_numpy(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(common), np.full(len(common), 1 / len(common)), size=n_boot)
    ma, mb = _metrics(w @ a), _metrics(w @ b)
    pa, pb = _metrics(a.sum(axis=0)), _metrics(b.sum(axis=0))
    rows = []
    for m in ["rmse", "r2", "bias"]:
        diff = mb[m] - ma[m]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"metric": m, "a": float(pa[m]), "b": float(pb[m]),
                     "diff": float(pb[m] - pa[m]), "ci_low": float(lo), "ci_high": float(hi),
                     "significant": bool(lo > 0 or hi < 0), "n_stations": len(common)})
    return pd.DataFrame(rows)
