"""Experiment E (shift mitigation): recalibrate a European model with a few local stations.

Works on leave-country predictions: the model never saw the test country. For each country
we draw k of its stations as "local reference stations", fit a correction on their rows and
apply it to the other stations of that country. Metrics are computed on those other
stations only, before and after the correction, so the gain is measured on the same rows.

Corrections:
- offset: subtract the mean error (y_pred - y_true) of the k stations
- linear: fit y_true = a + b * y_pred on the k stations' rows (least squares)

Repeated over n_draws random choices of the k stations; k = 0 means no correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ("offset", "linear")


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err**2).mean())), "bias": float(err.mean()),
            "r2": 1 - float((err**2).sum()) / ss_tot if ss_tot > 0 else np.nan}


def correct(ref: pd.DataFrame, target_pred: np.ndarray, method: str) -> np.ndarray:
    """Correction fitted on the reference rows, applied to target predictions."""
    if method == "offset":
        return target_pred - float((ref["y_pred"] - ref["y_true"]).mean())
    if method == "linear":
        x, y = ref["y_pred"].to_numpy(float), ref["y_true"].to_numpy(float)
        if x.std() == 0:
            return target_pred - float((x - y).mean())
        b, a = np.polyfit(x, y, 1)
        return a + b * target_pred
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def recalibrate(
    pred: pd.DataFrame,
    k_values: tuple[int, ...] = (0, 1, 3, 5, 10, 20),
    n_draws: int = 50,
    seed: int = 0,
    group: str = "country",
) -> pd.DataFrame:
    """One row per (country, k, method, draw) with metrics before and after correction."""
    rng = np.random.default_rng(seed)
    rows = []
    for country, g in pred.groupby(group):
        stations = np.array(sorted(g["station_id"].unique()))
        by_station = {s: idx for s, idx in g.groupby("station_id").groups.items()}
        for k in k_values:
            if k >= len(stations):
                continue
            draws = 1 if k == 0 else n_draws
            for d in range(draws):
                chosen = rng.choice(stations, size=k, replace=False) if k else np.array([])
                ref_idx = np.concatenate([by_station[s] for s in chosen]) if k else []
                ref = g.loc[ref_idx]
                rest = g.drop(index=ref_idx)
                y, p = rest["y_true"].to_numpy(float), rest["y_pred"].to_numpy(float)
                before = _metrics(y, p)
                for method in METHODS:
                    after = _metrics(y, correct(ref, p, method)) if k else before
                    rows.append({group: country, "k": k, "method": method, "draw": d,
                                 "n_rows": len(rest), "n_stations": len(stations) - k,
                                 **{f"{m}_before": v for m, v in before.items()},
                                 **{f"{m}_after": v for m, v in after.items()}})
    return pd.DataFrame(rows)


def summarize_recalibration(draws: pd.DataFrame, group: str = "country") -> pd.DataFrame:
    """Mean over draws per (country, k, method), plus the share of draws that improved RMSE."""
    d = draws.assign(improved=draws["rmse_after"] < draws["rmse_before"] - 1e-12)
    cols = ["rmse_before", "rmse_after", "r2_before", "r2_after", "bias_before", "bias_after"]
    out = d.groupby([group, "k", "method"])[cols].mean()
    out["rmse_after_p10"] = d.groupby([group, "k", "method"])["rmse_after"].quantile(0.1)
    out["rmse_after_p90"] = d.groupby([group, "k", "method"])["rmse_after"].quantile(0.9)
    out["share_improved"] = d.groupby([group, "k", "method"])["improved"].mean()
    return out.reset_index()


def overall(draws: pd.DataFrame) -> pd.DataFrame:
    """Across countries: mean of the per-country means (each country counts once)."""
    per_country = summarize_recalibration(draws)
    cols = ["rmse_before", "rmse_after", "r2_before", "r2_after", "share_improved"]
    out = per_country.groupby(["k", "method"])[cols].mean().reset_index()
    out["abs_bias_before"] = per_country.groupby(["k", "method"])["bias_before"].apply(
        lambda b: b.abs().mean()).to_numpy()
    out["abs_bias_after"] = per_country.groupby(["k", "method"])["bias_after"].apply(
        lambda b: b.abs().mean()).to_numpy()
    return out
