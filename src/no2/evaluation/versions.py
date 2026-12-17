"""Experiment C: is the growing temporal bias a real trend or a satellite processor change?

Owner: Abdullah. Uses the station_day table (s5p_version per row) and the out-of-station
predictions of a run that covers every date (h1_random_station_lgbm).

- version_share:   share of satellite rows per processor version, by year and by month
- switch_dates:    first month in which each version is the most common one
- monthly_bias:    prediction bias per month next to the satellite/ground ratio; a step at
                   a switch date points to the processor, a smooth drift to the atmosphere
- bias_by_version: bias per version within the same year (same season mix is not
                   guaranteed, so the month is reported too)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from no2.features import version_number

MOL_TO_UMOL = 1e6


def _satellite_rows(table: pd.DataFrame) -> pd.DataFrame:
    df = table[table["s5p_no2"].notna() & table["s5p_version"].notna()].copy()
    df["s5p_version"] = df["s5p_version"].astype(str)
    df["minor"] = df["s5p_version"].str.split(".").str[:2].str.join(".")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df


def version_share(table: pd.DataFrame, by: str = "year") -> pd.DataFrame:
    """Rows of each processor version (major.minor) as a share of each year or month."""
    df = _satellite_rows(table)
    counts = pd.crosstab(df[by], df["minor"])
    order = sorted(counts.columns, key=lambda v: version_number(pd.Series([v])).iloc[0])
    return counts[order].div(counts.sum(axis=1), axis=0)


def switch_dates(table: pd.DataFrame) -> pd.DataFrame:
    """First month in which each version is the most common one."""
    share = version_share(table, by="month")
    dominant = share.idxmax(axis=1)
    first = dominant.reset_index().groupby(0)["month"].min().sort_values()
    return pd.DataFrame({"version": first.index, "first_dominant_month": first.to_numpy()})


def attach_version(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    cols = ["station_id", "date", "s5p_version", "s5p_no2"]
    out = pred.merge(table[cols], on=["station_id", "date"], how="left", validate="m:1")
    out["minor"] = out["s5p_version"].astype("string").str.split(".").str[:2].str.join(".")
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp()
    return out


def monthly_bias(pred_v: pd.DataFrame) -> pd.DataFrame:
    """Per month: rows, bias, mean observation, satellite/ground ratio, dominant version."""
    g = pred_v.assign(err=pred_v["y_pred"] - pred_v["y_true"],
                      s5p_umol=pred_v["s5p_no2"] * MOL_TO_UMOL)
    out = g.groupby("month").agg(
        n=("err", "size"), bias=("err", "mean"), mean_obs=("y_true", "mean"),
        mean_pred=("y_pred", "mean"), mean_s5p_umol=("s5p_umol", "mean"),
        version=("minor", lambda v: v.mode().iloc[0] if v.notna().any() else None))
    out["ratio_s5p_to_ground"] = out["mean_s5p_umol"] / out["mean_obs"]
    out["rel_bias"] = out["bias"] / out["mean_obs"]
    return out.reset_index()


def bias_by_version(pred_v: pd.DataFrame) -> pd.DataFrame:
    """Bias per year and version, with the months each version covers in that year."""
    g = pred_v.assign(err=pred_v["y_pred"] - pred_v["y_true"],
                      year=pred_v["date"].dt.year)
    out = g.groupby(["year", "minor"]).agg(
        n=("err", "size"), bias=("err", "mean"), mean_obs=("y_true", "mean"),
        first=("date", "min"), last=("date", "max"))
    out["rel_bias"] = out["bias"] / out["mean_obs"]
    return out.reset_index()


def bias_by_year(pred: pd.DataFrame) -> pd.DataFrame:
    """Bias and relative bias per year (all versions together)."""
    g = pred.assign(err=pred["y_pred"] - pred["y_true"], year=pred["date"].dt.year)
    out = g.groupby("year").agg(n=("err", "size"), bias=("err", "mean"),
                                mean_obs=("y_true", "mean"))
    out["rel_bias"] = out["bias"] / out["mean_obs"]
    return out.reset_index()


def step_at_switches(monthly: pd.DataFrame, switches: pd.DataFrame, window: int = 3
                     ) -> pd.DataFrame:
    """Mean relative bias in the `window` months before and after each switch date.

    Relative bias removes the seasonal level of NO2, so a step is easier to see.
    """
    m = monthly.set_index("month").sort_index()
    rows = []
    for _, sw in switches.iloc[1:].iterrows():
        t = pd.Timestamp(sw["first_dominant_month"])
        before = m.loc[:t - pd.Timedelta(days=1)].tail(window)
        after = m.loc[t:].head(window)
        if len(before) and len(after):
            rows.append({"version": sw["version"], "switch": t.date(),
                         "rel_bias_before": float(np.average(before["rel_bias"],
                                                             weights=before["n"])),
                         "rel_bias_after": float(np.average(after["rel_bias"],
                                                            weights=after["n"]))})
    out = pd.DataFrame(rows)
    if len(out):
        out["step"] = out["rel_bias_after"] - out["rel_bias_before"]
    return out
