"""Empirical semivariogram of out-of-fold residuals, to size spatial blocks and buffers.

Owner: Koray.

1. station_residuals: residual = y_true - y_pred of one part (default test, i.e. out of
   fold), averaged per station.
2. empirical_semivariogram: for every station pair, haversine distance and
   0.5 * (r_i - r_j)^2; averaged in distance bins (default 0-500 km, 10 km wide).
3. fit_models: spherical and exponential models (nugget, partial sill, range) fitted with
   scipy.optimize.curve_fit, bins weighted by their number of pairs. "range" is the
   distance where the model reaches the sill (exponential: the practical range, 95 % of the
   sill). The model with the lower pair-weighted RMSE is chosen.

The fit is flagged as not meaningful when it did not converge, there are fewer than
MIN_BINS bins, the range is shorter than one bin or longer than max_km, the spatial part
(partial sill) is under 10 % of the sill, or the model does not beat a flat line (no spatial
structure) by MIN_GAIN_OVER_FLAT in pair-weighted RMSE: white noise must not get a range.

    python scripts/variogram.py h1_random_lgbm   # -> results/variogram/h1_random_lgbm.{png,json}
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from no2.config import ROOT
from no2.splits import haversine_km

log = logging.getLogger(__name__)

MIN_SPATIAL_SHARE = 0.1
MIN_BINS = 8
MIN_GAIN_OVER_FLAT = 0.3  # the model must cut the pair-weighted RMSE of a flat line by 30 %


def spherical(h, nugget: float, psill: float, range_km: float):
    r = np.minimum(np.asarray(h, dtype=float) / range_km, 1.0)
    return nugget + psill * (1.5 * r - 0.5 * r**3)


def exponential(h, nugget: float, psill: float, range_km: float):
    return nugget + psill * (1 - np.exp(-3 * np.asarray(h, dtype=float) / range_km))


MODELS = {"spherical": spherical, "exponential": exponential}


def station_residuals(pred: pd.DataFrame, part: str = "test") -> tuple[pd.DataFrame, int]:
    """(per-station frame, number of dropped stations) for one part.

    Frame columns: station_id, lat, lon, residual (mean y_true - y_pred over complete rows),
    n (complete rows), n_nan (rows without a residual; such a station is kept if it has at
    least one complete row). Stations without coordinates or without any residual are
    dropped and logged.
    """
    sub = pred[pred["part"] == part]
    sub = sub.assign(residual=sub["y_true"] - sub["y_pred"])
    per_station = (
        sub.groupby("station_id")
        .agg(lat=("lat", "first"), lon=("lon", "first"), residual=("residual", "mean"),
             n=("residual", "count"), n_nan=("residual", lambda r: int(r.isna().sum())))
        .reset_index()
    )
    ok = per_station[["lat", "lon", "residual"]].notna().all(axis=1)
    n_dropped = int((~ok).sum())
    if n_dropped:
        log.warning("%d stations dropped (no lat/lon or no residual): %s", n_dropped,
                    per_station.loc[~ok, "station_id"].head(10).tolist())
    return per_station[ok].reset_index(drop=True), n_dropped


def empirical_semivariogram(lat, lon, values, max_km: float = 500, bin_km: float = 10):
    """Bins with lag_km (mean pair distance), gamma, n_pairs; empty bins are dropped."""
    lat, lon, values = (np.asarray(a, dtype=float) for a in (lat, lon, values))
    i, j = np.triu_indices(len(values), k=1)
    dist = haversine_km(lat[i], lon[i], lat[j], lon[j])
    half_sq = 0.5 * (values[i] - values[j]) ** 2
    keep = dist < max_km
    edges = np.arange(0, max_km + bin_km, bin_km)
    idx = np.digitize(dist[keep], edges) - 1
    df = pd.DataFrame({"bin": idx, "dist": dist[keep], "half_sq": half_sq[keep]})
    out = df.groupby("bin").agg(lag_km=("dist", "mean"), gamma=("half_sq", "mean"),
                                n_pairs=("half_sq", "size")).reset_index()
    out["bin_start"] = edges[out["bin"]]
    out["bin_end"] = out["bin_start"] + bin_km
    return out[["bin_start", "bin_end", "lag_km", "gamma", "n_pairs"]]


def _fit_one(model, bins: pd.DataFrame, max_km: float) -> dict:
    h, g, n = (bins[c].to_numpy(dtype=float) for c in ("lag_km", "gamma", "n_pairs"))
    p0 = [max(g.min(), 0.0), max(g.max() - g.min(), 1e-9), max_km / 3]
    try:
        (nugget, psill, rng), _ = curve_fit(
            model, h, g, p0=p0, sigma=1 / np.sqrt(n),
            bounds=([0, 0, 1e-3], [np.inf, np.inf, 2 * max_km]), maxfev=20_000,
        )
    except (RuntimeError, ValueError) as exc:
        log.warning("%s fit failed: %s", model.__name__, exc)
        return {"nugget": math.nan, "psill": math.nan, "range_km": math.nan,
                "wrmse": math.inf, "converged": False}
    wrmse = float(np.sqrt(np.sum(n * (g - model(h, nugget, psill, rng)) ** 2) / n.sum()))
    return {"nugget": float(nugget), "psill": float(psill), "range_km": float(rng),
            "wrmse": wrmse, "converged": True}


def fit_models(bins: pd.DataFrame, max_km: float = 500) -> dict:
    models = {name: _fit_one(f, bins, max_km) for name, f in MODELS.items()}
    best = min(models, key=lambda k: models[k]["wrmse"])
    b = models[best]
    g, n = bins["gamma"].to_numpy(dtype=float), bins["n_pairs"].to_numpy(dtype=float)
    flat = float(np.sqrt(np.sum(n * (g - np.average(g, weights=n)) ** 2) / n.sum()))
    gain = 1 - b["wrmse"] / flat if flat > 0 else 0.0
    bin_km = float((bins["bin_end"] - bins["bin_start"]).iloc[0])
    sill = b["nugget"] + b["psill"]
    meaningful = bool(
        b["converged"] and len(bins) >= MIN_BINS and gain >= MIN_GAIN_OVER_FLAT
        and bin_km <= b["range_km"] <= max_km
        and sill > 0 and b["psill"] / sill >= MIN_SPATIAL_SHARE
    )
    return {"models": models, "best": best, "range_km": b["range_km"],
            "spatial_share": b["psill"] / sill if sill > 0 else math.nan,
            "nugget_share": b["nugget"] / sill if sill > 0 else math.nan,
            "flat_wrmse": flat, "gain_over_flat": gain,
            "meaningful": meaningful}


def _plot(bins: pd.DataFrame, fit: dict, title: str, path: Path,
          ylim_zero: bool = False) -> dict:
    """Save the plot; returns xlim, ylim and whether the range line was drawn. ylim_zero
    starts the y axis at 0 so the nugget (height at distance 0) and the small spatial rise
    are seen in proportion."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(bins["lag_km"], bins["gamma"], s=8 + 60 * bins["n_pairs"] / bins["n_pairs"].max(),
               color="#444", label="empirical (size = pairs)")
    h = np.linspace(0, bins["bin_end"].max(), 300)
    for name, color in [("spherical", "#1f77b4"), ("exponential", "#d62728")]:
        m = fit["models"][name]
        if m["converged"]:
            ax.plot(h, MODELS[name](h, m["nugget"], m["psill"], m["range_km"]), color=color,
                    label=f"{name}: range {m['range_km']:.0f} km")
    x_max = float(bins["bin_end"].max())
    range_line = bool(fit["range_km"] <= x_max)  # a range outside the data stretches the axis
    if range_line:
        ax.axvline(fit["range_km"], color="#888", ls="--", lw=1)
    ax.set(xlabel="distance between stations (km)", ylabel="semivariance of residuals",
           xlim=(0, x_max * 1.02))
    ax.set_title(title, fontsize=9, wrap=True)
    if ylim_zero:
        ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower right" if ylim_zero else "best")
    limits = {"xlim": ax.get_xlim(), "ylim": ax.get_ylim(), "range_line": range_line}
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return limits


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="semivariogram of out-of-fold residuals")
    parser.add_argument("scenario", help="result folder name, e.g. h1_random_lgbm")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--part", default="test")
    parser.add_argument("--max-km", type=float, default=500)
    parser.add_argument("--bin-km", type=float, default=10)
    parser.add_argument("--ylim-zero", action="store_true",
                        help="start the y axis at 0 (shows the nugget in proportion)")
    parser.add_argument("--block-km", type=float, help="chosen block size, recorded in the json")
    parser.add_argument("--buffer-km", type=float, help="chosen buffer, recorded in the json")
    parser.add_argument("--reason", help="why these sizes were chosen, recorded in the json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    source = args.results_dir / args.scenario / "predictions.parquet"
    if not source.is_file():
        print(f"error: {source} not found: run the scenario first", file=sys.stderr)
        return 2
    res, n_dropped = station_residuals(pd.read_parquet(source), part=args.part)
    bins = empirical_semivariogram(res["lat"], res["lon"], res["residual"], args.max_km,
                                   args.bin_km)
    fit = fit_models(bins, args.max_km)

    out_dir = args.results_dir / "variogram"
    out_dir.mkdir(parents=True, exist_ok=True)
    title = (f"{args.scenario} ({args.part}): {fit['best']}, range {fit['range_km']:.0f} km"
             + ("" if fit["meaningful"] else "  [fit not meaningful]"))
    _plot(bins, fit, title, out_dir / f"{args.scenario}.png", ylim_zero=args.ylim_zero)
    result = {"scenario": args.scenario, "part": args.part, "n_stations": len(res),
              "n_dropped_stations": n_dropped,
              "n_nan_rows_kept_stations": int(res["n_nan"].sum()),
              "ylim_zero": args.ylim_zero,
              "max_km": args.max_km, "bin_km": args.bin_km, **fit,
              "range_definition": "distance where the model reaches the sill "
                                  "(exponential: practical range, 95 % of the sill)",
              "bins": bins.to_dict(orient="records")}
    if args.block_km is not None or args.buffer_km is not None or args.reason:
        result["decision"] = {"block_km": args.block_km, "buffer_km": args.buffer_km,
                              "reason": args.reason}
    text = json.dumps(_json_safe(result), indent=2)
    (out_dir / f"{args.scenario}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    log.info("%s: %s range %.0f km, spatial share %.2f, meaningful=%s", args.scenario,
             fit["best"], fit["range_km"], fit["spatial_share"], fit["meaningful"])
    return 0
