"""Run one scenario YAML end to end: load station_day -> features -> split -> model -> metrics.

Owner: Koray.

    python -m no2.run configs/scenarios/h1_random_lgbm.yaml
    python -m no2.run <yaml> --data-path <dir> --results-dir <dir>   # overrides, e.g. for tests

Writes to results/<scenario name>/:
- metrics.json         resolved config, features used/skipped, row counts, dropped rows per
                       filter and country (max_target also per year), verified share per year,
                       metrics per fold and part,
                       mean ± std over folds
- grouped_errors.csv   metrics per country, station_type, station_area and season
- predictions.parquet  every prediction with its fold and part (not in git), for the bootstrap
- train_stations.json  station ids each fold was trained on (distance to the nearest
                       training station in the error analysis)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from no2.config import ROOT
from no2.evaluation import by_group, metrics, summarize
from no2.features import add_derived, season, select_features
from no2.io import load_station_day
from no2.models import make_model
from no2.scenario import ConfigError, Scenario, load_scenario
from no2.splits import Fold, make_folds

log = logging.getLogger(__name__)

PRED_COLUMNS = ["station_id", "date", "country", "lat", "lon", "station_type", "station_area"]


def _run_fold(s: Scenario, df: pd.DataFrame, used: list[str], fold: Fold):
    """Fit on the fold's train rows; return (metric rows, prediction frames) for each part."""
    x, y = df[used], df[s.target].to_numpy()
    model = make_model(s.model_kind, s.model_params, seed=s.seed, n_jobs=s.n_jobs)
    model.fit(x.iloc[fold.train_idx], y[fold.train_idx])
    rows, preds = [], []
    for part, idx in fold.parts().items():
        y_pred = model.predict(x.iloc[idx]) if len(idx) else np.array([])
        rows.append({"fold": fold.name, "part": part, "n_train": len(fold.train_idx),
                     **metrics(y[idx], y_pred)})
        preds.append(df.iloc[idx][PRED_COLUMNS].assign(
            fold=fold.name, part=part, y_true=y[idx], y_pred=y_pred))
        log.info("%s %s: n=%d rmse=%.3f r2=%.3f", fold.name, part, rows[-1]["n"],
                 rows[-1]["rmse"], rows[-1]["r2"])
    return rows, preds


def _json_safe(value: Any) -> Any:
    """NaN -> null, numpy scalars -> Python, dict keys -> str."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _write(folder: Path, result: dict, pred: pd.DataFrame, grouped: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(result), indent=2, ensure_ascii=False, allow_nan=False)
    (folder / "metrics.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    grouped.to_csv(folder / "grouped_errors.csv", index=False, lineterminator="\n")
    pred.to_parquet(folder / "predictions.parquet", index=False)
    log.info("wrote %s", folder)


def run(s: Scenario, results_dir: Path | str = ROOT / "results") -> dict:
    loaded = load_station_day(s.data_path, s.target, s.filters)
    if loaded.df.empty:
        raise ValueError(f"{s.name}: no rows left after the filters ({loaded.dropped})")
    df = add_derived(loaded.df)
    selection = select_features(df, s.feature_set)
    if not selection.used and s.model_kind != "mean":
        raise ValueError(f"no usable feature in feature_set {s.feature_set!r}")

    rows, preds, train_stations = [], [], {}
    for fold in make_folds(df, s.split_kind, s.split_params, s.seed):
        train_stations[fold.name] = sorted(df["station_id"].iloc[fold.train_idx].unique())
        fold_rows, fold_preds = _run_fold(s, df, selection.used, fold)
        rows += fold_rows
        preds += fold_preds
    pred = pd.concat(preds, ignore_index=True)
    pred = pred.assign(season=season(pred["date"]))

    result = {
        "scenario": s.name,
        "config": s.to_dict(),
        "features": {"set": s.feature_set, "used": selection.used, "skipped": selection.skipped},
        "rows": {"read": loaded.n_rows_read, "after_filters": len(df)},
        "dropped": loaded.dropped,
        "verified_share_by_year": loaded.verified_share_by_year,
        "dropped_over_max_target": loaded.dropped_over_max_target,
        "folds": rows,
        "summary": summarize(rows),
    }
    folder = Path(results_dir) / s.name
    _write(folder, result, pred, by_group(pred))
    (folder / "train_stations.json").write_text(
        json.dumps(train_stations) + "\n", encoding="utf-8", newline="\n")
    return _json_safe(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m no2.run", description=__doc__.split("\n")[0])
    parser.add_argument("scenario", type=Path, help="configs/scenarios/<name>.yaml")
    parser.add_argument("--data-path", type=Path, help="override data_path from the YAML")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    try:
        s = load_scenario(args.scenario)
        if args.data_path:
            s = dataclasses.replace(s, data_path=args.data_path.resolve())
        result = run(s, args.results_dir)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for part, summary in result["summary"].items():
        log.info("%s %s: RMSE %s ± %s, R2 %s ± %s", s.name, part, summary["rmse"]["mean"],
                 summary["rmse"]["std"], summary["r2"]["mean"], summary["r2"]["std"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
