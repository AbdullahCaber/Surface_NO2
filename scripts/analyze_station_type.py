"""Experiment A: errors by station type and area, with location held fixed.

Needs the H1 LightGBM runs with predictions (run them on this computer first):

    python scripts/run_scenarios.py "configs/scenarios/h1_*_lgbm.yaml" --force
    python scripts/analyze_station_type.py

Writes results/exp_a/: by_type.csv, by_area.csv, type_by_country.csv, stations.csv,
type_effect.csv and summary.md.
"""

import json

import pandas as pd

from no2.config import ROOT
from no2.evaluation.markdown import md_table
from no2.evaluation.station_errors import group_errors, station_errors, type_effect

SPLITS = ["random", "random_station", "spatial_block", "leave_country", "temporal"]
RESULTS = ROOT / "results"
OUT = RESULTS / "exp_a"


def load(split: str) -> tuple[pd.DataFrame, dict | None]:
    folder = RESULTS / f"h1_{split}_lgbm"
    pred = pd.read_parquet(folder / "predictions.parquet")
    pred = pred[pred["part"] == "test"]
    ts = folder / "train_stations.json"
    return pred, (json.loads(ts.read_text()) if ts.exists() else None)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    preds = {}
    for split in SPLITS:
        try:
            preds[split] = load(split)
        except FileNotFoundError:
            print(f"skip {split}: no predictions (run h1_{split}_lgbm on this computer)")
    coords = pd.concat([p[["station_id", "lat", "lon"]] for p, _ in preds.values()])

    tables = {"by_type": [], "by_area": [], "type_by_country": [], "stations": [],
              "type_effect": []}
    for split, (pred, train) in preds.items():
        tag = {"split": split}
        tables["by_type"].append(group_errors(pred, "station_type").assign(**tag))
        tables["by_area"].append(group_errors(pred, "station_area").assign(**tag))
        tables["type_by_country"].append(
            group_errors(pred, ["country", "station_type"]).assign(**tag))
        st = station_errors(pred, train, coords).assign(**tag)
        tables["stations"].append(st)
        tables["type_effect"].append(type_effect(st).assign(**tag))
    for name, parts in tables.items():
        df = pd.concat(parts, ignore_index=True)
        df = df[["split", *[c for c in df.columns if c != "split"]]]
        df.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
        tables[name] = df

    md = ["# Experiment A: errors by station type\n",
          "nRMSE = RMSE / mean observation; rel_bias = bias / mean observation.\n",
          "## By station type\n",
          md_table(tables["by_type"], ["split", "station_type", "n_stations", "mean_obs", "rmse",
                                  "nrmse", "bias", "rel_bias", "r2"]),
          "\n## By station area\n",
          md_table(tables["by_area"], ["split", "station_area", "n_stations", "mean_obs", "rmse",
                                  "nrmse", "bias", "rel_bias", "r2"]),
          "\n## Type effect with location held fixed\n",
          "OLS of station nRMSE on type, area, country and log distance to the nearest "
          "training station; coefficients against a background, rural station.\n\n",
          md_table(tables["type_effect"][tables["type_effect"]["term"].str.startswith(
              ("station_type", "station_area", "log1p"))],
              ["split", "term", "coef", "se", "n_stations", "r2"])]
    (OUT / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
