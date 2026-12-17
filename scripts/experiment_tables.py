"""Experiments B (location features) and D (meteorology, H3): tables from metrics.json.

    python scripts/run_scenarios.py "configs/scenarios/exp_[bd]/*.yaml"
    python scripts/run_scenarios.py "configs/scenarios/exp_f/*.yaml"   # after static.py --local
    python scripts/run_scenarios.py "configs/scenarios/exp_g/*.yaml"
    python scripts/experiment_tables.py

Writes results/exp_b, exp_d, exp_f and exp_g: summary.md (+ .csv).
B: test R2 of the full model, without all static layers, and without one layer at a time.
D: feature sets added step by step: satellite -> + meteorology -> + calendar -> + static.
"""

import json

import pandas as pd

from no2.config import ROOT
from no2.evaluation.markdown import md_table

RESULTS = ROOT / "results"
SPLITS = ["random", "random_station", "spatial_block", "leave_country"]


def summary(name: str) -> dict | None:
    path = RESULTS / name / "metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    test = m["summary"]["test"]
    return {"r2": test["r2"]["mean"], "r2_std": test["r2"]["std"],
            "rmse": test["rmse"]["mean"], "bias": test["bias"]["mean"],
            # features of the set that were not in the table (e.g. local columns before
            # static.py --local): such a run is the same as the full model
            "skipped": ", ".join(sorted(m["features"].get("skipped", {}))) or "-"}


def by_type(name: str) -> pd.DataFrame | None:
    """Test metrics per station type, pooled over folds (fold == "all")."""
    path = RESULTS / name / "grouped_errors.csv"
    if not path.exists():
        return None
    g = pd.read_csv(path)
    g = g[(g["part"] == "test") & (g["fold"] == "all") & (g["group"] == "station_type")]
    return g.set_index("value")[["rmse", "r2", "bias"]]


def table(runs: dict[str, str], splits: list[str] = SPLITS) -> pd.DataFrame:
    rows = []
    for split in splits:
        for label, pattern in runs.items():
            s = summary(pattern.format(split=split))
            if s:
                rows.append({"split": split, "features": label, **s})
    return pd.DataFrame(rows)


def with_delta(df: pd.DataFrame, reference: str) -> pd.DataFrame:
    ref = df[df["features"] == reference].set_index("split")
    df = df.copy()
    df["d_r2"] = df["r2"] - df["split"].map(ref["r2"])
    df["d_rmse"] = df["rmse"] - df["split"].map(ref["rmse"])
    return df


def main() -> None:
    b_runs = {"full": "h1_{split}_lgbm", "no_static": "abl_{split}_lgbm",
              **{f"no_{f}": f"b_{{split}}_no_{f}" for f in ["built", "tree", "ndvi",
                                                           "elevation"]}}
    b = with_delta(table(b_runs), "full")
    out = RESULTS / "exp_b"
    out.mkdir(parents=True, exist_ok=True)
    b.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    md = ["# Experiment B: location (static) features\n\n",
          "d_r2, d_rmse: change against the full model in the same split.\n\n",
          md_table(b, ["split", "features", "r2", "r2_std", "rmse", "bias", "d_r2", "d_rmse"])]
    for split in ["random", "spatial_block"]:
        parts = []
        for label, pattern in b_runs.items():
            t = by_type(pattern.format(split=split))
            if t is not None:
                parts.append(t["r2"].rename(label))
        if parts:
            md += [f"\n## R2 by station type, {split}\n\n",
                   md_table(pd.concat(parts, axis=1).rename_axis("station_type"), index=True)]
    (out / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md))

    f_runs = {"full": "h1_{split}_lgbm", "full + local 100/300 m": "f_{split}_local",
              "full + station type (upper bound)": "f_{split}_type"}
    f = with_delta(table(f_runs), "full")
    out = RESULTS / "exp_f"
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    md = ["# Experiment F: local context\n\n",
          "Does information about the station's immediate surroundings reduce the transfer "
          "error? d_r2, d_rmse: change against the full model in the same split.\n\n",
          md_table(f, ["split", "features", "r2", "r2_std", "rmse", "bias", "d_r2", "d_rmse",
                       "skipped"])
          if len(f) else "(no runs yet)\n"]
    for split in ["spatial_block", "leave_country"]:
        parts = []
        for label, pattern in f_runs.items():
            t = by_type(pattern.format(split=split))
            if t is not None:
                parts.append(t[["bias", "r2"]].add_prefix(f"{label}: "))
        if parts:
            md += [f"\n## Bias and R2 by station type, {split}\n\n",
                   md_table(pd.concat(parts, axis=1).rename_axis("station_type"), index=True)]
    (out / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md))

    g = table({"overpass 11-14 UTC (H1)": "h1_{split}_lgbm",
               "24-hour mean": "g_{split}_daily"}, [*SPLITS, "temporal"])
    out = RESULTS / "exp_g"
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    md = ["# Experiment G: overpass-time target vs 24-hour mean\n\n",
          "Same model and splits; only the target changes. The 24-hour mean needs 18 valid "
          "hours, so the rows differ slightly.\n\n",
          md_table(g, ["split", "features", "r2", "r2_std", "rmse", "bias"]) if len(g)
          else "(no runs yet)\n"]
    (out / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md))

    d_runs = {"s5p": "d_{split}_s5p", "s5p_met": "d_{split}_s5p_met",
              "s5p_met_cal": "abl_{split}_lgbm", "full": "h1_{split}_lgbm"}
    d = table(d_runs)
    if len(d):
        d = d.sort_values(["split", "features"], key=lambda c: c.map(
            {k: i for i, k in enumerate([*SPLITS, *d_runs])}))
        d["gain_r2"] = d.groupby("split")["r2"].diff()
    h3 = table({"s5p": "d_{split}_s5p", "s5p + meteorology": "d_{split}_s5p_met",
                "s5p + static (S2 NDVI, land cover, DEM)": "d_{split}_s5p_static",
                "linear, s5p only (proposal baseline)": "d_{split}_linear_s5p"})
    out = RESULTS / "exp_d"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    md = ["# Experiment D (H3): which features transfer\n\n",
          "Each row adds one group to the row above: satellite -> + meteorology -> "
          "+ calendar -> + static. gain_r2: R2 gained by that step.\n\n",
          md_table(d, ["split", "features", "r2", "r2_std", "rmse", "gain_r2"]) if len(d)
          else "(no runs yet)\n",
          "\n## H3 head to head: meteorology vs static features, each added to s5p\n\n",
          md_table(h3, ["split", "features", "r2", "r2_std", "rmse", "bias"]) if len(h3)
          else "(no runs yet)\n"]
    (out / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md))


if __name__ == "__main__":
    main()
