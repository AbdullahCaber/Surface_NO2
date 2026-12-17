"""Experiment C: satellite processor versions vs the temporal bias.

    python scripts/run_scenarios.py "configs/scenarios/h1_random_station_lgbm.yaml" --force
    python scripts/run_scenarios.py "configs/scenarios/exp_c/*.yaml"
    python scripts/analyze_versions.py

Writes results/exp_c/: version_by_year.csv, switches.csv, monthly_bias.csv,
bias_by_version.csv, steps.csv, runs.csv, monthly_bias.png and summary.md.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from no2.build import read_station_day  # noqa: E402
from no2.config import ROOT  # noqa: E402
from no2.evaluation.markdown import md_table  # noqa: E402
from no2.evaluation.versions import (  # noqa: E402
    attach_version,
    bias_by_version,
    bias_by_year,
    monthly_bias,
    step_at_switches,
    switch_dates,
    version_share,
)

RESULTS = ROOT / "results"
OUT = RESULTS / "exp_c"
RUNS = ["h1_temporal_lgbm", "c_version_mixed", "h1_random_station_lgbm", "c_version_feature",
        "c_year_feature"]


def run_table() -> pd.DataFrame:
    rows = []
    for name in RUNS:
        path = RESULTS / name / "metrics.json"
        if not path.exists():
            print(f"skip {name}: not run yet")
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        for part, s in m["summary"].items():
            rows.append({"run": name, "part": part, "rmse": s["rmse"]["mean"],
                         "r2": s["r2"]["mean"], "bias": s["bias"]["mean"],
                         "n": sum(f["n"] for f in m["folds"] if f["part"] == part),
                         "features": m["features"]["set"],
                         "versions": m["config"]["filters"].get("s5p_versions")})
    return pd.DataFrame(rows)


def plot(monthly: pd.DataFrame, switches: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    panels = [("rel_bias", "Relative bias\n(pred - obs) / obs", 100, "%"),
              ("ratio_s5p_to_ground", "S5P column /\nground NO2", 1, "")]
    for ax, (col, label, scale, _) in zip(axes, panels, strict=True):
        ax.plot(monthly["month"], monthly[col] * scale, color="#257de0", lw=1.5)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for _, sw in switches.iloc[1:].iterrows():
            ax.axvline(sw["first_dominant_month"], color="#999999", ls="--", lw=0.8)
    axes[0].axhline(0, color="#666666", lw=0.6)
    for _, sw in switches.iloc[1:].iterrows():
        axes[0].text(sw["first_dominant_month"], axes[0].get_ylim()[1], f" {sw['version']}",
                     fontsize=7, va="top", color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_path = ROOT / "data" / "processed" / "station_day"
    table = read_station_day(cfg_path)
    share = version_share(table, "year")
    share.to_csv(OUT / "version_by_year.csv", lineterminator="\n")
    switches = switch_dates(table)
    switches.to_csv(OUT / "switches.csv", index=False, lineterminator="\n")

    pred = pd.read_parquet(RESULTS / "h1_random_station_lgbm" / "predictions.parquet")
    pred_v = attach_version(pred[pred["part"] == "test"], table)
    monthly = monthly_bias(pred_v)
    monthly.to_csv(OUT / "monthly_bias.csv", index=False, lineterminator="\n")
    by_version = bias_by_version(pred_v)
    by_version.to_csv(OUT / "bias_by_version.csv", index=False, lineterminator="\n")
    steps = step_at_switches(monthly, switches)
    steps.to_csv(OUT / "steps.csv", index=False, lineterminator="\n")
    # with vs without the version as a feature (same random-station split): does the bias
    # per year and the step at each switch get smaller?
    compare_year, compare_step = [], []
    for name in ["h1_random_station_lgbm", "c_version_feature", "c_year_feature"]:
        path = RESULTS / name / "predictions.parquet"
        if not path.exists():
            print(f"skip {name}: no predictions")
            continue
        p = pd.read_parquet(path)
        pv = attach_version(p[p["part"] == "test"], table)
        compare_year.append(bias_by_year(pv).assign(run=name))
        st = step_at_switches(monthly_bias(pv), switches)
        if len(st):
            compare_step.append(st.assign(run=name))
    compare_year = pd.concat(compare_year, ignore_index=True) if compare_year else pd.DataFrame()
    compare_step = pd.concat(compare_step, ignore_index=True) if compare_step else pd.DataFrame()
    compare_year.to_csv(OUT / "bias_by_year_with_without_version.csv", index=False,
                        lineterminator="\n")
    compare_step.to_csv(OUT / "steps_with_without_version.csv", index=False,
                        lineterminator="\n")

    runs = run_table()
    runs.to_csv(OUT / "runs.csv", index=False, lineterminator="\n")
    plot(monthly, switches, OUT / "monthly_bias.png")

    md = ["# Experiment C: satellite processor versions\n\n",
          "## Share of satellite rows per version (by year)\n\n",
          md_table(share.round(3), index=True), "\n\n## First month each version dominates\n\n",
          md_table(switches),
          "\n\n## Relative bias 3 months before/after each switch "
          "(h1_random_station_lgbm, out-of-station)\n\n",
          md_table(steps) if len(steps) else "(no switch)",
          "\n\n## Bias by year and version\n\n", md_table(by_version),
          "\n\n## Bias by year: no extra feature, version as a feature, date as a feature "
          "(random-station split)\n\n",
          md_table(compare_year, ["run", "year", "n", "bias", "rel_bias"])
          if len(compare_year) else "(c_version_feature not run yet)\n",
          "\n## Step at each switch, without vs with the version feature\n\n",
          md_table(compare_step) if len(compare_step) else "(c_version_feature not run yet)\n",
          "\n\n## Runs\n\n", md_table(runs) if len(runs) else "",
          "\n"]
    (OUT / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
